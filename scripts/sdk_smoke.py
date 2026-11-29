#!/usr/bin/env python3
"""离线宿主替身：真实 CPU 续训与验证，模型回执为明确标记的本地模拟。

不会访问平台、不读取 .env、不调用 PyTRiO，也不产生比赛成绩。
默认裁剪公开投影用于快速回归；--full-data 使用完整公开数据。
--image 在只读、无网络、4C8G 容器中运行正式 SDK 入口。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness import baseline  # noqa: E402
from harness.sdk_predict import TASK_DIRS  # noqa: E402

PACKS = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1", "C": "cpu-c-guide-20261110-v1"}
SDK_ENTRY = ROOT / "vendor" / "contest-harness-sdk-1.0.2" / "template" / "harness.py"


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def receipt(identity, directory, descriptor):
    files = [{"path": p.relative_to(directory).as_posix(), "size_bytes": p.stat().st_size,
              "sha256": digest(p.read_bytes())} for p in sorted(directory.rglob("*")) if p.is_file()]
    return {"artifact_id": identity, "artifact": descriptor, "files": files,
            "artifact_sha256": digest(encoded({"files": files, "artifact": descriptor}))}


def validate_training_progress(dataset, training, parent_path, candidate_path):
    if (training["parent_checkpoint_sha256"] != digest(parent_path.read_bytes())
            or training["checkpoint_sha256"] != digest(candidate_path.read_bytes())):
        raise RuntimeError("真实训练报告的检查点摘要不匹配")
    initial, final = training["initial_steps"], training["final_steps"]
    configuration = training.get("configuration", {})
    if not configuration.get("head_only"):
        if final <= initial:
            raise RuntimeError("训练步数没有增加")
        return
    heads = {name: configuration.get(name, {}) for name in (
        "ethylene_head", "within_sensor_head", "sensor_gain_head", "six_class_head", "pair_head",
    )}
    requested = {name for name, head in heads.items() if head.get("requested")}
    fitted = {name for name in requested if heads[name].get("enabled") is True
              and heads[name].get("action") == "fitted_from_current_train"}
    valid_heads = ("sensor_gain_head" in fitted if "sensor_gain_head" in requested else
                   len(fitted) == 1 and requested == fitted and "pair_head" not in requested)
    if (dataset != "A" or configuration.get("head_only") is not True
            or configuration.get("requested_epochs") != 0 or final != initial
            or training["final_epochs"] != training["initial_epochs"]
            or not valid_heads):
        raise RuntimeError("零步数候选不是已完成的 A 训练侧头拟合")
    import numpy as np
    with np.load(parent_path, allow_pickle=False) as parent, np.load(candidate_path, allow_pickle=False) as candidate:
        if set(parent.files) != set(candidate.files):
            raise RuntimeError("头拟合改变了检查点数组结构")
        for name in parent.files:
            if name != "metadata" and not np.array_equal(parent[name], candidate[name]):
                raise RuntimeError("头拟合改变了 MLP、Adam 或归一化数值数组")
        old_meta, new_meta = (json.loads(item["metadata"].item()) for item in (parent, candidate))
    if any(not new_meta.get(name) for name in fitted):
        raise RuntimeError("头拟合检查点缺少校正头")
    if "within_sensor_head" in fitted and not new_meta.get("ethylene_head"):
        raise RuntimeError("第二道头缺少其依赖的原乙烯头")
    allowed_changes = fitted | {"learning_rate"}
    if ({k: v for k, v in old_meta.items() if k not in allowed_changes}
            != {k: v for k, v in new_meta.items() if k not in allowed_changes}
            or new_meta["steps"] != final or new_meta["epochs"] != training["final_epochs"]):
        raise RuntimeError("头拟合改变了父模型的训练状态")


class Lines:
    """后台读行＋超时；不能靠关闭 stdin 才让选手继续运行。"""
    def __init__(self, stream):
        self.queue = queue.Queue()
        def read():
            for line in stream:
                self.queue.put(line)
            self.queue.put(None)
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def get(self, timeout):
        line = self.queue.get(timeout=timeout)
        if line is None:
            raise RuntimeError("选手进程提前关闭 stdout")
        return json.loads(line)


class OfflineHost:
    def __init__(self, directory: Path, dataset="A", *, rows=64, image=None, action="retrain", limits=None):
        self.root = directory.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.image = image
        self.action = action
        self.limits = {"candidate_upload_bytes_per_round": 64 * 1024 * 1024,
                       "state_upload_bytes_per_round": 64 * 1024 * 1024}
        if limits is not None:
            self.limits.update(limits)
        self.pack = ROOT / "竞赛训练包" / PACKS[dataset]
        self.code = ROOT / "tasks" / TASK_DIRS[dataset]
        profile = json.loads((self.code / "baselines" / "configs" / f"{dataset}.json").read_text(encoding="utf-8"))
        self.task = profile["task"]
        self.data = self.root / "data"
        self.data.mkdir()
        for name in ("train.jsonl", "validation.jsonl"):
            with (self.pack / "public" / name).open(encoding="utf-8") as source, (self.data / name).open("w", encoding="utf-8") as target:
                for index, line in enumerate(source):
                    if rows and index >= rows:
                        break
                    value = json.loads(line)
                    # 模拟真实公开投影，不偷偷保留官方未保证提供的设备元数据。
                    target.write(json.dumps({k: value[k] for k in ("id", "inputs", "answer")}, ensure_ascii=False) + "\n")
        initial = self.root / "baseline"
        initial.mkdir()
        shutil.copy2(self.pack / "checkpoint.npz", initial / "checkpoint.npz")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                      "predict_argv": ["python3", "/app/harness.py", "predict"]}
        self.artifacts = {"offline-baseline": (receipt("offline-baseline", initial, descriptor), initial)}
        self.selected = "offline-baseline"
        self.saved_state = None
        self.history = []
        self.records = []
        self.calls = []
        self.candidates = []
        self.sequence = 0
        self._parent_changed = False

    def measure(self, identity):
        item, directory = self.artifacts[identity]
        package = directory if (directory / "baselines").is_dir() else self.code
        config = {"python": sys.executable, "profile": self.dataset,
                  "package_root": str(package), "gates": {"max_train_seconds": 120}}
        return baseline.evaluate(config, str(directory / item["artifact"]["checkpoint_paths"][0]), str(self.data / "validation.jsonl"))

    def environment(self):
        env = dict(os.environ)
        for key in list(env):
            if key.startswith(("PYTRIO_", "SWANLAB_", "CONTEST_", "SDK_TEST_")):
                del env[key]
        env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONIOENCODING="utf-8", BASELINE_CPU_THREADS="1",
                   PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT),
                                              str(ROOT / "vendor" / "contest-harness-sdk-1.0.2")]))
        return env

    def process(self, command, round_index, *, artifact=None):
        parent = self.artifacts[self.selected][1]
        env = self.environment()
        log = (self.root / f"{command}-{round_index}.stderr.log").open("w", encoding="utf-8")
        if self.image:
            cmd = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only",
                   "--cpus", "4", "--memory", "8g", "--user", "65534:65534",
                   "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,mode=1777",
                   "--tmpfs", "/workspace:rw,nosuid,nodev,mode=1777"]
            if command == "train":
                cmd += ["-v", f"{self.data}:/data:ro", "-v", f"{parent}:/previous:ro"]
                if self.saved_state:
                    cmd += ["-v", f"{self.saved_state}:/state:ro"]
                cmd += [self.image, "train"]
            else:
                item, directory = self.artifacts[artifact]
                context = self.context(artifact)
                checkpoint = "/model/" + item["artifact"]["checkpoint_paths"][0]
                cmd += ["-v", f"{directory}:/model:ro", "-e", f"CONTEST_ARTIFACT_PATH={checkpoint}",
                        "-e", "CONTEST_PREDICTION_CONTEXT=" + json.dumps(context),
                        self.image, *item["artifact"]["predict_argv"]]
        else:
            env["CONTEST_SUBMISSION"] = "sdk_fixture_submission"
            if command == "train":
                work = self.root / f"work-{round_index}"
                work.mkdir()
                env.update(CONTEST_WORK=str(work), SDK_TEST_PREVIOUS=str(parent))
            else:
                item, directory = self.artifacts[artifact]
                env.update(SDK_TEST_MODEL=str(directory),
                           CONTEST_ARTIFACT_PATH=str(directory / item["artifact"]["checkpoint_paths"][0]),
                           CONTEST_PREDICTION_CONTEXT=json.dumps(self.context(artifact)))
            cmd = [sys.executable, str(SDK_ENTRY), command]
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, text=True, encoding="utf-8", bufsize=1)
        log.close()
        return proc

    def context(self, artifact):
        return {"protocol": "contest.predict-context.v1", "dataset_key": self.dataset,
                "task": self.task, "artifact": self.artifacts[artifact][0]["artifact"], "artifact_id": artifact}

    def _decode(self, files, directory):
        directory.mkdir()
        seen, size = set(), 0
        for entry in files:
            name = entry["path"]
            parts = name.split("/")
            if name in seen or name.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in name or ":" in name:
                raise RuntimeError("上传文件路径不安全")
            seen.add(name)
            data = base64.b64decode(entry["data_base64"], validate=True)
            size += len(data)
            if len(seen) > 64 or size > 64 * 1024 * 1024:
                raise RuntimeError("上传超过大小限制")
            target = directory.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def run_round(self, round_index, timeout=240):
        parent, parent_dir = self.artifacts[self.selected]
        parent_bytes = (parent_dir / parent["artifact"]["checkpoint_paths"][0]).read_bytes()
        projection = {"train_path": "/data/train.jsonl", "validation_path": "/data/validation.jsonl"} if self.image else {
            "train_path": str(self.data / "train.jsonl"), "validation_path": str(self.data / "validation.jsonl")}
        start = {"type": "start", "protocol": "contest.harness.workspace.v2", "run_id": "offline-only",
                 "dataset_key": self.dataset, "round_index": round_index, "stage_id": "offline-public-projection",
                 "prompt": "离线协议测试：从真实父检查点续训，只使用授权公开投影。",
                 "prompt_version": "industrial-workspace-flexible-v3", "rounds_per_dataset": 10,
                 "task_contract": {"dataset_key": self.dataset, "task": self.task,
                                   "metric": "macro_f1" if self.dataset == "A" else "rmse",
                                   "metric_direction": "higher" if self.dataset == "A" else "lower",
                                   "public_projection": projection},
                 "model_name": "offline:mock-no-billing", "max_output_tokens": 512,
                 "parent_artifact": parent, "parent_checkpoint_sha256": digest(parent_bytes),
                 "artifacts": [item[0] for item in self.artifacts.values()],
                 "state_path": ("/state" if self.image else str(self.saved_state)) if self.saved_state else None,
                 "state_sha256": "sha256:" + "00" * 32 if self.saved_state else "",
                 # v5 真实宿主父指标平铺；候选回包仍使用 summary.metrics。
                 "current_validation": self.measure(self.selected)["metrics"],
                 "resource_limits": self.limits,
                 "wall_seconds": timeout}
        if self.dataset in ("B", "C"):
            start["task_contract"]["target_unit"] = "minutes" if self.dataset == "B" else "cycles"
        current_call_offset = len(self.calls)
        proc = self.process("train", round_index)
        reader = Lines(proc.stdout)
        def send(frame):
            proc.stdin.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n")
            proc.stdin.flush()
        new_state = None
        try:
            send(start)
            sequence = 0
            while True:
                frame = reader.get(timeout)
                kind = frame.get("type")
                if kind == "round_failed":
                    raise RuntimeError(f"选手轮次失败：{frame}；日志 {self.root / f'train-{round_index}.stderr.log'}")
                if kind == "round_complete":
                    record = frame["record"]
                    if (not record["model_call_ids"] or any(i not in self.calls[current_call_offset:] for i in record["model_call_ids"])
                            or record["selected_artifact_id"] not in self.artifacts):
                        raise RuntimeError("完成记录引用了未知回执或产物")
                    if any(i not in {h["id"] for h in self.history} for i in record["history_ids"]):
                        raise RuntimeError("完成记录引用了未知历史")
                    send({"type": "round_ack", "accepted": True})
                    proc.stdin.close()
                    if proc.wait(timeout=20) != 0:
                        raise RuntimeError("选手未正常结束")
                    self.selected = record["selected_artifact_id"]
                    self.saved_state = new_state or self.saved_state
                    self.records.append(record)
                    self.history.append({"id": f"offline-round-{round_index}", "round_index": round_index, **record})
                    break
                if frame.get("id") != sequence:
                    raise RuntimeError("协议序号不连续或 stdout 混入日志")
                sequence += 1
                reply = {"id": frame["id"]}
                if kind == "history_request":
                    reply.update(type="history_response", records=self.history)
                elif kind == "model_request":
                    if start["prompt"] in json.dumps(frame["messages"], ensure_ascii=False):
                        raise RuntimeError("选手重复注入了官方提示")
                    body = json.loads(frame["messages"][-1]["content"])
                    if "allowed_artifact_ids" in body:
                        value = {"selected_artifact_id": body["allowed_artifact_ids"][-1],
                                 "reason": "离线模型替身：仅从通过安全门禁的允许列表选择。"}
                    else:
                        value = {"drift_detected": True, "severity": "medium", "cause": "离线续训协议覆盖",
                                 "recommended_action": self.action, "rationale": "离线替身，不是实际模型推理结果。"}
                    call_id = f"offline-call-{round_index}-{len(self.calls)}"
                    self.calls.append(call_id)
                    reply.update(type="model_response", call_id=call_id,
                                 response={"choices": [{"message": {"content": json.dumps(value, ensure_ascii=False)}}],
                                           "usage": {"prompt_tokens": 0, "completion_tokens": 0}})
                elif kind == "candidate_request":
                    if frame["parent_checkpoint_sha256"] != start["parent_checkpoint_sha256"] or frame["parent_artifact_id"] != parent["artifact_id"]:
                        raise RuntimeError("候选未绑定本轮平台父模型")
                    identity = f"offline-candidate-{round_index}-{len(self.candidates)}"
                    directory = self.root / identity
                    self._decode(frame["files"], directory)
                    self.artifacts[identity] = (receipt(identity, directory, frame["artifact"]), directory)
                    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
                    validate_training_progress(self.dataset, training,
                                               parent_dir / parent["artifact"]["checkpoint_paths"][0],
                                               directory / frame["artifact"]["checkpoint_paths"][0])
                    measured = self.measure(identity)
                    self.candidates.append({"artifact_id": identity, "summary": measured,
                                            "parent_artifact_id": parent["artifact_id"]})
                    reply.update(type="candidate_response", artifact_id=identity, summary=measured)
                elif kind == "state_request":
                    new_state = self.root / f"state-{round_index}"
                    self._decode(frame["files"], new_state)
                    reply.update(type="state_response", state_sha256="sha256:" + "00" * 32)
                elif kind == "artifact_read_request":
                    item, directory = self.artifacts[frame["artifact_id"]]
                    if frame["path"] not in {p["path"] for p in item["files"]}:
                        raise RuntimeError("读取未声明的历史产物文件")
                    raw = (directory / frame["path"]).read_bytes()
                    chunk = raw[frame["offset"]:frame["offset"] + frame["length"]]
                    reply.update(type="artifact_read_response", data_base64=base64.b64encode(chunk).decode(),
                                 eof=frame["offset"] + len(chunk) == len(raw))
                else:
                    raise RuntimeError("未知协议帧：" + str(kind))
                send(reply)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=20)
            if not proc.stdin.closed:
                proc.stdin.close()
            proc.stdout.close()
        if (parent_dir / parent["artifact"]["checkpoint_paths"][0]).read_bytes() != parent_bytes:
            raise RuntimeError("选手修改了只读父模型")
        return self.records[-1]

    def predict_before_eof(self, artifact=None):
        identity = artifact or self.selected
        proc = self.process("predict", len(self.records), artifact=identity)
        reader = Lines(proc.stdout)
        rows = []
        try:
            with (self.data / "validation.jsonl").open(encoding="utf-8") as data:
                for _ in range(3):
                    sample = json.loads(next(data))
                    proc.stdin.write(json.dumps({"task": self.task, "inputs": sample["inputs"]}) + "\n")
                    proc.stdin.flush()
                    # stdin 仍打开时必须收到当前行结果，不能靠 EOF 解锁。
                    rows.append(reader.get(30))
            proc.stdin.close()
            if proc.wait(timeout=30) != 0:
                raise RuntimeError("预测进程失败")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=20)
            if not proc.stdin.closed:
                proc.stdin.close()
            proc.stdout.close()
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASK_DIRS), default="A")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--action", choices=("keep", "retrain", "retrain_lower_lr", "retrain_more_epochs",
                                             "fit_ethylene_head", "fit_within_sensor_head", "fit_sensor_gain_head",
                                             "fit_six_class_head",
                                             "short_finetune", "weighted_short_finetune", "spectral_finetune", "condition_finetune"),
                        default="retrain")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds 必须为 1 到 10")
    parent = ROOT / ".tmp-tests"
    parent.mkdir(exist_ok=True)
    output = args.output or Path(tempfile.mkdtemp(prefix=f"sdk-{args.task.lower()}-", dir=parent))
    host = OfflineHost(output, args.task, rows=0 if args.full_data else 64, image=args.image, action=args.action)
    for index in range(1, args.rounds + 1):
        host.run_round(index)
        host.predict_before_eof()
        # 即使被门禁拒绝，候选本身的真实预测入口仍须独立验证。
        for candidate in host.candidates[-1:]:
            host.predict_before_eof(candidate["artifact_id"])
    report = {"kind": "offline-sdk-smoke-not-platform-score", "dataset_key": args.task,
              "real_model_calls": 0, "mock_model_calls": len(host.calls), "rounds": len(host.records),
              "full_data": args.full_data, "container_image": args.image, "requested_action": args.action,
              "records": host.records, "candidates": host.candidates,
              "selected_artifact_id": host.selected, "prediction_before_eof": True}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "report": str(output / "report.json"),
                      "rounds": len(host.records), "mock_model_calls": len(host.calls)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
