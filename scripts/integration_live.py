#!/usr/bin/env python3
"""本地公开数据真实联调和有限轮优化；显式 --execute 才调用 PyTRiO。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import actions, baseline, gates, llm, state
from harness.config import load_config
from harness.dataset import read_jsonl

MODEL = "Qwen/Qwen3.8-27B"
ENDPOINT = "https://pytrio.com/api/openai/v1/chat/completions"
TASK_DIRS = {"A": "a-gas", "B": "b-bearing", "C": "c-engine"}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def parse_choice(text, key, allowed):
    value = llm._extract_json(text)
    choice = value.get(key) if isinstance(value, dict) else None
    if not isinstance(choice, str) or choice not in allowed:
        raise ValueError("模型选择不属于允许列表")
    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("模型没有给出真实选择理由")
    return choice, reason[:1200]


def model_call(config, evidence, key, allowed):
    token = os.environ.get("PYTRIO_API_KEY", "").strip()
    if not token or "***" in token:
        raise RuntimeError("没有可用的 PyTRiO 凭据")
    body = {"model": MODEL, "max_tokens": 512, "temperature": 0, "enable_thinking": False,
            "messages": [
                {"role": "system", "content":
                 "你是工业模型本地公开实验的策略分析员，不是赛事评分器。只依据给出的真实证据。"
                 "不虚构漂移、运行次数或分数；不得绕过门禁。仅返回 JSON："
                 + json.dumps({key: "允许列表中的字符串", "reason": "简洁中文理由"}, ensure_ascii=False)},
                {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, allow_nan=False)}]}
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode("utf-8"),
                                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
                                    method="POST")
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        # 不把服务返回正文或凭据写入日志，也不自动重试消费。
        raise RuntimeError(f"PyTRiO HTTP {error.code}；未自动重试") from None
    usage = {"model": data.get("model"), "response_id": data.get("id"),
             "usage": data.get("usage") or {}, "elapsed_seconds": round(time.monotonic() - started, 3)}
    with Path(config["_model_call_log"]).open("a", encoding="utf-8") as log:
        log.write(json.dumps(usage, ensure_ascii=False) + "\n")
    message = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    choice, reason = parse_choice(message, key, allowed)
    return {"choice": choice, "reason": reason, **usage}


def training_options(config, optimize=False):
    options = {name: actions.build(config, name) for name in ("keep", *actions.TRAINING_ACTIONS)}
    if not optimize:
        return options
    task = config["profile"]
    if task == "A":
        options["retrain_lower_lr"].update(epochs=6, learning_rate=0.00075)
        options["retrain_more_epochs"].update(epochs=9, learning_rate=0.0015)
        options["balanced_finetune"] = {
            "name": "retrain", "epochs": 6, "learning_rate": 0.00075,
            "extra_train_args": ["--pair-head", "--sampling", "balanced", "--input-noise", "0.01"],
        }
    elif task == "B":
        options["retrain_more_epochs"].update(epochs=240, learning_rate=0.0005)
        options["regularized_finetune"] = {
            "name": "retrain", "epochs": 120, "learning_rate": 0.0003,
            "extra_train_args": ["--hidden", "96", "--log1p", "--weight-decay", "0.003"],
        }
    else:
        options["retrain_lower_lr"].update(learning_rate=0.00025)
        options["retrain_more_epochs"].update(epochs=150, learning_rate=0.0003)
        options["large_batch_finetune"] = {
            "name": "retrain", "epochs": 100, "learning_rate": 0.0005,
            "extra_train_args": ["--batch-size", "1024"],
        }
    for option in options.values():
        if option["name"] in actions.TRAINING_ACTIONS:
            option.setdefault("extra_train_args", list(config["extra_train_args"]))
    return options


def load_parents(path):
    parents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parents, dict) or set(parents) != set(TASK_DIRS):
        raise ValueError("起始检查点清单必须恰好包含 A/B/C")
    for task, parent in parents.items():
        checkpoint = Path(parent["checkpoint"])
        if not checkpoint.is_file() or state.checkpoint_sha256(checkpoint) != parent["sha256"]:
            raise ValueError(f"{task} 起始检查点不存在或摘要不匹配")
        metric = parent["metric"]
        if isinstance(metric, bool) or not isinstance(metric, (int, float)) or not math.isfinite(metric):
            raise ValueError(f"{task} 起始指标无效")
    return parents


def publish(report, folder):
    import swanlab
    if not os.environ.get("SWANLAB_API_KEY"):
        os.environ.pop("SWANLAB_API_KEY", None)
    task = report["task"]
    settings = swanlab.Settings(
        probe={name: False for name in ("git", "requirements", "conda", "hardware", "runtime", "swanlab", "monitor")},
        terminal={"proxy_type": "none"},
    )
    run = swanlab.init(
        workspace="crmd_bjut", project="industrial-self-evolution", public=True,
        name=(f"20261117_captain_p40_{task}_optimize_{folder.parent.name}" if report.get("optimization")
              else f"20261117_captain_p40_{task}_integrated-live_{folder.name}"),
        group="ABC-integrated-real-pytrio", job_type="p40", tags=["p40", task, "captain", "real-pytrio", "public-only"],
        description="成员更新后本地公开数据真实续训与 PyTRiO 策略联调；不是赛事宿主或平台成绩。",
        config={key: report.get(key) for key in (
            "kind", "task", "base_git_commit", "source_sha256", "parent_sha256", "dataset_sha256",
            "diagnosis", "action", "gate", "selection", "decision", "parent_unchanged", "training_configuration")},
        mode="online", on_online_error="raise", settings=settings, log_dir=str(folder / "swanlog"),
    )
    history = folder / "candidate" / "history.jsonl"
    if history.is_file():
        for line in history.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            metrics = {"train/loss": row.get("loss")}
            metrics.update({"validation/" + k: v for k, v in row.get("validation", {}).items()})
            swanlab.log({k: v for k, v in metrics.items() if type(v) in (int, float) and math.isfinite(v)},
                        step=int(row["epoch"]))
    metrics = {}
    for group in ("before", "candidate", "selected"):
        metrics.update({f"{group}/{k}": v for k, v in (report.get(group) or {}).get("metrics", {}).items()
                        if type(v) in (int, float) and math.isfinite(v)})
    metrics["pytrio/total_tokens"] = sum(call.get("usage", {}).get("total_tokens", 0)
                                        for call in (report["diagnosis"], report["selection"]))
    swanlab.log(metrics)
    identity, url = run.id, run.url
    swanlab.finish()
    return {"id": identity, "url": url, "upload_requested": True}


def run_task(task, output, publish_cloud, parent_override=None, optimization_history=None):
    folder = output / task
    folder.mkdir()
    config = load_config(ROOT / "configs" / f"harness-{task.lower()}.member.json")
    config["python"] = sys.executable
    config["_model_call_log"] = str(folder / "model-calls.jsonl")
    parent = parent_override["checkpoint"] if parent_override else config["baseline_checkpoint"]
    parent_sha = state.checkpoint_sha256(parent)
    if parent_override and parent_sha != parent_override["sha256"]:
        raise ValueError("优化起始检查点摘要不匹配")
    before = baseline.evaluate(config, parent, config["data"]["validation"])
    if parent_override and not math.isclose(before["metrics"][config["gates"]["metric"]],
                                            parent_override["metric"], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("优化起始指标复测不一致")
    report = {"kind": "local-public-optimization-real-pytrio-not-platform-score" if parent_override
                      else "local-public-integration-real-pytrio-not-platform-score",
              "optimization": bool(parent_override), "task": task,
              "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "parent_sha256": parent_sha, "before": before, "candidate": None,
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for base in (ROOT / "tasks" / TASK_DIRS[task] / "baselines", ROOT / "harness")
                                 for p in sorted(base.glob("*.py"))},
              "dataset_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in config["data"].items()}}
    options = training_options(config, optimize=bool(parent_override))
    previous = optimization_history or []
    for item in previous:
        if item["parent_sha256"] == parent_sha:
            options.pop(item["action_key"], None)
    options.setdefault("keep", {"name": "keep"})
    diagnosis = model_call(config, {
        "purpose": ("从已复测的较好父模型有限续训优化；根据历史负结果选择未重复的配置，无法改进时保留。"
                    if parent_override else "新成员代码整合后的单候选公开实验；有明确改进机会时选择训练，资源/风险不合适时可保留父模型。"),
        "task": task, "parent_metrics": before["metrics"], "parent_groups": before["groups"],
        "previous_experiments": previous,
        "allowed_actions": options, "gates": config["gates"],
        "member_evidence": {
            "A": "已有 pair-head 的父模型不会因未传 flag 移除头；只在两源类各>=20且乙醛到乙醇混淆>=10%时重拟合。均衡采样/噪声是待测假设，饱和漂移下可能退化。",
            "B": "hidden96/log1p/weight_decay=.001 主配置；已迁移的父模型不重复迁移。历史相同lr=.001续训两轮RMSE608.6577；不能将低于该结果的候选称为新最优。",
            "C": "主方案51.07364；从该父lr=.0005/100ep仅50.75988，改善.61%未达门槛；lr=.001再100ep51.0044。避免重复两者；低学习率与大batch是待测假设。高目标RMSE不等于高估。",
        }[task],
        "no_temporal_drift_claim": True,
    }, "recommended_action", options)
    report["diagnosis"] = diagnosis
    save(folder / "diagnosis.json", report)
    action = options[diagnosis["choice"]]
    report["action_key"] = diagnosis["choice"]
    report["action"] = action
    if "extra_train_args" in action:
        config["extra_train_args"] = list(action["extra_train_args"])
    report["gate"] = None
    selected = parent
    allowed = ["parent"]
    training = None
    if action["name"] in actions.TRAINING_ACTIONS:
        if "--pair-head" in config["extra_train_args"]:
            classes = json.loads((Path(config["package_root"]) / "baselines/configs/A.json").read_text())["classes"]
            data = read_jsonl(config["data"]["train"], "classification", classes)
            ok, reason = actions.pair_head_allowed(config, before, data, classes)
            report["pair_head"] = {"enabled": ok, "reason": reason}
            if not ok:
                config["extra_train_args"] = [x for x in config["extra_train_args"] if x != "--pair-head"]
        training = baseline.train(config, config["data"]["train"], config["data"]["validation"], parent,
                                  str(folder / "candidate"), action["epochs"], action["learning_rate"], "integrated-live")
        if training["parent_checkpoint_sha256"] != parent_sha:
            raise RuntimeError("训练报告父摘要不匹配")
        candidate = baseline.evaluate(config, training["checkpoint"], config["data"]["validation"])
        candidate["training_seconds"] = training["training_seconds"]
        report["candidate"] = candidate
        report["training_configuration"] = training["configuration"]
        report["gate"] = gates.compare(config, before, candidate)
        if report["gate"]["accepted"]:
            allowed.append("candidate")
    report["parent_unchanged"] = state.checkpoint_sha256(parent) == parent_sha
    if not report["parent_unchanged"]:
        raise RuntimeError("父检查点被修改")
    save(folder / "measurement.json", report)
    selection = model_call(config, {
        "task": task, "before": before["metrics"],
        "candidate": (report["candidate"] or {}).get("metrics"), "gate": report["gate"],
        "allowed_choices": allowed, "instruction": "只选择门禁允许的父或候选；公开验证不代表隐藏泛化。",
    }, "selected", allowed)
    report["selection"] = selection
    report["decision"] = "accept" if selection["choice"] == "candidate" else ("reject" if training else "keep")
    if selection["choice"] == "candidate":
        selected = training["checkpoint"]
    report["selected"] = baseline.evaluate(config, selected, config["data"]["validation"])
    report["selected_sha256"] = state.checkpoint_sha256(selected)
    # 只在本地做预测检查；样本原文不会发到模型服务或 SwanLab。
    with Path(config["data"]["validation"]).open(encoding="utf-8") as f:
        samples = [json.loads(next(f)) for _ in range(3)]
    predictions = baseline.predict(config, selected, samples)
    if len(predictions) != len(samples):
        raise RuntimeError("预测数量不匹配")
    report["prediction_samples_checked"] = len(predictions)
    save(folder / "report.json", report)
    if publish_cloud:
        try:
            report["swanlab"] = publish(report, folder)
        except Exception as error:
            report["swanlab"] = {"error_type": type(error).__name__, "upload_confirmed": False}
        save(folder / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="允许每任务每轮最多两次真实 PyTRiO 请求")
    parser.add_argument("--publish-swanlab", action="store_true", help="将聚合实验记录发布到团队公开项目")
    parser.add_argument("--output", required=True, help="必须是全新目录")
    parser.add_argument("--parents", help="优化起始检查点清单，含 A/B/C 的 checkpoint、sha256、metric")
    parser.add_argument("--rounds", type=int, choices=range(1, 5), default=1, help="每任务最多 1–4 轮；模型选择 keep 时提前停止")
    args = parser.parse_args()
    if not args.execute:
        parser.error("真实调用需显式 --execute")
    if args.rounds > 1 and not args.parents:
        parser.error("多轮优化必须显式指定已复测的起始检查点")
    parents = load_parents(args.parents) if args.parents else None
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if parents:
        save(output / "initial-parents.json", parents)
        save(output / "best-models.json", parents)
    summary = []
    for task in TASK_DIRS:
        previous = []
        for iteration in range(1, args.rounds + 1):
            round_output = output / f"round-{iteration:02d}" if parents else output
            round_output.mkdir(exist_ok=True)
            stop = False
            try:
                report = run_task(task, round_output, args.publish_swanlab,
                                  parents[task] if parents else None, previous)
                item = {"task": task, "round": iteration, "decision": report["decision"],
                        "action": report["action"], "before": report["before"]["metrics"],
                        "candidate": (report["candidate"] or {}).get("metrics"),
                        "selected": report["selected"]["metrics"], "swanlab": report.get("swanlab"),
                        "tokens": sum(report[k].get("usage", {}).get("total_tokens", 0)
                                      for k in ("diagnosis", "selection"))}
                if parents:
                    previous.append({"parent_sha256": report["parent_sha256"], "action_key": report["action_key"],
                                     "action": report["action"], "before": item["before"],
                                     "candidate": item["candidate"], "gate": report["gate"], "decision": item["decision"]})
                    config = load_config(ROOT / "configs" / f"harness-{task.lower()}.member.json")
                    parents[task] = {"checkpoint": report["selected"]["checkpoint"],
                                     "sha256": report["selected_sha256"],
                                     "metric": item["selected"][config["gates"]["metric"]]}
                    save(output / "best-models.json", parents)
                stop = report["decision"] == "keep"
            except Exception as error:
                item = {"task": task, "round": iteration, "error_type": type(error).__name__}
                stop = True
            summary.append(item)
            save(output / "summary.json", summary)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            if stop:
                break
    return int(any("error_type" in x or (args.publish_swanlab and "error_type" in (x.get("swanlab") or {}))
                   for x in summary))


if __name__ == "__main__":
    raise SystemExit(main())
