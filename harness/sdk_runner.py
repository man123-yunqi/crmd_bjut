"""官方 workspace.v2 桥接：复用漂移、训练和门禁，不在容器中直连模型服务。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import actions, baseline, drift, gates, llm, state
from .config import DEFAULTS, _merge
from .dataset import read_jsonl
from .sdk_predict import ROOT, TASK_DIRS, load_backend

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
STATE_SCHEMA = "aiplus.sdk.state.v1"


class UploadBudgetExceeded(ValueError):
    """本地可选上传超限；与宿主合同/RPC 错误分开处理。"""


def _optional_time_available(config: dict) -> bool:
    deadline = config.get("_deadline_monotonic")
    return deadline is None or time.monotonic() < float(deadline)


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def public_metrics(summary: Any, metric: str, *, allow_flat: bool = False) -> dict[str, Any] | None:
    """读取已确证的宿主结构，不递归找分数、不用本地测量补造。

    v5 的 host_metric_contract 证实：start.current_validation 平铺主指标，
    candidate_response.summary.metrics 则为嵌套指标。仅父指标允许平铺；
    兼容旧离线宿主的 metrics 包装，两处值冲突时拒绝。
    """
    if not isinstance(summary, dict):
        return None
    metrics = summary.get("metrics")
    if allow_flat and metric in summary:
        if isinstance(metrics, dict) and metric in metrics:
            nested = gates._primary(metrics, metric)
            direct = gates._primary(summary, metric)
            if nested is None or direct is None or nested != direct:
                return None
        metrics = summary
    value = metrics.get(metric) if isinstance(metrics, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return dict(metrics)


def _copy_code(source: Path, target: Path, profile: dict | None = None) -> list[str]:
    target.mkdir(parents=True, exist_ok=False)
    paths = []
    for item in sorted(source.glob("*.py")):
        shutil.copy2(item, target / item.name)
        paths.append("baselines/" + item.name)
    (target / "configs").mkdir()
    if profile is not None:
        name = profile["profile"] + ".json"
        _write(target / "configs" / name, profile)
        paths.append("baselines/configs/" + name)
    else:
        for item in sorted((source / "configs").glob("*.json")):
            shutil.copy2(item, target / "configs" / item.name)
            paths.append("baselines/configs/" + item.name)
    return paths


def _check_upload(directory: Path, rnd, kind: str) -> None:
    files = [p for p in directory.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    limit = rnd.limits.get(kind + "_upload_bytes_per_round", 64 * 1024 * 1024)
    if type(limit) is not int or limit < 0:
        raise ValueError("无效的宿主上传预算")
    if len(files) > 64 or total > min(limit, 64 * 1024 * 1024):
        raise UploadBudgetExceeded(f"{kind} 上传超过文件数或字节预算：{len(files)} 个，{total} 字节")


def _setup(rnd, work: Path) -> tuple[dict, dict, Path, dict]:
    dataset = rnd.dataset_key
    source = ROOT / "tasks" / TASK_DIRS[dataset] / "baselines"
    profile = json.loads((source / "configs" / f"{dataset}.json").read_text(encoding="utf-8"))
    expected_metric = "macro_f1" if dataset == "A" else "rmse"
    expected_direction = "higher" if dataset == "A" else "lower"
    contract = rnd.task
    if (contract.get("task") != profile["task"] or contract.get("metric") != expected_metric
            or contract.get("metric_direction") != expected_direction
            or contract.get("dataset_key", dataset) != dataset):
        raise ValueError("平台冻结任务合同与当前实现不一致，不能猜测任务或自行转换标签")
    expected_unit = {"B": "minutes", "C": "cycles"}.get(dataset)
    if (expected_unit is not None and contract.get("target_unit") is not None
            and contract["target_unit"] != expected_unit):
        raise ValueError("平台目标单位与本地模型不一致")

    paths = rnd.parent.descriptor["checkpoint_paths"]
    if len(paths) != 1 or not paths[0].endswith(".npz"):
        raise ValueError("当前实现只支持一个声明过的 NPZ 父检查点")
    checkpoint = rnd.parent.path(paths[0])
    digest = state.checkpoint_sha256(checkpoint)
    if digest.removeprefix("sha256:") != rnd.parent.checkpoint_sha256.removeprefix("sha256:"):
        raise ValueError("本轮父检查点摘要与实际文件不一致")
    model_module, _ = load_backend(source)
    model = model_module.Model.load(str(checkpoint))
    if (model.meta["task"] != profile["task"] or model.meta.get("profile") != dataset
            or model.meta["classes"] != profile.get("classes", [])):
        raise ValueError("父检查点的任务、profile 或类别与合同不一致")
    if dataset == "B" and model.meta.get("target_unit") != "minutes":
        raise ValueError("B 父检查点必须是分钟单位的 RUL 回归")

    # 保留父模型随机种子和结构，在可写工程中配置，绝不改动 /app 或 /previous。
    profile.update(seed=model.meta["seed"], hidden=model.meta["hidden"])
    _copy_code(source, work / "project" / "baselines", profile)
    raw = json.loads((ROOT / "configs" / f"harness-{dataset.lower()}.member.json").read_text(encoding="utf-8"))
    config = _merge(DEFAULTS, raw)
    config.update(package_root=str(work / "project"), python=os.sys.executable,
                  baseline_checkpoint=str(checkpoint), label_provenance=None)
    config["data"] = {"train": str(rnd.data.train_path), "validation": str(rnd.data.validation_path)}
    config["llm"]["enabled"] = True
    config["swanlab"]["enabled"] = False
    config["gates"].update(metric=expected_metric, direction=expected_direction)
    # C 的已验证主配置是 0.001，而不是 profile 中的默认 0.002。
    if dataset == "C":
        config["actions"].update(learning_rate=0.001, lower_lr_factor=0.5)
    return config, profile, checkpoint, model.meta


def _model(rnd, content: dict, *, selection: bool = False) -> tuple[dict | None, dict]:
    started = time.monotonic()
    system = (
        "你是工业模型自进化系统的决策助手。只依据给出的公开证据和真实历史。"
        "不能改变任务、标签、父检查点或绕过安全门禁。只返回一个 JSON 对象。"
    )
    allowed_actions = tuple(content.get("available_actions") or actions.ACTIONS)
    if selection:
        system += '格式：{"selected_artifact_id":"给定允许列表中的一个标识","reason":"真实选择理由"}。'
    else:
        system += llm.diagnosis_prompt(allowed_actions)
        if rnd.dataset_key == "A":
            system += ("只有 rejected_training_actions 表示当前父与数据上的等价配方已被实测拒绝。"
                       "历史失败不能代表新批次结果；区分新增训练证据与公开验证弱类表现。")
    if rnd.task.get("task") == "regression":
        system += llm.REGRESSION_EVIDENCE_GUIDE
    payload = json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    receipt = rnd.model(
        [{"role": "system", "content": system}, {"role": "user", "content": payload}],
        max_tokens=min(512, rnd.max_output_tokens), temperature=0, enable_thinking=False,
    )
    # RPC/回执失败必须传播，不能伪造调用成功；仅文本解析失败允许规则兜底。
    parsed = llm._extract_json(receipt.text)
    result = parsed if selection else (llm._validate(parsed, allowed_actions) if parsed else None)
    info = {"call_id": receipt.call_id, "model": rnd.model_name,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "prompt_content_bytes": len(system.encode("utf-8")) + len(payload.encode("utf-8")),
            "usage": receipt.response.get("usage", {}), "parsed": result is not None}
    return result, info


def _summary_shape(value: Any, depth: int = 2) -> Any:
    if isinstance(value, dict) and depth > 0:
        return {str(key): _summary_shape(item, depth - 1) for key, item in list(value.items())[:32]}
    return type(value).__name__


def _host_gate(rnd, summary: dict, config: dict) -> dict:
    metric = config["gates"]["metric"]
    current = rnd.frame.get("current_validation")
    before = public_metrics(current, metric, allow_flat=True)
    after = public_metrics(summary, metric)
    parent_path = (f"current_validation.{metric}" if isinstance(current, dict) and metric in current
                   else f"current_validation.metrics.{metric}")
    diagnostics = {"expected_metric": metric, "parent_metric_readable": before is not None,
                   "candidate_metric_readable": after is not None,
                   "parent_metric_path": parent_path if before is not None else None,
                   "candidate_metric_path": f"summary.metrics.{metric}" if after is not None else None,
                   "frame_shape": _summary_shape(rnd.frame), "candidate_shape": _summary_shape(summary)}
    if before is None or after is None:
        return {"accepted": False, "reasons": ["宿主未返回可识别的父模型或候选公开指标，保守保留父模型"],
                "diagnostics": diagnostics}
    return {**gates.compare(config, {"metrics": before}, {"metrics": after}), "diagnostics": diagnostics}


def _condition_risk_gate(before: dict, after: dict) -> dict:
    comparisons, reasons = {}, []
    for metric in ("nasa_score", "max_overestimate"):
        old = gates._primary(before.get("metrics", {}), metric)
        new = gates._primary(after.get("metrics", {}), metric)
        comparisons[metric] = {"before": old, "candidate": new}
        if old is None or new is None or new > old:
            reasons.append(f"{metric} 缺失或高于本轮父模型")
    return {"accepted": not reasons, "comparisons": comparisons, "reasons": reasons,
            "scope": "本队 C 工况实验的额外保守采用约束，不是官方评分规则"}


def _history_preview(history: list[dict]) -> list[dict]:
    # 不向模型无限重发历史正文，也不把旧绝对路径当作可用模型路径。
    keys = ("id", "round_index", "selected_artifact_id", "hypothesis", "change_summary", "reason")
    return [{key: item[key][:180] if key in keys[3:] and isinstance(item[key], str) else item[key]
             for key in keys if key in item} for item in history[-10:]]


def _recipe_key(signature, evaluation_key, config):
    recipe = {"evaluation": evaluation_key, "train_sha256": signature["train_sha256"],
              "parameters": {key: value for key, value in signature["action"].items() if key != "name"},
              "gates": config["gates"], "label_provenance": config.get("label_provenance")}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _hard_local_failure(local_gate, risk_gate):
    return ((local_gate or {}).get("metric_ok") is False
            or (local_gate or {}).get("groups_ok") is False
            or (risk_gate or {}).get("accepted") is False)


def _data_summary(dataset: dict, validation: dict, profile: dict) -> dict:
    summary = {
        "train_rows": int(len(dataset["y"])),
        "validation_rows": int(len(validation["y"])),
        "feature_count": int(len(dataset["paths"])),
    }
    if profile.get("task") == "classification":
        classes = list(profile.get("classes") or [])
        summary["train_class_counts"] = np.bincount(
            np.asarray(dataset["y"], dtype=int), minlength=len(classes)).tolist()
        summary["validation_class_counts"] = np.bincount(
            np.asarray(validation["y"], dtype=int), minlength=len(classes)).tolist()
    else:
        train_y = np.asarray(dataset["y"], dtype=np.float64)
        valid_y = np.asarray(validation["y"], dtype=np.float64)
        boundaries = np.quantile(train_y, [1 / 3, 2 / 3]) if len(train_y) else np.asarray([0.0, 0.0])
        summary["train_target"] = {
            "count": int(len(train_y)), "mean": float(train_y.mean()), "min": float(train_y.min()),
            "max": float(train_y.max()), "p33": float(boundaries[0]), "p67": float(boundaries[1]),
        }
        summary["validation_target"] = {
            "count": int(len(valid_y)), "mean": float(valid_y.mean()), "min": float(valid_y.min()),
            "max": float(valid_y.max()),
        }
        summary["train_group_counts"] = np.bincount(
            np.searchsorted(boundaries, train_y, side="left"), minlength=3).tolist()
        summary["validation_group_counts"] = np.bincount(
            np.searchsorted(boundaries, valid_y, side="left"), minlength=3).tolist()
    return summary


def _round_data_summary(stats, data_hashes, rnd):
    summary = {"round_index": int(rnd.round_index), **stats, **data_hashes}
    for field, expected in (("stage_id", str), ("dataset_version", int)):
        for source in (rnd.frame, rnd.task):
            value = source.get(field)
            if type(value) is expected:
                summary[field] = value
                break
    return summary


def _c_stage_evidence(previous, data, decisions, history):
    old_stage, stage = previous.get("stage_id"), data.get("stage_id")
    if (not history or not old_stage or not stage or old_stage == stage or not decisions
            or decisions[-1]["round_index"] != data["round_index"] - 1):
        return None
    completed = [item["round_index"] for item in decisions if item.get("c_closed_experiment")]
    if len(completed) >= 3 or any(item.get("c_probe_stage") == stage for item in decisions):
        return None
    before = previous.get("value") or {}
    hashes = previous.get("key") or {}
    added = {}
    for split in ("train", "validation"):
        rows, sha = f"{split}_rows", f"{split}_sha256"
        if rows not in before or data[rows] <= before[rows] or not hashes.get(sha) or hashes[sha] == data[sha]:
            return None
        added[split] = data[rows] - before[rows]
    return {"previous_stage_id": old_stage, "stage_id": stage, "added_rows": added,
            "history_record_id": history[-1]["id"], "completed_experiment_rounds": completed}


def _training_signatures(options, config, before, dataset, classes, parent_sha, data_hashes):
    signatures = {}
    pair_head = None
    for name, action in options.items():
        if name not in actions.SDK_TRAINING_ACTIONS and name != actions.C_STAGE_FINETUNE:
            continue
        extra = list(action.get("extra_train_args", config.get("extra_train_args") or []))
        if "--pair-head" in extra:
            if pair_head is None:
                enabled, reason = actions.pair_head_allowed(config, before, dataset, classes)
                pair_head = {"enabled": enabled, "reason": reason}
            if not pair_head["enabled"]:
                extra = [arg for arg in extra if arg != "--pair-head"]
        effective = {"name": name, "epochs": action["epochs"], "learning_rate": action["learning_rate"],
                     "extra_train_args": extra}
        if "batch_size" in action:
            effective["batch_size"] = action["batch_size"]
        signatures[name] = {"parent_checkpoint_sha256": parent_sha, **data_hashes, "action": effective}
    return signatures, pair_head


def _gas_training_batch(saved, train_sha, dataset, reference, config, classes):
    previous = saved.get("gas_training_batch") or {}
    seen = set(previous.get("content_sha256", []))
    if seen and previous["train_sha256"] == train_sha:
        return {**previous, "evidence": {"status": "unchanged", "rows_added": 0, "rows_removed": 0, "shift": None}}
    rows = {}
    for index, (features, label) in enumerate(zip(dataset["x"].astype("<f8", copy=False), dataset["y"])):
        digest = hashlib.sha256(features.tobytes() + int(label).to_bytes(4, "little")).hexdigest()
        rows.setdefault(digest, index)
    evidence = {"status": "first_observation", "rows_added": None, "rows_removed": None, "shift": None}
    if seen:
        added = [index for digest, index in rows.items() if digest not in seen]
        labels = dataset["y"][added].astype(int)
        counts = np.bincount(labels, minlength=len(classes))
        evidence.update(status="insufficient_support", rows_added=len(added),
                        rows_removed=len(seen.difference(rows)),
                        added_class_counts=dict(zip(classes, counts.tolist())))
        if len(added) >= max(1, int(config["gates"].get("min_group_support", 20))):
            subset = {"x": dataset["x"][added], "y": labels, "paths": dataset["paths"]}
            evidence.update(status="measured", shift=drift.compare(reference, subset, config, classes))
    return {"train_sha256": train_sha, "content_sha256": list(rows), "evidence": evidence}


def _gas_recovery_classes(batch, before, min_support):
    evidence = batch["evidence"]
    if not (evidence["shift"] or {}).get("drifted"):
        return []
    groups = before["groups"]
    return [name for name, added in evidence["added_class_counts"].items()
            if added >= min_support and groups.get(f"class:{name}", {}).get("support", 0) >= min_support
            and 0 <= groups[f"class:{name}"].get("recall", 1.0) < 0.5]


def _parent_evaluation_key(work, config, rnd, validation_sha):
    project = work / "project"
    baselines = project / "baselines"
    files = sorted([*baselines.glob("*.py"), *(baselines / "configs").glob("*.json")])
    return {
        "dataset_key": rnd.dataset_key,
        "profile": config["profile"],
        "parent_sha256": rnd.parent.checkpoint_sha256,
        "validation_sha256": validation_sha,
        "worker_sha256": state.checkpoint_sha256(baseline.WORKER),
        "baseline_sha256": {p.relative_to(project).as_posix(): state.checkpoint_sha256(p) for p in files},
        "runtime": [os.sys.version, np.__version__, os.environ.get("BASELINE_CPU_THREADS", "4"),
                    *[os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")]],
    }


def train(rnd):
    started = time.monotonic()
    timing_started = time.perf_counter()
    phase_seconds = {}

    def timed(phase, operation, *args, **kwargs):
        phase_started = time.perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            phase_seconds[phase] = time.perf_counter() - phase_started

    root = Path(os.environ.get("CONTEST_WORK", "/workspace")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"round-{rnd.round_index}-", dir=root))
    config, profile, parent, parent_meta = timed("setup", _setup, rnd, work)
    if rnd.dataset_key == "C":
        config["extra_train_args"] = actions.c_resume_args(config["extra_train_args"], parent_meta)
    if rnd.wall_seconds is not None:
        seconds = float(rnd.wall_seconds)
        if not math.isfinite(seconds) or seconds <= 5:
            raise ValueError("本轮运行预算不足")
        reserve = min(20.0, max(5.0, seconds * 0.15))
        config["_deadline_monotonic"] = started + seconds - reserve

    native = timed("state_workspace", rnd.state_workspace, work / "native-state")
    saved_file = native / "sdk-state.json"
    saved = json.loads(saved_file.read_text(encoding="utf-8")) if saved_file.is_file() else {}
    if saved and (saved.get("schema") != STATE_SCHEMA or saved.get("dataset_key") != rnd.dataset_key):
        raise ValueError("原生状态格式或数据集不匹配")
    history = timed("history", rnd.history)
    classes = profile.get("classes", [])
    validation_sha = timed("validation_sha256_compute", state.checkpoint_sha256, rnd.data.validation_path)
    data_hashes = {"train_sha256": timed("train_sha256_compute", state.checkpoint_sha256, rnd.data.train_path),
                   "validation_sha256": validation_sha}
    summary_key = {**data_hashes, "task": profile["task"], "classes": classes}
    cached_summary = saved.get("data_stats") or {}
    summary_cache_hit = cached_summary.get("key") == summary_key
    regression = profile["task"] == "regression"
    training_cache_hit = (regression and summary_cache_hit and "reference" in saved
                          and cached_summary.get("drift_config") == config["drift"])
    if training_cache_hit:
        dataset = {"paths": cached_summary["paths"]}
        reference, shift = saved["reference"], cached_summary["shift"]
    else:
        dataset = timed("read_training_data", read_jsonl, rnd.data.train_path, profile["task"], classes)
        reference = saved.get("reference") or timed("reference_stats", drift.reference_stats, dataset, profile["task"], classes)
        shift = timed("drift", drift.compare, reference, dataset, config, classes)
    fallbacks = []
    initial_error = None
    evaluation_key = timed("parent_evaluation_key", _parent_evaluation_key, work, config, rnd, validation_sha)
    cached = saved.get("parent_evaluation")
    cache_hit = (isinstance(cached, dict) and cached.get("key") == evaluation_key
                 and isinstance(cached.get("result"), dict) and _optional_time_available(config))
    parent_evaluation = None
    try:
        if cache_hit:
            before = dict(cached["result"])
            if "checkpoint" in before:
                before["checkpoint"] = str(parent)
        else:
            before = timed("evaluate_parent", baseline.evaluate, config, str(parent), str(rnd.data.validation_path))
        metric = before.get("metrics", {}).get(config["gates"]["metric"])
        if isinstance(metric, (int, float)) and not isinstance(metric, bool) and math.isfinite(metric):
            parent_evaluation = {"key": evaluation_key, "result": before}
    except baseline.BaselineError as exc:
        # 本地诊断失败不能伪造测量；仍取得真实模型回执后保守保留父产物。
        initial_error = str(exc)
        before = {"metrics": {}, "groups": {}}
        fallbacks.append({"step": "parent_evaluation", "reason": initial_error})
    available = {item["artifact_id"]: item for item in rnd.artifacts}
    previous_id = saved.get("previous_artifact_id")
    if previous_id not in available or previous_id == rnd.parent.artifact_id:
        previous_id = None

    if summary_cache_hit:
        data_stats = cached_summary["value"]
    else:
        validation_dataset = timed("read_validation_data", read_jsonl, rnd.data.validation_path, profile["task"], classes)
        data_stats = _data_summary(dataset, validation_dataset, profile)
    data_summary = _round_data_summary(data_stats, data_hashes, rnd)
    recent_decisions = saved.get("decisions", [])[-10:]
    c_stage = None
    if (rnd.dataset_key == "C" and parent_meta.get("condition_normalization") and not initial_error
            and _optional_time_available(config) and len(dataset["paths"]) == 24
            and gates._primary(before.get("metrics", {}), "rmse") is not None):
        c_stage = _c_stage_evidence(cached_summary, data_summary, recent_decisions, history)
    options = actions.sdk_options(config, parent_meta, dataset, classes, c_new_stage=c_stage is not None)
    if rnd.round_index == 1 and "condition_finetune" in options:
        options["condition_finetune"]["epochs"] = 60
    if previous_id is None:
        options.pop("rollback", None)
    data_note = " data=" + json.dumps(data_summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    gas_batch = None
    if rnd.dataset_key == "A":
        gas_batch = timed("training_batch_novelty", _gas_training_batch, saved, data_hashes["train_sha256"],
                          dataset, reference, config, classes)
    signatures, pair_head_rule = _training_signatures(
        options, config, before, dataset, classes, rnd.parent.checkpoint_sha256, data_hashes,
    )
    stage_gate_config = config
    if c_stage:
        stage_gate_config = {**config, "gates": {**config["gates"], "min_delta": max(
            config["gates"].get("min_delta", 0.0), actions.C_STAGE_MIN_DELTA)}}
    recipe_keys = {name: _recipe_key(signature, evaluation_key,
                                    stage_gate_config if name == actions.C_STAGE_FINETUNE else config)
                   for name, signature in signatures.items()}
    rejected_actions = {}
    for item in recent_decisions:
        if (item.get("decision") == "reject" and not item.get("error")
                and _hard_local_failure(item.get("local_safety_gate"), item.get("condition_risk_gate"))):
            for name, key in recipe_keys.items():
                if item.get("recipe_key") == key:
                    rejected_actions[name] = item["round_index"]
    recent_evidence = [{"round_index": item["round_index"], "decision": item["decision"],
                        "action": (item.get("action") or {}).get("name"),
                        "reason": (item.get("reason") or "")[:180],
                        "repeat_of_round": item.get("repeat_of_round"),
                        "gate_reasons": {name: item[name].get("reasons", []) for name in
                                         ("local_safety_gate", "condition_risk_gate", "platform_gate") if item.get(name)},
                        "error": (item.get("error") or "")[:180]}
                       for item in recent_decisions]
    min_group_support = int(config["gates"].get("min_group_support", 20))
    same_context = (training_cache_hit and cache_hit and recent_decisions
                    and bool(data_summary.get("stage_id"))
                    and cached_summary.get("stage_id") == data_summary["stage_id"]
                    and recent_decisions[-1]["parent_artifact_id"] == rnd.parent.artifact_id
                    and not recent_decisions[-1].get("error"))
    evidence = {"dataset_key": rnd.dataset_key, "round_index": rnd.round_index,
                "task_contract": rnd.task, "parent_artifact_id": rnd.parent.artifact_id,
                "data_sha256": data_hashes, "min_group_support": min_group_support,
                "local_diagnostics": before, "local_evaluation_error": initial_error, "drift": shift,
                "available_actions": options, "rejected_training_actions": rejected_actions,
                "recent_local_decisions": recent_evidence, "data_summary": data_summary,
                "history": _history_preview(history), "has_previous_checkpoint": previous_id is not None}
    if c_stage:
        evidence["c_new_stage"] = c_stage
    new_shift = None
    if gas_batch:
        evidence["new_training_shift"] = gas_batch["evidence"]
        new_shift = gas_batch["evidence"]["shift"]
    diagnosis, diagnostic_call = timed("model_diagnosis", _model, rnd, evidence)
    if diagnosis is None:
        diagnosis = llm.rule_diagnosis(config, new_shift if new_shift and new_shift["drifted"] else shift,
                                       0.0, previous_id is not None)
    action = options[diagnosis["recommended_action"]]
    recovery_classes = []
    if initial_error or not _optional_time_available(config):
        action = actions.build(config, "keep")
        fallbacks.append({"step": "optimization", "reason": "父模型评估失败或本地计算截止，跳过优化"})
    elif gas_batch and action["name"] == "keep" and "retrain" not in rejected_actions:
        recovery_classes = _gas_recovery_classes(gas_batch, before, max(1, min_group_support))
        if recovery_classes:
            action = options["retrain"]
            fallbacks.append({"step": "drift_recovery_probe", "classes": recovery_classes,
                              "reason": "新增漂移训练样本覆盖当前低召回类别，尝试一次常规短续训，沿用原采用门禁"})
    stage_id = data_summary.get("stage_id")
    if (not initial_error and rnd.dataset_key == "B"
            and not any(item["step"] == "optimization" for item in fallbacks)
            and action["name"] == "keep" and stage_id
            and stage_id != (cached_summary.get("stage_id") or "")
            and "short_finetune" in options and "short_finetune" not in rejected_actions):
        action = options["short_finetune"]
        fallbacks.append({"step": "stage_experiment",
                          "reason": "B 进入新阶段，保留一次真实短续训实验，沿用原采用门禁"})
    # 已验证的任务路径先尝试有限的训练变化。
    # 替换会写入 local_fallbacks，模型仍可选择保留父模型，门禁不降低。
    if (rnd.dataset_key == "B" and action["name"] in actions.TRAINING_ACTIONS
            and "short_finetune" in options and "short_finetune" not in rejected_actions):
        fallbacks.append({"step": "action_substitution",
                          "reason": "B 普通重训改用已验证的 5 epoch log1p 短续训，避免长程重训过拟合公开验证"})
        action = options["short_finetune"]
    if action["name"] in actions.TRAINING_ACTIONS:
        parent_f1 = (before.get("metrics") or {}).get("macro_f1")
        strong_gas_parent = (isinstance(parent_f1, (int, float))
                             and parent_f1 >= float(config.get("actions", {}).get("head_min_parent_f1", 0.85)))
        if (rnd.dataset_key == "C" and not parent_meta.get("condition_normalization")
                and "condition_finetune" in options):
            fallbacks.append({"step": "action_substitution",
                              "reason": "C 未条件化父：普通重训尾部风险不可接受，改用已验证的 condition_finetune"})
            action = options["condition_finetune"]
        elif (rnd.dataset_key == "A" and not recovery_classes and not parent_meta.get("ethylene_head")
              and "fit_ethylene_head" in options and strong_gas_parent):
            fallbacks.append({"step": "action_substitution",
                              "reason": "A 强父且尚无乙烯头：普通续训改用已验证的乙烯头拟合"})
            action = options["fit_ethylene_head"]
    if (c_stage and diagnostic_call["parsed"] and action["name"] == "keep"
            and not any(item["step"] == "optimization" for item in fallbacks)
            and actions.C_STAGE_FINETUNE not in rejected_actions):
        action = options[actions.C_STAGE_FINETUNE]
        fallbacks.append({"step": "stage_experiment",
                          "reason": "C 本轮真实诊断建议保留父模型；新阶段已释放训练和验证样本，补一次短续训对照"})
    # 同一父模型、同一训练/验证数据、同一动作的行为是确定的；已完成测量并被拒绝的实验
    # 原样重跑只会得到同一结果，跳过执行，但仍保留证据供模型决策。
    experiment_signature = signatures.get(action["name"])
    recipe_key = recipe_keys.get(action["name"])
    repeat_of_round = None
    if action["name"] in rejected_actions:
        repeat_of_round = rejected_actions[action["name"]]
        fallbacks.append({"step": "repeat_experiment",
                          "reason": "同一父模型、同一训练/验证数据与同一配置已完成测量并被拒绝，本轮不重复训练"})
        action = actions.build(config, "keep")
    diagnosis_reason = diagnosis.get("cause") or diagnosis.get("rationale") or "根据公开证据保守处理"
    if recovery_classes:
        diagnosis_reason = "新增训练数据覆盖低召回类别 " + "、".join(recovery_classes) + "，验证常规短续训能否恢复"
    if action["name"] == actions.C_STAGE_FINETUNE:
        added = c_stage["added_rows"]
        diagnosis_reason = (
            f"参考历史 {c_stage['history_record_id']}，从 {c_stage['previous_stage_id']} 进入 {c_stage['stage_id']}，"
            f"新增训练 {added['train']} 条、验证 {added['validation']} 条，本轮父 RMSE {before['metrics']['rmse']:.4f}。"
            "检验继承工况归一化的短续训能否降低当前误差，同时不加重尾部高估。"
        )
    hypothesis = f"{action['name']}：{diagnosis_reason}"[:900]
    calls = [diagnostic_call]
    selected = rnd.parent.artifact_id
    decision = "keep"
    submitted = None
    local_gate = None
    host_gate = None
    training_report = None
    local_after = None
    risk_gate = None
    error = initial_error
    pair_head = None
    eligible = [selected]

    if action["name"] in signatures:
        candidate_gate_config = stage_gate_config if action["name"] == actions.C_STAGE_FINETUNE else config
        if "--pair-head" in (action.get("extra_train_args", config.get("extra_train_args")) or []):
            pair_head = pair_head_rule
        config["extra_train_args"] = experiment_signature["action"]["extra_train_args"]
        # 只捕获本地计算失败。宿主 RPC/计量错误不能吞掉后假装成功。
        try:
            train_started = time.monotonic()
            batch = {"batch_size": action["batch_size"]} if "batch_size" in action else {}
            training_report = timed(
                "training_subprocess", baseline.train,
                config, str(rnd.data.train_path), str(rnd.data.validation_path), str(parent),
                str(work / "training"), action["epochs"], action["learning_rate"],
                f"sdk-{rnd.dataset_key.lower()}-{rnd.round_index}", **batch,
            )
            training_report["wall_seconds_measured_by_harness"] = time.monotonic() - train_started
            local_after = timed("evaluate_candidate", baseline.evaluate, config, training_report["checkpoint"],
                                str(rnd.data.validation_path))
            local_after["training_seconds"] = training_report["wall_seconds_measured_by_harness"]
            local_gate = gates.compare(candidate_gate_config, before, local_after)
            gain = training_report.get("configuration", {}).get("gain_correction", {})
            if rnd.dataset_key == "A" and gain.get("enabled"):
                for name in ("Ethanol", "Acetaldehyde", "Toluene"):
                    old = before.get("groups", {}).get(f"class:{name}", {}).get("recall")
                    new = local_after.get("groups", {}).get(f"class:{name}", {}).get("recall")
                    if old is None or new is None or new < old:
                        local_gate["accepted"] = local_gate["groups_ok"] = False
                        local_gate["reasons"].append(f"A 增益修正：{name} 召回退化或证据缺失")
            if rnd.dataset_key == "C":
                # C 的任何训练动作都可能改变尾部风险；配置参数也能注入工况归一化，
                # 因此不能只按动作名或父模型标记判断是否检查。
                risk_gate = _condition_risk_gate(before, local_after)
        except baseline.BaselineError as exc:
            error = str(exc)
        if error is None:
            candidate = work / "candidate"
            candidate.mkdir()
            shutil.copy2(training_report["checkpoint"], candidate / "checkpoint.npz")
            shutil.copy2(work / "training" / "training.json", candidate / "training.json")
            shutil.copy2(work / "training" / "history.jsonl", candidate / "history.jsonl")
            code_paths = _copy_code(work / "project" / "baselines", candidate / "baselines")
            _write(candidate / "submission.json", {"schema": "aiplus.sdk.artifact.v1",
                   "dataset_key": rnd.dataset_key, "task": profile["task"]})
            code_paths.append("submission.json")
            try:
                _check_upload(candidate, rnd, "candidate")
            except UploadBudgetExceeded as exc:
                error = str(exc)
                fallbacks.append({"step": "candidate_upload", "reason": error})
            if error is None and not _optional_time_available(config):
                error = "本地计算截止，跳过候选提交并保留父产物"
                fallbacks.append({"step": "candidate_upload", "reason": error})
            if error is None:
                # RPC 错误保持传播；只对提交前的本地预算预检降级。
                submitted = timed(
                    "submit_candidate_rpc", rnd.submit_candidate, candidate, hypothesis=hypothesis,
                    change_summary="在本轮平台父检查点上续训；预测代码、配置与真实训练历史一同保存。" + data_note,
                    configuration={"action": action, "extra_train_args": config["extra_train_args"],
                                   "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256},
                    seed=parent_meta["seed"], checkpoint_paths=["checkpoint.npz"],
                    code_paths=code_paths, predict_argv=PREDICT_ARGV,
                )
                host_gate = _host_gate(rnd, submitted.get("summary", {}), candidate_gate_config)
                if (local_gate["accepted"] and host_gate["accepted"]
                        and (risk_gate is None or risk_gate["accepted"])):
                    eligible.append(submitted["artifact_id"])
                decision = "reject"

    elif action["name"] == "rollback" and previous_id:
        # 历史产物只从本帧允许列表恢复并校验，且用其自身的代码进行公开验证。
        restored = rnd.restore_artifact(previous_id, work / "restored")
        descriptor = available[previous_id]["artifact"]
        checkpoints = descriptor["checkpoint_paths"]
        if len(checkpoints) != 1:
            raise ValueError("历史产物检查点不唯一")
        restored_config = dict(config)
        if (restored / "baselines").is_dir():
            restored_config["package_root"] = str(restored)
        try:
            rollback_eval = baseline.evaluate(restored_config, str(restored / checkpoints[0]), str(rnd.data.validation_path))
            if rnd.dataset_key == "C":
                # 与训练分支对称：恢复的模型同样不得让 NASA 或最大高估变差。
                risk_gate = _condition_risk_gate(before, rollback_eval)
            local_gate = gates.compare(config, before, rollback_eval)
            # 不拿旧阶段的平台指标与当前阶段硬比；恢复后当前验证集的本地门禁只作安全检查。
            if local_gate["accepted"] and (risk_gate is None or risk_gate["accepted"]):
                eligible.append(previous_id)
        except baseline.BaselineError as exc:
            error = str(exc)
            fallbacks.append({"step": "rollback_evaluation", "reason": error})

    change_summary = ("已基于平台父检查点完成真实续训并提交候选。" if submitted else
                      "未上线新模型；保留父模型或核验可恢复的历史产物。") + data_note
    selection_evidence = {
        "allowed_artifact_ids": eligible, "parent_artifact_id": rnd.parent.artifact_id,
        "hypothesis": hypothesis, "action": action, "local_safety_gate": local_gate,
        "data_summary": data_summary,
        "min_group_support": min_group_support,
        "local_parent_diagnostics": before, "local_candidate_diagnostics": local_after,
        "condition_risk_gate": risk_gate,
        "platform_gate": host_gate, "platform_current_validation": rnd.frame.get("current_validation"),
        "platform_candidate_summary": submitted.get("summary") if submitted else None,
        "local_error": error,
        "instruction": "只从允许列表选择。候选未通过门禁不可选择；说明真实选择理由。",
    }
    choice = None
    keep_reason = diagnosis["rationale"].strip() if same_context and diagnostic_call["parsed"] else ""
    if _optional_time_available(config):
        if (keep_reason and diagnosis["recommended_action"] == action["name"] == "keep"
                and eligible == [rnd.parent.artifact_id] and not error):
            choice = {"selected_artifact_id": rnd.parent.artifact_id, "reason": keep_reason}
            fallbacks.append({"step": "selection_reuse", "reason": "同阶段、同父、同数据；沿用本轮真实诊断的保留理由"})
        else:
            choice, selection_call = timed("model_selection", _model, rnd, selection_evidence, selection=True)
            calls.append(selection_call)
    else:
        fallbacks.append({"step": "selection_call", "reason": "本地计算截止，使用已取得的真实回执收尾并保留父产物"})
    reason = "模型最终回复无法解析或选择越过安全门禁，保守保留本轮父模型。"
    if choice is None and fallbacks:
        reason = "本地诊断/预算不足，保守保留本轮父模型；详见收尾配置的 local_fallbacks。"
    choice_valid = choice and (choice.get("selected_artifact_id") in eligible
                               and isinstance(choice.get("reason"), str) and choice["reason"].strip())
    if choice_valid:
        selected = choice["selected_artifact_id"]
        reason = choice["reason"][:900]
    if selected != rnd.parent.artifact_id:
        decision = "accept" if submitted and selected == submitted["artifact_id"] else "rollback"
    elif submitted:
        decision = "reject"
    else:
        decision = "error_keep" if error else "keep"

    record = {"schema": "aiplus.sdk.decision.v1", "dataset_key": rnd.dataset_key,
              "round_index": rnd.round_index, "parent_artifact_id": rnd.parent.artifact_id,
              "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
              "selected_artifact_id": selected, "decision": decision,
              "hypothesis": hypothesis, "reason": reason, "action": action,
              "data_summary": data_summary,
              "experiment_signature": experiment_signature, "recipe_key": recipe_key, "repeat_of_round": repeat_of_round,
              "candidate_progress": {"recommended_action": diagnosis["recommended_action"],
                                     "training_attempted": "training_subprocess" in phase_seconds,
                                     "local_passed": (local_gate["accepted"] and (not risk_gate or risk_gate["accepted"]))
                                     if local_gate is not None and action["name"] in signatures else None,
                                     "submitted": submitted is not None, "adopted": decision == "accept"},
              "pair_head": pair_head, "diagnosis": diagnosis, "local_safety_gate": local_gate,
              "platform_gate": host_gate, "local_parent_diagnostics": before,
              "local_candidate_diagnostics": local_after, "condition_risk_gate": risk_gate,
              "history_ids": [row["id"] for row in history],
              "platform_current_validation": rnd.frame.get("current_validation"),
              "platform_candidate": submitted, "model_calls": calls, "error": error,
              "training_report": training_report, "local_fallbacks": fallbacks,
              "parent_evaluation_cache_hit": cache_hit, "data_summary_cache_hit": summary_cache_hit,
              "training_snapshot_cache_hit": training_cache_hit,
              "phase_wall_seconds": dict(phase_seconds),
              "elapsed_seconds": time.monotonic() - started}
    c_finish = {}
    if rnd.dataset_key == "C":
        host_diagnostics = (host_gate or {}).get("diagnostics", {})
        closed = bool(history and not error and submitted and choice_valid and len(calls) == 2
                      and diagnostic_call["parsed"] and local_gate is not None
                      and gates._primary((local_after or {}).get("metrics", {}), "rmse") is not None
                      and host_diagnostics.get("parent_metric_readable")
                      and host_diagnostics.get("candidate_metric_readable"))
        c_finish["c_closed_experiment"] = closed
        if action["name"] == actions.C_STAGE_FINETUNE:
            c_finish["c_stage_experiment"] = c_stage
        record.update(c_finish)
    if gas_batch:
        record["new_training_shift"] = gas_batch["evidence"]
    # 状态保存统计、产物 ID 和 A 的训练行摘要。
    previous = rnd.parent.artifact_id if selected != rnd.parent.artifact_id else previous_id
    recent = list(saved.get("decisions", []))[-9:]
    recent.append({key: record[key] for key in ("round_index", "parent_artifact_id", "selected_artifact_id",
                                               "decision", "hypothesis", "reason", "action",
                                               "local_safety_gate", "condition_risk_gate", "platform_gate",
                                               "experiment_signature", "recipe_key", "repeat_of_round", "error")})
    if rnd.dataset_key == "C":
        recent[-1]["c_closed_experiment"] = closed
        if action["name"] == actions.C_STAGE_FINETUNE and "training_subprocess" in phase_seconds:
            recent[-1]["c_probe_stage"] = c_stage["stage_id"]
    next_state = {"schema": STATE_SCHEMA, "dataset_key": rnd.dataset_key,
                  "reference": reference, "previous_artifact_id": previous,
                  "last_selected_artifact_id": selected, "decisions": recent,
                  "data_stats": {"key": summary_key, "value": data_stats}}
    if regression:
        next_state["data_stats"].update(paths=dataset["paths"], shift=shift, drift_config=config["drift"])
    next_state["data_stats"]["stage_id"] = data_summary.get("stage_id")
    if parent_evaluation is not None:
        next_state["parent_evaluation"] = parent_evaluation
    if gas_batch:
        next_state["gas_training_batch"] = gas_batch
    _write(saved_file, next_state)
    archive = native / "round-records"
    archive.mkdir(exist_ok=True)
    _write(archive / f"round-{rnd.round_index:02d}.json", record)
    _write(native / "last-decision.json", record)
    state_skip = None
    if not _optional_time_available(config):
        state_skip = "本地计算截止，跳过可选状态上传并尽快完成本轮"
    else:
        try:
            _check_upload(native, rnd, "state")
        except UploadBudgetExceeded as exc:
            state_skip = str(exc)
    if state_skip is None:
        timed("save_state_rpc", rnd.save_state, native)
    else:
        fallbacks.append({"step": "state_upload", "reason": state_skip})
        # 状态未上传时，以 stderr 和真实 finish 配置留下原因，不伪称状态已保存。
        print(json.dumps({"event": "local_state_skipped", "reason": state_skip}, ensure_ascii=False),
              file=os.sys.stderr, flush=True)
    result = timed(
        "finish_rpc", rnd.finish, selected_artifact_id=selected, hypothesis=hypothesis,
        change_summary=change_summary, reason=reason,
        configuration={"action": action, "decision": decision,
                       "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
                       "host_metric_contract": host_gate.get("diagnostics") if host_gate else None,
                       "repeat_of_round": repeat_of_round,
                       "local_fallbacks": fallbacks, "state_saved": state_skip is None, **c_finish},
        seed=parent_meta["seed"], history_ids=[row["id"] for row in history],
        model_call_ids=list(rnd.call_ids),
    )
    print(json.dumps({"event": "sdk_round_timing", "dataset_key": rnd.dataset_key,
                      "round_index": rnd.round_index, "decision": decision,
                      "phase_wall_seconds": phase_seconds,
                      "round_wall_seconds": time.perf_counter() - timing_started}),
          file=os.sys.stderr, flush=True)
    return result
