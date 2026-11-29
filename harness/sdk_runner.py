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
        if model.meta.get("condition_normalization"):
            config["extra_train_args"] = []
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
    if rnd.task.get("task") == "regression":
        system += llm.REGRESSION_EVIDENCE_GUIDE
    receipt = rnd.model(
        [{"role": "system", "content": system},
         {"role": "user", "content": json.dumps(content, ensure_ascii=False, allow_nan=False)}],
        max_tokens=min(512, rnd.max_output_tokens), temperature=0, enable_thinking=False,
    )
    # RPC/回执失败必须传播，不能伪造调用成功；仅文本解析失败允许规则兜底。
    parsed = llm._extract_json(receipt.text)
    result = parsed if selection else (llm._validate(parsed, allowed_actions) if parsed else None)
    info = {"call_id": receipt.call_id, "model": rnd.model_name,
            "elapsed_seconds": round(time.monotonic() - started, 3),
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
    return [{key: item[key] for key in keys if key in item} for item in history[-10:]]


def _training_signatures(options, config, before, dataset, classes, parent_sha, data_hashes):
    signatures = {}
    pair_head = None
    for name, action in options.items():
        if name not in actions.SDK_TRAINING_ACTIONS:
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
    """Detect newly available training rows without using sample IDs as inputs."""
    previous = saved.get("gas_training_batch")
    if previous and previous["train_sha256"] == train_sha:
        return previous
    ids = [hashlib.sha256(identity.encode("utf-8")).hexdigest() for identity in dataset["ids"]]
    evidence = {"status": "first_observation", "rows_added": None, "rows_removed": None, "shift": None}
    if previous:
        seen = set(previous["row_sha256"])
        added = [index for index, identity in enumerate(ids) if identity not in seen]
        evidence.update(status="insufficient_support", rows_added=len(added), rows_removed=len(seen.difference(ids)))
        if len(added) >= max(1, int(config["gates"].get("min_group_support", 20))):
            subset = {"x": dataset["x"][added], "y": dataset["y"][added], "paths": dataset["paths"]}
            evidence.update(status="measured", shift=drift.compare(reference, subset, config, classes))
    return {"train_sha256": train_sha, "row_sha256": ids, "evidence": evidence}


def train(rnd):
    started = time.monotonic()
    root = Path(os.environ.get("CONTEST_WORK", "/workspace")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"round-{rnd.round_index}-", dir=root))
    config, profile, parent, parent_meta = _setup(rnd, work)
    if rnd.wall_seconds is not None:
        seconds = float(rnd.wall_seconds)
        if not math.isfinite(seconds) or seconds <= 5:
            raise ValueError("本轮运行预算不足")
        reserve = min(20.0, max(5.0, seconds * 0.15))
        config["_deadline_monotonic"] = started + seconds - reserve

    native = rnd.state_workspace(work / "native-state")
    saved_file = native / "sdk-state.json"
    saved = json.loads(saved_file.read_text(encoding="utf-8")) if saved_file.is_file() else {}
    if saved and (saved.get("schema") != STATE_SCHEMA or saved.get("dataset_key") != rnd.dataset_key):
        raise ValueError("原生状态格式或数据集不匹配")
    history = rnd.history()
    available = {item["artifact_id"]: item for item in rnd.artifacts}
    previous_id = saved.get("previous_artifact_id")
    if previous_id not in available or previous_id == rnd.parent.artifact_id:
        previous_id = None
    data_hashes = {name: state.checkpoint_sha256(path) for name, path in (
        ("train_sha256", rnd.data.train_path), ("validation_sha256", rnd.data.validation_path))}
    stage_key = f"{getattr(rnd, 'stage_id', '')}|{data_hashes['train_sha256']}|{data_hashes['validation_sha256']}"
    fallbacks = []
    initial_error = None
    try:
        before = baseline.evaluate(config, str(parent), str(rnd.data.validation_path))
    except baseline.BaselineError as exc:
        # 本地诊断失败不能伪造测量；仍取得真实模型回执后保守保留父产物。
        initial_error = str(exc)
        before = {"metrics": {}, "groups": {}}
        fallbacks.append({"step": "parent_evaluation", "reason": initial_error})
    # 仅在“同 stage、同父 checkpoint、同 train/validation、真实 keep 且未提交候选”
    # 这一已被验收的复用边界内跳过数据证据。不能跨数据/阶段复用，也不能据此跳训。
    reuse = saved.get("c_last_keep_diagnosis") or {}
    if not isinstance(reuse, dict):
        reuse = {}
    reuse_ok = (rnd.dataset_key == "C" and not initial_error and _optional_time_available(config)
                and reuse.get("stage_key") == stage_key
                and reuse.get("parent_artifact_id") == rnd.parent.artifact_id
                and reuse.get("parent_checkpoint_sha256") == rnd.parent.checkpoint_sha256
                and reuse.get("data_sha256") == data_hashes
                and reuse.get("decision") == "keep"
                and reuse.get("candidate_submitted") is False
                and isinstance(reuse.get("diagnosis"), dict)
                and reuse["diagnosis"].get("recommended_action") == "keep")
    if reuse_ok:
        # 缓存命中的 keep 已包含本轮决策所需全部信息；训练数据只用于生成
        # 这次不会发送的诊断证据。跳过 38 MiB JSONL 解析与漂移计算。
        dataset = None
        reference = saved.get("reference")
        shift = None
        # 动作表只需要特征路径，不需要逐行数值；用与已验证数据相同的 C 特征 schema
        # 复原完整动作集合，避免缩小模型可选范围。
        fast_train = {"paths": [json.dumps([["key", "features"], ["index", index]], separators=(",", ":"))
                                for index in range(24)]}
        options = actions.sdk_options(config, parent_meta, fast_train, profile.get("classes", []))
        if previous_id is None:
            options.pop("rollback", None)
        signatures = {}
        pair_head_rule = None
        gas_batch = None
    else:
        dataset = read_jsonl(rnd.data.train_path, profile["task"], profile.get("classes", []))
        reference = saved.get("reference") or drift.reference_stats(dataset, profile["task"], profile.get("classes", []))
        shift = drift.compare(reference, dataset, config, profile.get("classes", []))
        options = actions.sdk_options(config, parent_meta, dataset, profile.get("classes", []))
        if previous_id is None:
            options.pop("rollback", None)
        gas_batch = None
        if rnd.dataset_key == "A":
            gas_batch = _gas_training_batch(saved, data_hashes["train_sha256"], dataset, reference, config, profile["classes"])
            for head in ("sensor_gain_head", "six_class_head"):
                if (parent_meta.get(head) or {}).get("train_sha256") == data_hashes["train_sha256"]:
                    options.pop("fit_" + head, None)
        signatures, pair_head_rule = _training_signatures(
            options, config, before, dataset, profile.get("classes", []), rnd.parent.checkpoint_sha256, data_hashes,
        )
    recent_decisions = saved.get("decisions", [])[-10:]
    rejected_actions = {}
    for item in recent_decisions:
        if item.get("decision") == "reject" and not item.get("error"):
            for name, signature in signatures.items():
                if item.get("experiment_signature") == signature:
                    rejected_actions[name] = item.get("round_index")
    min_group_support = int(config["gates"].get("min_group_support", 20))
    evidence = {"dataset_key": rnd.dataset_key, "round_index": rnd.round_index,
                "task_contract": rnd.task, "parent_artifact_id": rnd.parent.artifact_id,
                "data_sha256": data_hashes, "min_group_support": min_group_support,
                "local_diagnostics": before, "local_evaluation_error": initial_error, "drift": shift,
                "available_actions": options, "rejected_training_actions": rejected_actions,
                "recent_local_decisions": recent_decisions,
                "history": _history_preview(history), "has_previous_checkpoint": previous_id is not None}
    new_shift = None
    if gas_batch:
        evidence["new_training_shift"] = gas_batch["evidence"]
        new_shift = gas_batch["evidence"]["shift"]
    diagnosis, diagnostic_call = None, None
    diagnosis_source = "model"
    if reuse_ok:
        diagnosis = reuse["diagnosis"]
        diagnosis_source = "model_reused"
    else:
        diagnosis, diagnostic_call = _model(rnd, evidence)
        if diagnosis is None:
            diagnosis = llm.rule_diagnosis(config, new_shift if new_shift and new_shift["drifted"] else shift,
                                           0.0, previous_id is not None)
            diagnosis_source = "rule"
    action = options[diagnosis["recommended_action"]]
    if initial_error or not _optional_time_available(config):
        action = actions.build(config, "keep")
        fallbacks.append({"step": "optimization", "reason": "父模型评估失败或本地计算截止，跳过优化"})
    # 已验证的任务路径先尝试有限的训练变化。
    # 替换会写入 local_fallbacks，模型仍可选择保留父模型，门禁不降低。
    if rnd.dataset_key == "B" and action["name"] in (*actions.TRAINING_ACTIONS, "short_finetune"):
        for preferred in ("spectral_finetune", "weighted_short_finetune"):
            if preferred in options and preferred not in rejected_actions:
                fallbacks.append({"step": "action_substitution",
                                  "reason": f"B 原始尺度父与当前训练支持满足条件，优先尝试 {preferred}"})
                action = options[preferred]
                break
    if action["name"] in actions.TRAINING_ACTIONS:
        parent_f1 = (before.get("metrics") or {}).get("macro_f1")
        strong_gas_parent = (isinstance(parent_f1, (int, float))
                             and parent_f1 >= float(config.get("actions", {}).get("head_min_parent_f1", 0.85)))
        new_gas_drift = new_shift and new_shift["drifted"]
        gas_pair_confusion = pair_head_rule and pair_head_rule["enabled"]
        if (rnd.dataset_key == "C" and not parent_meta.get("condition_normalization")
                and "condition_finetune" in options):
            fallbacks.append({"step": "action_substitution",
                              "reason": "C 未条件化父：普通重训尾部风险不可接受，改用已验证的 condition_finetune"})
            action = options["condition_finetune"]
        elif ("fit_sensor_gain_head" in options and "fit_sensor_gain_head" not in rejected_actions
              and (new_gas_drift or (not parent_meta.get("sensor_gain_head") and (strong_gas_parent or gas_pair_confusion)))):
            fallbacks.append({"step": "action_substitution",
                              "reason": "A 存在适合做校正的父模型、气体混淆或新增训练漂移，尝试传感器增益校正"})
            action = options["fit_sensor_gain_head"]
        elif ("fit_six_class_head" in options and "fit_six_class_head" not in rejected_actions
              and (strong_gas_parent or new_gas_drift or "fit_sensor_gain_head" in rejected_actions)):
            fallbacks.append({"step": "action_substitution",
                              "reason": "A 已有强父、出现新增训练漂移或增益校正未获采用，尝试有训练侧支持的六分类校正"})
            action = options["fit_six_class_head"]
        elif (rnd.dataset_key == "A" and not parent_meta.get("ethylene_head")
              and "fit_ethylene_head" in options and strong_gas_parent):
            fallbacks.append({"step": "action_substitution",
                              "reason": "A 强父且尚无乙烯头：普通续训改用已验证的乙烯头拟合"})
            action = options["fit_ethylene_head"]
    # 同一父模型、同一训练/验证数据、同一动作的行为是确定的；已完成测量并被拒绝的实验
    # 原样重跑只会得到同一结果，跳过执行，但仍保留证据供模型决策。
    experiment_signature = signatures.get(action["name"])
    repeat_of_round = None
    if action["name"] in rejected_actions:
        repeat_of_round = rejected_actions[action["name"]]
        fallbacks.append({"step": "repeat_experiment",
                          "reason": "同一父模型、同一训练/验证数据与同一配置已完成测量并被拒绝，本轮不重复训练"})
        action = actions.build(config, "keep")
    hypothesis = (f"{action['name']}：{diagnosis.get('cause') or diagnosis.get('rationale') or '根据公开证据保守处理'}")[:900]
    calls = [diagnostic_call] if diagnostic_call is not None else []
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

    if action["name"] in actions.SDK_TRAINING_ACTIONS:
        if "--pair-head" in (action.get("extra_train_args", config.get("extra_train_args")) or []):
            pair_head = pair_head_rule
        config["extra_train_args"] = experiment_signature["action"]["extra_train_args"]
        # 只捕获本地计算失败。宿主 RPC/计量错误不能吞掉后假装成功。
        try:
            train_started = time.monotonic()
            batch = {"batch_size": action["batch_size"]} if "batch_size" in action else {}
            training_report = baseline.train(
                config, str(rnd.data.train_path), str(rnd.data.validation_path), str(parent),
                str(work / "training"), action["epochs"], action["learning_rate"],
                f"sdk-{rnd.dataset_key.lower()}-{rnd.round_index}", **batch,
            )
            training_report["wall_seconds_measured_by_harness"] = time.monotonic() - train_started
            local_after = baseline.evaluate(config, training_report["checkpoint"], str(rnd.data.validation_path))
            local_after["training_seconds"] = training_report["wall_seconds_measured_by_harness"]
            local_gate = gates.compare(config, before, local_after)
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
                submitted = rnd.submit_candidate(
                    candidate, hypothesis=hypothesis,
                    change_summary="在本轮平台父检查点上续训；预测代码、配置与真实训练历史一同保存。",
                    configuration={"action": action, "extra_train_args": config["extra_train_args"],
                                   "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256},
                    seed=parent_meta["seed"], checkpoint_paths=["checkpoint.npz"],
                    code_paths=code_paths, predict_argv=PREDICT_ARGV,
                )
                host_gate = _host_gate(rnd, submitted.get("summary", {}), config)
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
                      "未上线新模型；保留父模型或核验可恢复的历史产物。")
    selection_evidence = {
        "allowed_artifact_ids": eligible, "parent_artifact_id": rnd.parent.artifact_id,
        "hypothesis": hypothesis, "action": action, "local_safety_gate": local_gate,
        "min_group_support": min_group_support,
        "local_parent_diagnostics": before, "local_candidate_diagnostics": local_after,
        "condition_risk_gate": risk_gate,
        "platform_gate": host_gate, "platform_current_validation": rnd.frame.get("current_validation"),
        "platform_candidate_summary": submitted.get("summary") if submitted else None,
        "local_error": error,
        "instruction": "只从允许列表选择。候选未通过门禁不可选择；说明真实选择理由。",
    }
    if (rnd.dataset_key == "C" and diagnosis_source == "model_reused"
            and eligible == [rnd.parent.artifact_id]):
        # 复用真实 keep 后只有父产物可选；完整诊断已归档，无需再次发送给模型。
        selection_evidence = {
            "allowed_artifact_ids": eligible,
            "parent_artifact_id": rnd.parent.artifact_id,
            "action": "keep", "diagnosis_source": diagnosis_source,
            "stage_key": stage_key,
            "instruction": "只允许选择给定父产物并说明理由。",
        }
    choice = None
    if _optional_time_available(config):
        choice, selection_call = _model(rnd, selection_evidence, selection=True)
        calls.append(selection_call)
    else:
        fallbacks.append({"step": "selection_call", "reason": "本地计算截止，使用已取得的真实回执收尾并保留父产物"})
    if not rnd.call_ids:
        fallback_choice, protocol_call = _model(
            rnd, {"allowed_artifact_ids": eligible,
                  "instruction": "仅从允许列表返回一个选择；这是协议要求的真实模型回执。"},
            selection=True,
        )
        calls.append(protocol_call)
        fallbacks.append({"step": "protocol_model_call",
                          "reason": "复用了上一轮真实诊断，但本轮仍必须保留至少一次真实模型回执"})
        if choice is None:
            choice = fallback_choice
    reason = "模型最终回复无法解析或选择越过安全门禁，保守保留本轮父模型。"
    if choice is None and fallbacks:
        reason = "本地诊断/预算不足，保守保留本轮父模型；详见收尾配置的 local_fallbacks。"
    if (choice and choice.get("selected_artifact_id") in eligible
            and isinstance(choice.get("reason"), str) and choice["reason"].strip()):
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
              "experiment_signature": experiment_signature, "repeat_of_round": repeat_of_round,
              "pair_head": pair_head, "diagnosis": diagnosis, "diagnosis_source": diagnosis_source,
              "stage_key": stage_key, "data_sha256": data_hashes,
              "local_safety_gate": local_gate,
              "platform_gate": host_gate, "local_parent_diagnostics": before,
              "local_candidate_diagnostics": local_after, "condition_risk_gate": risk_gate,
              "history_ids": [row["id"] for row in history],
              "platform_current_validation": rnd.frame.get("current_validation"),
              "platform_candidate": submitted, "model_calls": calls, "error": error,
              "training_report": training_report, "local_fallbacks": fallbacks,
              "elapsed_seconds": time.monotonic() - started}
    if gas_batch:
        record["new_training_shift"] = gas_batch["evidence"]
    # 状态保存统计、产物 ID 和 A 的训练行摘要。
    previous = rnd.parent.artifact_id if selected != rnd.parent.artifact_id else previous_id
    recent = list(saved.get("decisions", []))[-9:]
    recent.append({key: record[key] for key in ("round_index", "parent_artifact_id", "selected_artifact_id",
                                               "decision", "hypothesis", "reason", "action",
                                               "local_safety_gate", "condition_risk_gate", "platform_gate",
                                               "experiment_signature", "repeat_of_round", "error")})
    next_state = {"schema": STATE_SCHEMA, "dataset_key": rnd.dataset_key,
                  "reference": reference, "previous_artifact_id": previous,
                  "last_selected_artifact_id": selected, "decisions": recent}
    if (rnd.dataset_key == "C" and not initial_error
            and diagnosis_source in ("model", "model_reused")
            and action["name"] == "keep"
            and diagnosis.get("recommended_action") == "keep"
            and decision == "keep"
            and submitted is None and not error):
        next_state["c_last_keep_diagnosis"] = {
            "round_index": rnd.round_index, "stage_key": stage_key,
            "parent_artifact_id": rnd.parent.artifact_id,
            "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
            "data_sha256": dict(data_hashes), "decision": "keep",
            "candidate_submitted": False, "diagnosis": diagnosis,
        }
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
        rnd.save_state(native)
    else:
        fallbacks.append({"step": "state_upload", "reason": state_skip})
        # 状态未上传时，以 stderr 和真实 finish 配置留下原因，不伪称状态已保存。
        print(json.dumps({"event": "local_state_skipped", "reason": state_skip}, ensure_ascii=False),
              file=os.sys.stderr, flush=True)
    return rnd.finish(selected_artifact_id=selected, hypothesis=hypothesis,
                      change_summary=change_summary, reason=reason,
                      configuration={"action": action, "decision": decision,
                                     "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
                                     "host_metric_contract": host_gate.get("diagnostics") if host_gate else None,
                                     "repeat_of_round": repeat_of_round,
                                     "local_fallbacks": fallbacks, "state_saved": state_skip is None},
                      seed=parent_meta["seed"], history_ids=[row["id"] for row in history],
                      model_call_ids=list(rnd.call_ids))
