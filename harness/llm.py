"""共享诊断提示、校验和规则兜底。

正式容器由 sdk_runner 调用宿主；本地 CLI 的 HTTP 客户端延迟导入且不进入镜像。
"""

from __future__ import annotations

import json
import re
from typing import Any

from .actions import ACTIONS, canonical

REGRESSION_EVIDENCE_GUIDE = (
    "回归诊断中 metrics 是全体验证样本，groups.<组名> 是对应组。"
    "mean_signed_error = 预测 − 真值，单位见 target_unit；正为平均高估、负为平均低估、零为无净偏差。"
    "overestimate_fraction 是严格高估样本的比例；它与平均偏差描述不同。"
    "判断组偏差须引用该组的 mean_signed_error 和 support；缺少对应字段或低于 min_group_support 时标为证据不足。"
    "RMSE、MAE、整体偏差和其他组的值都不能推出某组的偏差方向。"
)


def diagnosis_prompt(allowed_actions=ACTIONS):
    return (
        "你是工业模型训练 Harness 的诊断模块，接收漂移证据、验证指标与真实历史。"
        "仅回复一个紧凑 JSON 对象，格式："
        '{"drift_detected": bool, "severity": "low|medium|high", '
        '"cause": "简短原因", "recommended_action": '
        + json.dumps(list(allowed_actions))
        + ' 中的一项, "rationale": "基于真实证据的理由"}。'
        "不得发明允许列表以外的动作。无漂移不等于没有改进空间；"
        "若给定有具体机制、且同父同数据尚未失败的有限实验，可以建议实验，不能编造退化。"
        "new_training_shift 若标记为 measured，表示新增训练行与参考分布的差异；它是漂移证据，不是验证分数。"
        "rejected_training_actions 表示同父同数据和相同训练配置已测而未采用，优先看其他有依据的动作。"
        "既无退化证据也无合理未试实验时优先 keep。实验不等于采用，仍须通过本地与宿主门禁。"
        "回归任务须比较已提供的 NASA 与高估尾部；不能把 low 组恶化说成所有组改善。"
        "只引用给定数字，不用理由覆盖测量，不将公开验证选择结果说成独立泛化证明。"
    )


SYSTEM_PROMPT = diagnosis_prompt()


class LLMResult(dict):
    pass


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|```\s*$", "", text.strip(), flags=re.MULTILINE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _validate(payload: dict[str, Any], allowed_actions=ACTIONS) -> dict[str, Any] | None:
    action = canonical(payload.get("recommended_action"), allowed_actions)
    if action is None:
        return None
    severity = str(payload.get("severity", "medium")).lower()
    if severity not in ("low", "medium", "high"):
        severity = "medium"
    return {
        "drift_detected": bool(payload.get("drift_detected", False)),
        "severity": severity,
        "cause": str(payload.get("cause", ""))[:500],
        "recommended_action": action,
        "rationale": str(payload.get("rationale", ""))[:1000],
    }


def call(config: dict[str, Any], evidence: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """开发机调用入口；正式 SDK 模式直接通过 rnd.model() 取得宿主回执。"""
    if not (config.get("llm") or {}).get("enabled"):
        return None, "disabled"
    try:
        from .local_llm import call as local_call
    except ModuleNotFoundError:
        return None, "提交镜像不包含外部客户端；请使用官方 SDK 入口"
    return local_call(config, evidence)


def rule_diagnosis(
    config: dict[str, Any],
    drift: dict[str, Any],
    perf_worsening: float,
    has_previous: bool,
) -> dict[str, Any]:
    settings = config["drift"]
    severe = float(settings.get("metric_drop_threshold", 0.1))
    force_rollback = bool(settings.get("force_rollback_on_drop", True))

    drift_detected = bool(drift.get("drifted"))
    if perf_worsening > severe and has_previous and force_rollback:
        action, severity = "rollback", "high"
        cause = "performance dropped beyond the rollback threshold"
    elif perf_worsening > severe / 2:
        action, severity = "retrain_lower_lr", "high"
        cause = "clear performance regression after the new batch"
    elif drift_detected:
        action, severity = "retrain", "medium"
        cause = "input or label distribution shifted"
    elif perf_worsening > 0:
        action, severity = "retrain", "low"
        cause = "mild metric degradation"
    else:
        action, severity = "keep", "low"
        cause = "no meaningful degradation detected"

    return {
        "drift_detected": drift_detected,
        "severity": severity,
        "cause": cause,
        "recommended_action": action,
        "rationale": (
            f"rule fallback: max_psi={drift.get('max_psi', 0):.3f}, "
            f"max_ks={drift.get('max_ks', 0):.3f}, "
            f"worsening={perf_worsening:+.2%}"
        ),
        "source": "rules",
    }
