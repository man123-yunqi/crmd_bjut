"""PyTRiO (OpenAI-compatible) diagnosis client with a rule-based fallback.

Only the platform-approved endpoint may be used.  `enable_thinking` is passed
as a top-level field; it is supported by PyTRiO and cuts token usage sharply.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from .actions import ACTIONS, canonical

SYSTEM_PROMPT = (
    "You are the diagnosis module of an industrial model training harness. "
    "You receive distribution-drift evidence and validation metrics. "
    "Reply with one compact JSON object and nothing else. "
    'Schema: {"drift_detected": bool, "severity": "low|medium|high", '
    '"cause": "short string", "recommended_action": one of '
    + json.dumps(list(ACTIONS))
    + ', "rationale": "short string"}. '
    "Never invent actions outside the list. Prefer keep when there is no "
    "evidence of degradation."
)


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


def _validate(payload: dict[str, Any]) -> dict[str, Any] | None:
    action = canonical(payload.get("recommended_action"))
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
    """Return (diagnosis, error).  Never raises; the loop must keep running."""
    settings = config.get("llm") or {}
    if not settings.get("enabled"):
        return None, "disabled"
    key = os.environ.get(settings.get("api_key_env", "PYTRIO_API_KEY"), "").strip()
    if not key:
        return None, "missing API key"
    if key.startswith("trio_1b") and "***" in key:
        return None, "masked API key"

    body = {
        "model": settings.get("model", "Qwen/Qwen3.5-4B"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
        ],
        "max_tokens": int(settings.get("max_tokens", 512)),
        "temperature": 0,
        "enable_thinking": bool(settings.get("enable_thinking", False)),
    }
    request = urllib.request.Request(
        settings.get("base_url", "https://pytrio.com/api/openai/v1").rstrip("/")
        + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    timeout = float(settings.get("timeout", 90))
    attempts = int(settings.get("retries", 2))
    started = time.monotonic()
    data = None
    last_error = None
    for attempt in range(max(1, attempts)):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            return None, f"HTTP {exc.code}: {detail}"
        except Exception as exc:  # noqa: BLE001 - network failures must not stop the loop
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max(1, attempts):
                continue
            return None, last_error
    if data is None:
        return None, last_error or "no response"

    choices = data.get("choices") or []
    if not choices:
        return None, "no choices in response"
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    parsed = _extract_json(content)
    if parsed is None:
        return None, "response content was not valid JSON"
    validated = _validate(parsed)
    if validated is None:
        return None, "recommended_action outside whitelist"
    validated["source"] = "llm"
    validated["model"] = body["model"]
    validated["usage"] = data.get("usage") or {}
    validated["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return validated, None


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
