"""仅供开发机使用的 PyTRiO HTTP 客户端；通过 .dockerignore 排除出提交镜像。"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


def call(config: dict[str, Any], evidence: dict[str, Any]):
    from .llm import SYSTEM_PROMPT, _extract_json, _validate

    settings = config.get("llm") or {}
    key = os.environ.get(settings.get("api_key_env", "PYTRIO_API_KEY"), "").strip()
    if not key:
        return None, "missing API key"
    if key.startswith("trio_1b") and "***" in key:
        return None, "masked API key"
    body = {
        "model": settings.get("model", "Qwen/Qwen3.5-4B"),
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}],
        "max_tokens": int(settings.get("max_tokens", 512)), "temperature": 0,
        "enable_thinking": bool(settings.get("enable_thinking", False)),
    }
    request = urllib.request.Request(
        settings.get("base_url", "https://pytrio.com/api/openai/v1").rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, method="POST",
    )
    started = time.monotonic()
    attempts = max(1, int(settings.get("retries", 2)))
    data = None
    last_error = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=float(settings.get("timeout", 90))) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            return None, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 == attempts:
                return None, last_error
    if data is None:
        return None, last_error or "no response"
    choices = data.get("choices") or []
    if not choices:
        return None, "no choices in response"
    parsed = _extract_json((choices[0].get("message") or {}).get("content") or "")
    if parsed is None:
        return None, "response content was not valid JSON"
    validated = _validate(parsed)
    if validated is None:
        return None, "recommended_action outside whitelist"
    validated.update(source="llm", model=body["model"], usage=data.get("usage") or {},
                     elapsed_seconds=round(time.monotonic() - started, 3))
    return validated, None
