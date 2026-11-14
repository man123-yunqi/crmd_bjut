"""Compare latency and token usage of the two allowed PyTRiO models."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.config import load_config
from harness.llm import SYSTEM_PROMPT

config = load_config("configs/harness-a.example.json")
config["llm"]["enabled"] = True
base_url = config["llm"]["base_url"].rstrip("/")
api_key = os.environ[config["llm"]["api_key_env"]]

record = json.loads(Path("workdir/a/decisions.jsonl").read_text(encoding="utf-8").splitlines()[-1])
drift = record["drift"]
evidence = {
    "task": record["task"],
    "primary_metric": "macro_f1",
    "direction": "higher",
    "reference_metrics": record["reference_metrics"],
    "current_metrics": record["before"]["metrics"],
    "performance_worsening": 0.0,
    "drift": {
        "drifted": drift.get("drifted"),
        "max_psi": drift.get("max_psi"),
        "max_ks": drift.get("max_ks"),
        "flagged_features": drift.get("flagged_features"),
        "top_features": [row["name"] for row in drift.get("top_features", [])[:3]],
    },
    "has_previous_checkpoint": True,
}

for model in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B"):
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
            ],
            "max_tokens": 256,
            "temperature": 0,
            "enable_thinking": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read().decode("utf-8"))
        elapsed = time.monotonic() - started
        usage = data.get("usage", {})
        message = data["choices"][0]["message"]
        print(
            f"{model}: {elapsed:.2f}s tokens={usage.get('total_tokens')} "
            f"reasoning={usage.get('completion_tokens_details', {}).get('reasoning_tokens')}"
        )
        print("  content:", (message.get("content") or "")[:200])
    except Exception as exc:  # noqa: BLE001
        print(f"{model}: ERROR {type(exc).__name__}: {exc} after {time.monotonic() - started:.2f}s")
