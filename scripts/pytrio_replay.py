"""Replay the last decision's LLM evidence with verbose timing.

Usage:
    python scripts/pytrio_replay.py workdir/a/decisions.jsonl
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import llm
from harness.config import load_config

decision_path = Path(sys.argv[1] if len(sys.argv) > 1 else "workdir/a/decisions.jsonl")
record = json.loads(decision_path.read_text(encoding="utf-8").splitlines()[-1])

config = load_config("configs/harness-a.example.json")
config["llm"]["enabled"] = True
config["llm"]["timeout"] = 300
config["llm"]["retries"] = 1

drift = record["drift"]
evidence = {
    "task": record["task"],
    "primary_metric": config["gates"]["metric"],
    "direction": config["gates"].get("direction", "higher"),
    "reference_metrics": record["reference_metrics"],
    "current_metrics": record["before"]["metrics"],
    "performance_worsening": round(record["performance_worsening"], 6),
    "drift": {
        "drifted": drift.get("drifted"),
        "max_psi": drift.get("max_psi"),
        "max_ks": drift.get("max_ks"),
        "flagged_features": drift.get("flagged_features"),
        "schema_changed": drift.get("schema_changed"),
        "label_shift": drift.get("label_shift"),
        "target_shift": drift.get("target_shift"),
        "top_features": [
            {"name": row["name"], "psi": row["psi"], "ks": row["ks"]}
            for row in drift.get("top_features", [])[:3]
        ],
    },
    "has_previous_checkpoint": bool(record.get("active_before")),
}
body = json.dumps(evidence, ensure_ascii=False)
print("evidence bytes:", len(body.encode("utf-8")))
print("evidence:", body[:600])

started = time.monotonic()
result, error = llm.call(config, evidence)
print(f"elapsed: {time.monotonic() - started:.2f}s")
print("error:", error)
print(json.dumps(result, ensure_ascii=False, indent=2) if result else "no result")
