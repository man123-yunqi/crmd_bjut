"""Ping the PyTRiO endpoint through the harness LLM client.

Usage (inside WSL or Windows):
    python scripts/pytrio_ping.py [config.json]

Prints elapsed seconds, the diagnosis payload and any error.  Costs a few
hundred tokens at most (thinking is disabled by default).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import llm
from harness.config import load_config

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "configs/harness-a.example.json"


def main() -> int:
    config = load_config(CONFIG)
    config["llm"]["enabled"] = True
    evidence = {
        "task": "A",
        "primary_metric": "macro_f1",
        "direction": "higher",
        "reference_metrics": {"macro_f1": 0.714},
        "current_metrics": {"macro_f1": 0.62},
        "performance_worsening": 0.132,
        "drift": {"drifted": True, "max_psi": 0.31, "max_ks": 0.22},
        "has_previous_checkpoint": True,
    }
    started = time.monotonic()
    diagnosis, error = llm.call(config, evidence)
    elapsed = time.monotonic() - started
    print(f"elapsed: {elapsed:.2f}s")
    print(f"error:   {error}")
    print(json.dumps(diagnosis, ensure_ascii=False, indent=2) if diagnosis else "no diagnosis")
    return 0 if diagnosis else 1


if __name__ == "__main__":
    raise SystemExit(main())
