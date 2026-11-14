"""Smoke-test task adapters against the official baseline checkpoint.

Usage:
    python scripts/check_adapter.py            # all tasks
    python scripts/check_adapter.py a-gas      # one task

Requires tasks/<task>/baselines to exist (run scripts/setup_member_task.sh first).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TASKS = {
    "a-gas": ("A", "cpu-a-guide-20261110-v1"),
    "b-bearing": ("B", "cpu-b-rul-20261110-v1"),
    "c-engine": ("C", "cpu-c-guide-20261110-v1"),
}


def load_adapter(name: str):
    path = ROOT / "tasks" / name / "adapter.py"
    if not (ROOT / "tasks" / name / "baselines").is_dir():
        raise SystemExit(f"{name}: tasks/{name}/baselines missing; run setup_member_task.sh first")
    spec = importlib.util.spec_from_file_location(f"adapter_{name.replace('-', '_')}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def first_inputs(validation: Path) -> dict:
    with validation.open("r", encoding="utf-8") as stream:
        row = json.loads(stream.readline())
    return row["inputs"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", nargs="?", choices=sorted(TASKS) + ["all"], default="all")
    args = parser.parse_args()
    names = list(TASKS) if args.task == "all" else [args.task]
    failed = False
    for name in names:
        _, package = TASKS[name]
        package_root = ROOT / "竞赛训练包" / package
        checkpoint = package_root / "checkpoint.npz"
        validation = package_root / "public" / "validation.jsonl"
        if not checkpoint.is_file() or not validation.is_file():
            print(f"{name}: package files missing under {package_root}")
            failed = True
            continue
        try:
            module = load_adapter(name)
            metrics = module.evaluate(str(checkpoint), str(validation))
            prediction = module.predict(str(checkpoint), first_inputs(validation))
            print(f"{name}: evaluate={json.dumps(metrics['metrics'], ensure_ascii=False)}")
            print(f"{name}: predict={json.dumps(prediction, ensure_ascii=False)[:160]}")
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: ERROR {type(exc).__name__}: {exc}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
