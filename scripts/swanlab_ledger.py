#!/usr/bin/env python3
"""Build a team experiment ledger from SwanLab.

Requires `swanlab login` in the same shell. Read-only: it lists runs, it does
not modify anything in SwanLab.

Usage:
    python scripts/swanlab_ledger.py
    python scripts/swanlab_ledger.py --out docs/swanlab-ledger.md
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"A", "B", "C"}
STAGES = {"p00", "p10", "p20", "p30", "p40", "p50"}


def _value(config: dict, key: str) -> str:
    item = config.get(key)
    if isinstance(item, dict):
        return str(item.get("value", ""))
    return str(item or "")


def _labels(run: dict) -> list[str]:
    return [item.get("name", "") for item in run.get("labels") or [] if isinstance(item, dict)]


def _task(run: dict) -> str:
    for label in _labels(run):
        if label in TASKS:
            return label
    config = (run.get("profile") or {}).get("config") or {}
    model_name = _value(config, "model_name")
    return model_name.rsplit("-", 1)[-1] if model_name else ""


def _stage(run: dict) -> str:
    for label in _labels(run):
        if label in STAGES:
            return label
    return _value((run.get("profile") or {}).get("config") or {}, "stage")


def fetch(workspace: str, project: str) -> dict:
    swanlab = shutil.which("swanlab")
    if not swanlab:
        raise SystemExit("swanlab CLI not found; activate ~/.venvs/aiplus first")
    with tempfile.TemporaryDirectory(prefix="swanlab-ledger-") as directory:
        target = Path(directory) / "runs.json"
        proc = subprocess.run(
            [swanlab, "api", "run", "list", f"{workspace}/{project}", "--all", "--save", str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not target.is_file():
            raise SystemExit(
                "failed to list runs; are you logged in? "
                f"{proc.stderr.strip()[-400:]}"
            )
        return json.loads(target.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", default="crmd_bjut")
    parser.add_argument("--project", default="industrial-self-evolution")
    parser.add_argument("--out", default="docs/swanlab-ledger.md")
    args = parser.parse_args()

    payload = fetch(args.workspace, args.project)
    runs = (payload.get("data") or {}).get("list") or []
    runs.sort(key=lambda run: run.get("created_at_ts") or 0)

    lines = [
        "# SwanLab 实验台账",
        "",
        f"项目：`{args.workspace}/{args.project}`　生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "| 日期 | 成员 | 任务 | 阶段 | 实验名 | 假设 | 状态 | 链接 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in runs:
        config = (run.get("profile") or {}).get("config") or {}
        date = str(run.get("created_at", ""))[:10]
        member = (run.get("user") or {}).get("username", "")
        hypothesis = _value(config, "hypothesis").replace("|", "/")
        name = run.get("name", "").replace("|", "/")
        url = run.get("url", "")
        lines.append(
            f"| {date} | {member} | {_task(run)} | {_stage(run)} | {name} | "
            f"{hypothesis} | {run.get('state', '')} | {url} |"
        )
    if not runs:
        lines.append("| - | - | - | - | 暂无记录 | - | - | - |")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    by_member: dict[str, int] = {}
    for run in runs:
        member = (run.get("user") or {}).get("username", "unknown")
        by_member[member] = by_member.get(member, 0) + 1
    print(f"runs: {len(runs)}")
    for member, count in sorted(by_member.items()):
        print(f"  {member}: {count}")
    print(f"written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
