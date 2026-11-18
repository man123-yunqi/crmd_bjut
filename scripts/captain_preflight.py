#!/usr/bin/env python3
"""队长离线验收：不联网、不读取凭据、不构建镜像、不访问赛事平台。

先运行项目与官方 SDK 离线回归、三任务 adapter 检查；全部通过后才运行
A/B/C 完整公开投影各两轮的真实训练和逐行预测（模型回复为本地替身）。
报告仅证明本地工程链路；不自动接受候选、发布源码或替换交付模型。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def source_snapshot():
    """记录关键源码摘要，识别测试过程中队员同时改代码的情况。"""
    paths = []
    for name in ("harness", "tasks", "tests", "scripts", "configs"):
        for p in (ROOT / name).rglob("*"):
            if p.is_file() and p.suffix in {".py", ".json", ".sh"}:
                rel = p.relative_to(ROOT)
                if not any(part in {"runs", "analysis", "__pycache__"} for part in rel.parts):
                    paths.append(p)
    paths.append(ROOT / "contest_submission.py")
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths)) if p.is_file()}


def run_step(name, argv, output, env, timeout):
    started = time.monotonic()
    with (output / f"{name}.log").open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(argv, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=timeout, check=False)
            code = result.returncode
            status = "passed" if code == 0 else "failed"
        except subprocess.TimeoutExpired:
            code, status = None, "timeout"
        except OSError as exc:
            log.write(f"{type(exc).__name__}: {exc}\n")
            code, status = None, "error"
    item = {"name": name, "argv": argv, "status": status, "returncode": code,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "log": f"{name}.log"}
    print(json.dumps(item, ensure_ascii=False), flush=True)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="全新输出目录，不覆盖旧证据")
    parser.add_argument("--full-data", action="store_true", help="回归通过后跑三任务完整公开投影各两轮")
    args = parser.parse_args()
    base = ROOT / ".tmp-tests"
    base.mkdir(exist_ok=True)
    if args.output is None:
        output = Path(tempfile.mkdtemp(prefix="captain-preflight-", dir=base))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    runtime = output / "runtime"
    for part in ("home", "tmp", "cache", "config"):
        (runtime / part).mkdir(parents=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PYTRIO_", "SWANLAB_", "CONTEST_", "SDK_TEST_"))}
    env.update(HOME=str(runtime / "home"), TMPDIR=str(runtime / "tmp"),
               TMP=str(runtime / "tmp"), TEMP=str(runtime / "tmp"),
               XDG_CACHE_HOME=str(runtime / "cache"), XDG_CONFIG_HOME=str(runtime / "config"),
               PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    initial = source_snapshot()
    (output / "source-before.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
    python = sys.executable
    commands = [
        ("project-unittest", [python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"], 600),
        ("official-sdk-offline", [python, "-B", "scripts/test_sdk_offline.py"], 180),
    ]
    for task in ("a-gas", "b-bearing", "c-engine"):
        commands.append((f"adapter-{task}", [python, "-B", "scripts/check_adapter.py", task], 180))
    steps = [run_step(name, argv, output, env, limit) for name, argv, limit in commands]
    prerequisite_ok = all(x["status"] == "passed" for x in steps)
    if args.full_data and prerequisite_ok:
        for task in "ABC":
            steps.append(run_step(f"sdk-full-{task}", [python, "-B", "scripts/sdk_smoke.py",
                "--task", task, "--rounds", "2", "--full-data", "--output", str(output / task)],
                output, env, 900))
    final = source_snapshot()
    changed = sorted(k for k in initial.keys() | final.keys() if initial.get(k) != final.get(k))
    passed = all(x["status"] == "passed" for x in steps) and not changed
    report = {"kind": "captain-local-offline-preflight-not-platform-score",
              "created_at": datetime.now(timezone.utc).isoformat(),
              "status": "passed" if passed else "failed",
              "real_model_calls": 0, "swanlab_uploads": 0, "platform_runs": 0,
              "container_test": False, "cpu_threads": 1,
              "full_data_requested": args.full_data,
              "full_data_executed": args.full_data and prerequisite_ok,
              "changed_sources_during_run": changed, "steps": steps}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(output / "report.json")}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
