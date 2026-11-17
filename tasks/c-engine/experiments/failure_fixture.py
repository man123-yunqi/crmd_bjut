"""Interrupted-training fixture for task C (issue #3, item 3).

A round that runs out of budget is killed mid-training.  The contract that the
member side can guarantee, and that the captain can rely on when wiring the SDK,
is checked here in a fresh output directory:

1. the killed subprocess exits non-zero;
2. it leaves no ``checkpoint.npz`` behind, so a half-written candidate can
   never be picked up as a success;
3. the designated parent checkpoint is byte-identical before and after
   (SHA-256), i.e. a failed round does not modify the parent;
4. ``Model.load`` on the incomplete directory raises instead of returning a
   model, so the prediction side cannot read a partial candidate.

Run from the repository root:

    python3 tasks/c-engine/experiments/failure_fixture.py

Prints a JSON report and exits non-zero when any invariant fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CTASKS = HERE.parent
BASELINES = CTASKS / "baselines"
sys.path.insert(0, str(BASELINES))


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a file."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--package", default=str(REPO / "竞赛训练包" / "cpu-c-guide-20261110-v1"))
    parser.add_argument("--out", default=str(HERE.parent / "analysis" / "failure-fixture"))
    parser.add_argument("--delay", type=float, default=2.0, help="seconds to run before SIGKILL")
    args = parser.parse_args()

    package = Path(args.package)
    checkpoint = package / "checkpoint.npz"
    train = package / "public" / "train.jsonl"
    validation = package / "public" / "validation.jsonl"
    for required in (checkpoint, train, validation):
        if not required.is_file():
            raise FileNotFoundError(f"missing input: {required}")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    parent_before = sha256_file(checkpoint)

    command = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        "C",
        "--train",
        str(train),
        "--validation",
        str(validation),
        "--from-baseline",
        str(checkpoint),
        "--epochs",
        "50",
        "--learning-rate",
        "0.001",
        "--output",
        str(out),
    ]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=str(CTASKS),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    time.sleep(args.delay)
    killed = process.poll() is None
    if killed:
        os.killpg(process.pid, signal.SIGKILL)
    try:
        stderr = process.communicate(timeout=30)[1] or ""
    except subprocess.TimeoutExpired:
        process.kill()
        stderr = process.communicate()[1] or ""
    elapsed = time.monotonic() - started

    parent_after = sha256_file(checkpoint)
    artifacts = sorted(str(path.relative_to(out)) for path in out.rglob("*")) if out.exists() else []
    checkpoint_written = (out / "checkpoint.npz").is_file()

    load_refused = False
    load_error = ""
    try:
        from model import Model  # noqa: PLC0415  (import after sys.path setup)

        Model.load(out / "checkpoint.npz")
    except Exception as exc:  # noqa: BLE001 - we only record the refusal
        load_refused = True
        load_error = f"{type(exc).__name__}: {exc}"

    report = {
        "killed_while_running": bool(killed),
        "returncode": process.returncode,
        "elapsed_seconds": round(elapsed, 3),
        "artifacts": artifacts,
        "checkpoint_written": bool(checkpoint_written),
        "parent_sha256_before": parent_before,
        "parent_sha256_after": parent_after,
        "parent_unchanged": bool(parent_before == parent_after),
        "incomplete_load_refused": bool(load_refused),
        "incomplete_load_error": load_error,
        "stderr_tail": "\n".join(line for line in stderr.strip().splitlines()[-3:]),
    }
    # Explicit invariants; keep them readable instead of one clever expression.
    invariants = {
        "killed_while_running": report["killed_while_running"],
        "nonzero_exit": report["returncode"] not in (0, None),
        "no_checkpoint_written": not report["checkpoint_written"],
        "parent_unchanged": report["parent_unchanged"],
        "incomplete_load_refused": report["incomplete_load_refused"],
    }
    report["invariants"] = invariants
    report["ok"] = all(invariants.values())

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
