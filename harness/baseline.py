"""Subprocess bridge to the official CPU baseline package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORKER = Path(__file__).resolve().with_name("_worker.py")


class BaselineError(RuntimeError):
    pass


def _env(package_root: str) -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = package_root + (os.pathsep + existing if existing else "")
    env.setdefault("BASELINE_CPU_THREADS", "4")
    return env


def _run(cmd: list[str], package_root: str, timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            cwd=package_root,
            env=_env(package_root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BaselineError(f"command timed out after {timeout}s: {' '.join(cmd)}") from exc


def _parse_json_stdout(stdout: str) -> dict[str, Any]:
    for line in reversed([line.strip() for line in stdout.splitlines() if line.strip()]):
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    raise BaselineError(f"no JSON object on stdout; first 400 chars: {stdout[:400]!r}")


def _timeout(config: dict[str, Any], requested: float) -> float:
    """SDK 模式下所有子进程共享本轮剩余时间，给状态保存和协议收尾留余量。"""
    deadline = config.get("_deadline_monotonic")
    if deadline is not None:
        remaining = float(deadline) - time.monotonic()
        if remaining <= 0:
            raise BaselineError("本轮本地计算预算已用尽")
        return min(requested, remaining)
    return requested


def evaluate(config: dict[str, Any], checkpoint: str, validation: str) -> dict[str, Any]:
    timeout = _timeout(config, float(config["gates"].get("max_train_seconds", 900)) * 2)
    cmd = [
        config["python"],
        str(WORKER),
        "evaluate",
        config["profile"],
        str(checkpoint),
        str(validation),
    ]
    proc = _run(cmd, config["package_root"], timeout)
    if proc.returncode != 0:
        raise BaselineError(
            f"evaluate failed (exit {proc.returncode}): {proc.stderr.strip()[-800:]}"
        )
    result = _parse_json_stdout(proc.stdout)
    result["checkpoint"] = str(checkpoint)
    return result


def train(
    config: dict[str, Any],
    train_path: str,
    validation_path: str,
    from_checkpoint: str,
    output_dir: str,
    epochs: int,
    learning_rate: float | None,
    stage_id: str,
    batch_size: int | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists():
        raise BaselineError(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        config["python"],
        "-m",
        "baselines.train",
        "--profile",
        config["profile"],
        "--train",
        str(train_path),
        "--validation",
        str(validation_path),
        "--output",
        str(output),
        "--resume",
        str(from_checkpoint),
        "--epochs",
        str(int(epochs)),
        "--stage-id",
        stage_id,
    ]
    if learning_rate is not None:
        cmd += ["--learning-rate", repr(float(learning_rate))]
    if batch_size is not None:
        cmd += ["--batch-size", str(int(batch_size))]
    provenance = config.get("label_provenance")
    if provenance:
        cmd += ["--label-provenance", str(provenance)]
    extra = config.get("extra_train_args") or []
    cmd += [str(item) for item in extra]

    timeout = _timeout(config, float(config["gates"].get("max_train_seconds", 900)) * 4)
    proc = _run(cmd, config["package_root"], timeout)
    if proc.returncode != 0:
        raise BaselineError(
            f"train failed (exit {proc.returncode}): {proc.stderr.strip()[-1200:]}"
        )
    report = _parse_json_stdout(proc.stdout)
    report["output_dir"] = str(output)
    report["checkpoint"] = str(output / "checkpoint.npz")
    return report


def predict(config: dict[str, Any], checkpoint: str, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the official JSONL prediction adapter, one request per line."""
    payload = "\n".join(json.dumps({"inputs": item["inputs"]}, ensure_ascii=False) for item in requests)
    cmd = [config["python"], "-m", "baselines.predict", "--checkpoint", str(checkpoint)]
    timeout = float(config["gates"].get("max_train_seconds", 900))
    try:
        proc = subprocess.run(
            cmd,
            cwd=config["package_root"],
            env=_env(config["package_root"]),
            input=payload + ("\n" if payload else ""),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BaselineError("predict timed out") from exc
    if proc.returncode != 0:
        raise BaselineError(f"predict failed: {proc.stderr.strip()[-800:]}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
