"""Frozen adapter interface for task C (engine RUL regression).

Prerequisite: copy the official code into this directory first:

    cp -r 竞赛训练包/cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines

The harness only ever calls the four functions below. Each one validates its
inputs first and raises a specific exception (``FileNotFoundError``,
``ValueError``, ``RuntimeError``) instead of failing inside a subprocess, so a
failed round is diagnosable from ``decisions.jsonl`` alone. Training is a thin
subprocess wrapper around ``baselines.train``; the official checkpoint format,
optimizer state and CLI flags stay untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK = "C"
PROFILE = "C"
KIND = "regression"
PRIMARY_METRIC = "rmse"

_HERE = Path(__file__).resolve().parent
_BASELINES = _HERE / "baselines"
_CONFIG = _BASELINES / "configs" / f"{PROFILE}.json"
_ENTRY_POINTS = ("train.py", "predict.py", "model.py", "data.py", "configs")


def _require_baselines() -> None:
    """Fail early when the official package has not been copied into place."""
    missing = [name for name in _ENTRY_POINTS if not (_BASELINES / name).exists()]
    if missing:
        raise RuntimeError(
            "baselines/ is incomplete (missing: " + ", ".join(missing) + "). Copy the official "
            "package first: cp -r 竞赛训练包/cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines"
        )
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))


def _existing_file(value: Any, what: str) -> Path:
    path = Path(str(value))
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write ``payload`` so readers never observe a half-written file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def train(previous_checkpoint: str, train_batch: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Continue training from ``previous_checkpoint``.

    train_batch: {"train": path_to_jsonl, "validation": path_to_jsonl}
    config: {"output_dir", "epochs", "learning_rate", "stage_id", "label_provenance"}
    returns: {"checkpoint": path, "output_dir": path}
    """
    _require_baselines()
    previous = _existing_file(previous_checkpoint, "previous checkpoint")
    train_path = _existing_file(train_batch.get("train"), "train batch")
    validation_path = _existing_file(train_batch.get("validation"), "validation batch")
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"output_dir already exists: {output}")

    epochs = config.get("epochs", 3)
    if type(epochs) is not int or not 1 <= epochs <= 10000:
        raise ValueError("epochs must be an integer between 1 and 10000")
    cmd = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        PROFILE,
        "--train",
        str(train_path),
        "--validation",
        str(validation_path),
        "--output",
        str(output),
        "--resume",
        str(previous),
        "--epochs",
        str(epochs),
        "--stage-id",
        str(config.get("stage_id", "adapter")),
    ]
    if config.get("learning_rate") is not None:
        learning_rate = float(config["learning_rate"])
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        cmd += ["--learning-rate", repr(learning_rate)]
    if config.get("label_provenance"):
        cmd += ["--label-provenance", str(config["label_provenance"])]
    completed = subprocess.run(cmd, cwd=_HERE, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"baseline training failed (exit code {completed.returncode}); see stderr above")

    checkpoint = output / "checkpoint.npz"
    if not checkpoint.is_file():
        raise RuntimeError(f"training finished but produced no checkpoint: {checkpoint}")
    _write_json_atomic(output / "checkpoint.parent.json", {"parent": str(previous)})
    return {"checkpoint": str(checkpoint), "output_dir": str(output)}


def predict(checkpoint: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Return {"outputs": {"value": float}} (nonnegative cycles)."""
    _require_baselines()
    from baselines.model import Model
    from baselines.predict import predict as baseline_predict

    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("inputs must be a nonempty mapping")
    return baseline_predict(Model.load(str(_existing_file(checkpoint, "checkpoint"))), inputs)


def evaluate(checkpoint: str, validation: str | Path) -> dict[str, Any]:
    """Return {"metrics": {"mae", "rmse"}, "rows": int}."""
    _require_baselines()
    from baselines.data import read_dataset
    from baselines.model import Model
    from baselines.train import metrics

    validation_path = _existing_file(validation, "validation split")
    profile = json.loads(_CONFIG.read_text(encoding="utf-8"))
    data = read_dataset(str(validation_path), profile["task"], profile.get("classes") or [])
    model = Model.load(str(_existing_file(checkpoint, "checkpoint")))
    return {"metrics": metrics(model, data), "rows": len(data["ids"])}


def rollback(active_checkpoint: str) -> str | None:
    """Return the parent checkpoint recorded by train(), or None."""
    pointer = Path(active_checkpoint).parent / "checkpoint.parent.json"
    if not pointer.is_file():
        return None
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid checkpoint.parent.json: {pointer}: {error}") from error
    parent = payload.get("parent") if isinstance(payload, dict) else None
    if not parent:
        return None
    parent_path = Path(str(parent))
    return str(parent_path) if parent_path.is_file() else None
