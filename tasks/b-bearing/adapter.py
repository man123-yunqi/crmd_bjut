"""Frozen adapter interface for task B (bearing RUL regression).

Prerequisite: copy the official code into this directory first:

    cp -r 竞赛训练包/cpu-b-rul-20261110-v1/baselines tasks/b-bearing/baselines

B also requires a label provenance file; pass it in config["label_provenance"].
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK = "B"
PROFILE = "B"
KIND = "regression"
PRIMARY_METRIC = "rmse"

_HERE = Path(__file__).resolve().parent
_BASELINES = _HERE / "baselines"


def _require_baselines() -> None:
    if not (_BASELINES / "configs" / f"{PROFILE}.json").is_file():
        raise RuntimeError(
            "baselines/ not found. Copy the official package first: "
            "cp -r 竞赛训练包/cpu-b-rul-20261110-v1/baselines tasks/b-bearing/baselines"
        )
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))


def train(previous_checkpoint: str, train_batch: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Continue training from ``previous_checkpoint``.

    train_batch: {"train": path_to_jsonl, "validation": path_to_jsonl}
    config: {"output_dir", "epochs", "learning_rate", "stage_id", "label_provenance",
             "hidden", "log1p", "asym", "weight_decay", "rul_bucket_weights"}
    returns: {"checkpoint": path, "output_dir": path}
    """
    _require_baselines()
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"output_dir already exists: {output}")
    cmd = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        PROFILE,
        "--train",
        str(train_batch["train"]),
        "--validation",
        str(train_batch["validation"]),
        "--output",
        str(output),
        "--resume",
        str(previous_checkpoint),
        "--epochs",
        str(int(config.get("epochs", 3))),
        "--stage-id",
        str(config.get("stage_id", "adapter")),
    ]
    if config.get("learning_rate") is not None:
        cmd += ["--learning-rate", repr(float(config["learning_rate"]))]
    if config.get("label_provenance"):
        cmd += ["--label-provenance", str(config["label_provenance"])]
    if config.get("hidden") is not None:
        cmd += ["--hidden", str(int(config["hidden"]))]
    if config.get("log1p"):
        cmd += ["--log1p"]
    if config.get("asym") is not None:
        cmd += ["--asym", repr(float(config["asym"]))]
    if config.get("weight_decay") is not None:
        cmd += ["--weight-decay", repr(float(config["weight_decay"]))]
    if config.get("rul_bucket_weights") is not None:
        cmd += ["--rul-bucket-weights", *(repr(float(value)) for value in config["rul_bucket_weights"])]
    subprocess.run(cmd, cwd=_HERE, check=True)

    checkpoint = output / "checkpoint.npz"
    (output / "checkpoint.parent.json").write_text(
        json.dumps({"parent": str(previous_checkpoint)}), encoding="utf-8"
    )
    return {"checkpoint": str(checkpoint), "output_dir": str(output)}


def predict(checkpoint: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Return {"outputs": {"value": float}} (nonnegative minutes)."""
    _require_baselines()
    from baselines.model import Model
    from baselines.predict import predict as baseline_predict

    return baseline_predict(Model.load(str(checkpoint)), inputs)


def evaluate(checkpoint: str, validation: str | Path) -> dict[str, Any]:
    """Return {"metrics": {"mae", "rmse"}, "rows": int}."""
    _require_baselines()
    from baselines.data import read_dataset
    from baselines.model import Model
    from baselines.train import metrics

    profile = json.loads((_BASELINES / "configs" / f"{PROFILE}.json").read_text(encoding="utf-8"))
    data = read_dataset(str(validation), profile["task"], profile.get("classes") or [])
    model = Model.load(str(checkpoint))
    return {"metrics": metrics(model, data), "rows": len(data["ids"])}


def rollback(active_checkpoint: str) -> str | None:
    """Return the parent checkpoint recorded by train(), or None."""
    pointer = Path(active_checkpoint).parent / "checkpoint.parent.json"
    if not pointer.is_file():
        return None
    parent = json.loads(pointer.read_text(encoding="utf-8")).get("parent")
    if not parent:
        return None
    return parent if Path(parent).exists() else None
