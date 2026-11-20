"""Frozen adapter interface for task A (gas classification).

The harness and the platform SDK only depend on the four functions below.
Implement or modify the internals freely, but keep the signatures and the
return shapes stable.

Prerequisite: copy the official code into this directory first:

    cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines
"""

from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK = "A"
PROFILE = "A"
KIND = "classification"
PRIMARY_METRIC = "macro_f1"

_HERE = Path(__file__).resolve().parent
_BASELINES = _HERE / "baselines"


def _require_baselines() -> None:
    if not (_BASELINES / "configs" / f"{PROFILE}.json").is_file():
        raise RuntimeError(
            "baselines/ not found. Copy the official package first: "
            "cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines"
        )
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    if "_gas_baselines" not in sys.modules:
        spec = importlib.util.spec_from_file_location("_gas_baselines", _BASELINES / "__init__.py",
                                                    submodule_search_locations=[str(_BASELINES)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["_gas_baselines"] = module
        spec.loader.exec_module(module)


def train(previous_checkpoint: str, train_batch: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Continue training from ``previous_checkpoint``.

    train_batch: {"train": path_to_jsonl, "validation": path_to_jsonl}
    config: {"output_dir", "epochs", "learning_rate", "stage_id"}
    returns: {"checkpoint": path, "output_dir": path}
    """
    _require_baselines()
    output = Path(config["output_dir"]).resolve()
    previous_checkpoint = str(Path(previous_checkpoint).resolve())
    if output.exists():
        raise FileExistsError(f"output_dir already exists: {output}")
    cmd = [
        sys.executable,
        "-m",
        "baselines.train",
        "--profile",
        PROFILE,
        "--train",
        str(Path(train_batch["train"]).resolve()),
        "--validation",
        str(Path(train_batch["validation"]).resolve()),
        "--output",
        str(output),
        "--resume",
        str(previous_checkpoint),
        "--epochs",
        str(int(config.get("epochs", 0 if config.get("head_only") else 3))),
        "--stage-id",
        str(config.get("stage_id", "adapter")),
    ]
    if config.get("learning_rate") is not None:
        cmd += ["--learning-rate", repr(float(config["learning_rate"]))]
    if config.get("batch_size") is not None:
        cmd += ["--batch-size", str(int(config["batch_size"]))]
    if config.get("sampling") is not None:
        cmd += ["--sampling", str(config["sampling"])]
    if config.get("input_noise") is not None:
        cmd += ["--input-noise", repr(float(config["input_noise"]))]
    if config.get("pair_head"):
        cmd += ["--pair-head"]
    if config.get("ethylene_head"):
        cmd += ["--ethylene-head"]
    if config.get("within_sensor_head"):
        cmd += ["--within-sensor-head"]
    if config.get("six_class_head"):
        cmd += ["--six-class-head"]
    if config.get("head_only"):
        cmd += ["--head-only"]
    if config.get("label_provenance"):
        cmd += ["--label-provenance", str(config["label_provenance"])]
    subprocess.run(cmd, cwd=_HERE, check=True)

    checkpoint = output / "checkpoint.npz"
    (output / "checkpoint.parent.json").write_text(
        json.dumps({"parent": str(previous_checkpoint)}), encoding="utf-8"
    )
    return {"checkpoint": str(checkpoint), "output_dir": str(output)}


def predict(checkpoint: str, inputs: dict[str, Any]) -> dict[str, Any]:
    """Return the platform prediction protocol.

    Classification: {"outputs": [{"label": str, "score": float}, ...]}
    """
    _require_baselines()
    from _gas_baselines.model import Model
    from _gas_baselines.predict import predict as baseline_predict

    return baseline_predict(Model.load(str(checkpoint)), inputs)


def evaluate(checkpoint: str, validation: str | Path) -> dict[str, Any]:
    """Return {"metrics": {"accuracy", "macro_f1"}, "rows": int}."""
    _require_baselines()
    from _gas_baselines.data import read_dataset
    from _gas_baselines.model import Model
    from _gas_baselines.train import metrics

    profile = json.loads((_BASELINES / "configs" / f"{PROFILE}.json").read_text(encoding="utf-8"))
    model = Model.load(str(checkpoint))
    data = read_dataset(str(validation), profile["task"], profile.get("classes") or [], model.meta["paths"])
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
