"""Evaluate a checkpoint with the official baseline package.

Run with cwd set to the baseline package root:
    python harness/_worker.py evaluate <profile> <checkpoint> <validation.jsonl>

Prints a single JSON object with metrics and per-group metrics.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model  # noqa: E402
from baselines.train import metrics  # noqa: E402


def _classification_groups(model: Model, data: dict) -> dict[str, dict]:
    predicted = model.predict(data["x"]).argmax(axis=1)
    expected = data["y"].astype(int)
    groups: dict[str, dict] = {}
    for index, name in enumerate(model.meta["classes"]):
        mask = expected == index
        support = int(mask.sum())
        if support == 0:
            continue
        true_positive = int(np.sum((predicted == index) & mask))
        denominator = int(np.sum(predicted == index)) + support
        f1 = 2.0 * true_positive / denominator if denominator else 0.0
        recall = true_positive / support
        groups[f"class:{name}"] = {
            "support": support,
            "macro_f1": float(f1),
            "recall": float(recall),
            "confusion": {
                label: int(np.sum(mask & (predicted == column)))
                for column, label in enumerate(model.meta["classes"])
            },
        }
    return groups


def _regression_errors(error: np.ndarray) -> dict:
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_signed_error": float(np.mean(error)),
        "overestimate_fraction": float(np.mean(error > 0)),
    }


def _regression_groups(expected: np.ndarray, error: np.ndarray) -> dict[str, dict]:
    q1, q2 = np.quantile(expected, [1 / 3, 2 / 3])
    buckets = {
        "target:low": expected <= q1,
        "target:mid": (expected > q1) & (expected <= q2),
        "target:high": expected > q2,
    }
    groups: dict[str, dict] = {}
    for name, mask in buckets.items():
        if not np.any(mask):
            continue
        groups[name] = {
            "support": int(mask.sum()),
            **_regression_errors(error[mask]),
        }
    return groups


def main() -> int:
    if len(sys.argv) != 5 or sys.argv[1] != "evaluate":
        print("usage: _worker.py evaluate <profile> <checkpoint> <validation.jsonl>", file=sys.stderr)
        return 2
    profile, checkpoint, validation = sys.argv[2:5]
    config_path = os.path.join("baselines", "configs", f"{profile}.json")
    if not os.path.isfile(config_path):
        config_path = os.path.join("configs", f"{profile}.json")
    config = json.load(open(config_path, encoding="utf-8"))
    task = config["task"]
    classes = config.get("classes") or []
    data = read_dataset(validation, task, classes)
    model = Model.load(checkpoint)
    result = {"rows": int(len(data["ids"]))}
    if task == "classification":
        result.update(metrics=metrics(model, data), groups=_classification_groups(model, data))
    else:
        expected = data["y"].astype(float)
        error = model.predict(data["x"]) - expected
        positive_error = np.maximum(error, 0)
        result.update(
            target_unit=config.get("target_unit", {"B": "minutes", "C": "cycles"}.get(profile)),
            groups=_regression_groups(expected, error),
            metrics={**_regression_errors(error),
                     "positive_error_p99": float(np.quantile(positive_error, 0.99)),
                     "max_overestimate": float(positive_error.max())},
        )
        if profile == "C":
            penalties = np.expm1(-error[error < 0] / 13).sum() + np.expm1(error[error >= 0] / 10).sum()
            result["metrics"]["nasa_score"] = float(penalties)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
