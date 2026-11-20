"""Compare the existing and weighted 5-epoch candidates on B's public pack."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.train import _rul_weights


def bearings(path):
    with path.open(encoding="utf-8") as stream:
        return np.array([json.loads(line)["meta"]["bearing"] for line in stream if line.strip()])


def diagnostics(predicted, expected, device_ids):
    error = predicted - expected
    squared = error ** 2
    total_squared = squared.sum()
    boundaries = np.quantile(expected, [1 / 3, 2 / 3])
    groups = np.searchsorted(boundaries, expected, side="left")

    def summarize(mask):
        return {
            "support": int(mask.sum()),
            "rmse": float(np.sqrt(squared[mask].mean())),
            "mae": float(np.abs(error[mask]).mean()),
            "mean_signed_error": float(error[mask].mean()),
            "overestimate_fraction": float((error[mask] > 0).mean()),
            "squared_error_fraction": float(squared[mask].sum() / total_squared) if total_squared else 0.0,
        }

    return {
        "overall": summarize(np.ones(len(expected), dtype=bool)),
        "evaluation_tertiles_minutes": boundaries.tolist(),
        "by_rul": {name: summarize(groups == index) for index, name in enumerate(("low", "mid", "high"))
                   if np.any(groups == index)},
        "by_bearing": {name: summarize(device_ids == name) for name in sorted(set(device_ids))},
    }


def compare(parent, train_x, train_y, validation_x, validation_y, validation_ids):
    measures = {"parent": diagnostics(parent.predict(validation_x), validation_y, validation_ids)}
    sample_weights, weighting = _rul_weights(train_y, (1, 1.5, 1))
    for name, weights in (("short_finetune", None), ("weighted_short_finetune", sample_weights)):
        model = Model.widen(parent, 96) if parent.meta["hidden"] < 96 else deepcopy(parent)
        model.set_target_transform("log1p", train_y)
        model.meta["learning_rate"] = 0.001
        model.fit(train_x, train_y, 5, weight_decay=0.001, sample_weights=weights)
        measures[name] = diagnostics(model.predict(validation_x), validation_y, validation_ids)
    return {"training_weights": weighting, **measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="official cpu-b-rul-20261110-v1 directory")
    args = parser.parse_args()
    train_path = args.pack / "public" / "train.jsonl"
    validation_path = args.pack / "public" / "validation.jsonl"
    train = read_dataset(train_path, "regression")
    validation = read_dataset(validation_path, "regression", expected_paths=train["paths"])
    device_ids, validation_ids = bearings(train_path), bearings(validation_path)
    distinct_ids = np.unique(device_ids)
    if len(distinct_ids) != 9 or len(train["paths"]) != 34 or set(device_ids) & set(validation_ids):
        parser.error("expected the B pack with nine train bearings, disjoint validation bearings and 34 features")

    # Hold out one bearing from each of the three operating conditions in every fold.
    # Each fold rebuilds its parent on the six retained bearings before the two continuations.
    folds = []
    for offset in range(3):
        held_ids = distinct_ids[offset::3]
        held = np.isin(device_ids, held_ids)
        x, y = train["x"][~held], train["y"][~held]
        fold_parent = Model("regression", train["paths"], [], x, y, hidden=24, seed=42,
                            learning_rate=0.003, batch_size=128)
        fold_parent.fit(x, y, 15)
        folds.append({"held_bearings": held_ids.tolist(),
                      **compare(fold_parent, x, y, train["x"][held], train["y"][held], device_ids[held])})
    checkpoint = args.pack / "checkpoint.npz"
    parent = Model.load(checkpoint)
    report = {
        "kind": "offline-public-b-comparison",
        "target_unit": "minutes",
        "parent_checkpoint_sha256": checkpoint_digest(checkpoint),
        "train_sha256": train["sha256"],
        "validation_sha256": validation["sha256"],
        "public_validation": compare(parent, train["x"], train["y"], validation["x"], validation["y"], validation_ids),
        "held_bearing_folds": folds,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
