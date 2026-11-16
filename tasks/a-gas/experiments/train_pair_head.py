"""Fit an A-only source-domain pair correction onto a continued checkpoint.

Only public/train.jsonl is used to fit the correction. The validation batch is
read after the checkpoint is saved and is used solely for a reported score.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["BASELINE_CPU_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.pair_head import fit_pair_head, pair_score
from experiments.run_experiments import details


def source_cross_validation(data, classes, regularization):
    pair = np.isin(data["y"], [classes.index("Ethanol"), classes.index("Acetaldehyde")])
    x, y = data["x"][pair], data["y"][pair]
    right = classes.index("Acetaldehyde")
    folds = np.empty(len(y), dtype=int)
    rng = np.random.default_rng(42)
    for label in (classes.index("Ethanol"), right):
        indices = np.flatnonzero(y == label)
        folds[rng.permutation(indices)] = np.arange(len(indices)) % 5
    predicted = np.zeros(len(y), dtype=bool)
    for fold in range(5):
        source, held = folds != fold, folds == fold
        head = fit_pair_head(x[source], y[source], classes, regularization)
        predicted[held] = pair_score(head, x[held]) > 0
    expected = y == right
    tp = int(np.sum(expected & predicted))
    fp = int(np.sum(~expected & predicted))
    fn = int(np.sum(expected & ~predicted))
    return {"folds": 5, "seed": 42, "tp": tp, "fp": fp, "fn": fn,
            "acetaldehyde_f1": 2 * tp / (2 * tp + fp + fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=TASK / "runs/acetaldehyde-v2/noise06/checkpoint.npz")
    parser.add_argument("--package", type=Path, default=TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regularization", type=float, default=1.0)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or out.is_symlink():
        raise ValueError("output must be a new directory")
    pack, parent = args.package.resolve(), args.parent.resolve()
    model = Model.load(parent)
    if model.meta.get("profile") != "A" or "pair_head" in model.meta:
        raise ValueError("parent must be an uncalibrated A checkpoint")
    train_path = pack / "public/train.jsonl"
    train = read_dataset(train_path, "classification", model.meta["classes"], model.meta["paths"])
    cv = source_cross_validation(train, model.meta["classes"], args.regularization)
    head = fit_pair_head(train["x"], train["y"], model.meta["classes"], args.regularization)
    model.meta["pair_head"] = head
    model.validate()
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "checkpoint.npz"
    model.save(checkpoint)
    (out / "checkpoint.parent.json").write_text(json.dumps({"parent": str(parent)}) + "\n", encoding="utf-8")

    # Scoring is deliberately after fitting and saving; no target information
    # can enter the pair-head coefficients.
    validation_path = pack / "public/validation.jsonl"
    validation = read_dataset(validation_path, "classification", model.meta["classes"], model.meta["paths"])
    previous = Model.load(parent)
    report = {
        "stage": "p30_pair_head", "parent_checkpoint_sha256": checkpoint_digest(parent),
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "train_sha256": "sha256:" + hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "validation_sha256": "sha256:" + hashlib.sha256(validation_path.read_bytes()).hexdigest(),
        "source_cross_validation": cv,
        "head": {"transform": "signed_log_then_per_sample_feature_type_relative_amplitude",
                 "regularization": head["regularization"], "source_rows": head["source_rows"],
                 "source_counts": head["source_counts"], "coefficients": len(head["coefficients"])},
        "before": details(previous, validation), "after": details(model, validation),
    }
    (out / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
