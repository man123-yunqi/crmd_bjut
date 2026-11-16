"""Audit A pair-head with source-only folds and fixed validation perturbations.

Each cross-validation fold trains a fresh MLP on four source folds; neither the
MLP nor the pair head sees the held-out source fold. Public batch 2 is used
only for the separate perturbation evaluation, never for fitting.
"""

import argparse
import json
import os
from pathlib import Path

os.environ["BASELINE_CPU_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.pair_head import fit_pair_head


TASK = Path(__file__).resolve().parents[1]
PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def score(model, x, y):
    predicted = model.predict(x).argmax(axis=1)
    f1 = {}
    support = {}
    for label, name in enumerate(CLASSES):
        actual, chosen = y == label, predicted == label
        tp = int(np.sum(actual & chosen))
        count = int(np.sum(actual))
        support[name] = count
        denominator = count + int(np.sum(chosen))
        f1[name] = 2 * tp / denominator if denominator else 0.0
    return {"macro_f1": float(np.mean(list(f1.values()))),
            "acetaldehyde_f1": f1["Acetaldehyde"],
            "worst_class": min(f1, key=f1.get), "worst_class_f1": min(f1.values()),
            "accuracy": float(np.mean(predicted == y)), "class_f1": f1, "support": support}


def aggregate(rows):
    summary = {}
    for key in ("macro_f1", "acetaldehyde_f1", "worst_class_f1", "accuracy"):
        values = np.asarray([row[key] for row in rows])
        summary[key] = {"mean": float(values.mean()), "sample_variance": float(values.var(ddof=1)),
                        "minimum": float(values.min()), "maximum": float(values.max())}
    return summary


def folds(data, parent, count=5):
    rng = np.random.default_rng(42)
    membership = np.empty(len(data["y"]), dtype=np.int64)
    for label in range(len(CLASSES)):
        indices = np.flatnonzero(data["y"] == label)
        if len(indices) < count:
            raise ValueError(f"class {CLASSES[label]} has fewer than {count} source rows")
        membership[rng.permutation(indices)] = np.arange(len(indices)) % count
    records = []
    for fold in range(count):
        train, held = membership != fold, membership == fold
        model = Model("classification", data["paths"], CLASSES, data["x"][train], data["y"][train],
                      hidden=parent.meta["hidden"], seed=parent.meta["seed"],
                      learning_rate=parent.meta["learning_rate"], batch_size=parent.meta["batch_size"])
        model.fit(data["x"][train], data["y"][train], 20)
        before = score(model, data["x"][held], data["y"][held])
        model.meta["pair_head"] = fit_pair_head(data["x"][train], data["y"][train], CLASSES)
        model.validate()
        after = score(model, data["x"][held], data["y"][held])
        records.append({"fold": fold, "train_rows": int(train.sum()), "held_rows": int(held.sum()),
                        "before": before, "after": after})
    return {"method": "stratified 5-fold within source batch 1; fresh MLP per fold, 20 epochs",
            "folds": records, "before": aggregate([row["before"] for row in records]),
            "after": aggregate([row["after"] for row in records])}


def perturbations(model, validation):
    x, y = validation["x"], validation["y"]
    groups = [{"name": "clean", "scale": 0.0, "direction": "none", "repeats": [score(model, x, y)]}]
    for fraction in (0.01, 0.05):
        for direction, sign in (("plus", 1), ("minus", -1)):
            repeats = []
            for seed in (42, 43, 44):
                rng = np.random.default_rng(seed)
                changed = x * (1 + sign * rng.uniform(0, fraction, size=x.shape))
                repeats.append(score(model, changed, y))
            groups.append({"name": f"{direction}_{int(fraction * 100)}pct",
                           "scale": fraction, "direction": direction,
                           "seeds": [42, 43, 44], "repeats": repeats,
                           "summary": aggregate(repeats)})
    return {"definition": "independent per-feature multiplicative perturbation; public labels used only for scoring",
            "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=TASK / "runs/acetaldehyde-v3/official_pair_head/checkpoint.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = Model.load(PACK / "checkpoint.npz")
    candidate = Model.load(args.checkpoint)
    if candidate.meta.get("profile") != "A" or "pair_head" not in candidate.meta:
        raise ValueError("candidate must be an A checkpoint with pair head")
    train = read_dataset(PACK / "public/train.jsonl", "classification", CLASSES)
    validation = read_dataset(PACK / "public/validation.jsonl", "classification", CLASSES, train["paths"])
    report = {"format": "member2.a-pair-head-robustness.v1", "seed": 42,
              "cpu_threads": 1, "source_batch": 1, "public_validation_batch": 2,
              "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
              "checkpoint_sha256": checkpoint_digest(args.checkpoint),
              "source_cv": folds(train, parent),
              "public_validation": {"clean": score(candidate, validation["x"], validation["y"]),
                                    "perturbations": perturbations(candidate, validation)}}
    output = args.output.resolve()
    if output.exists():
        raise ValueError("output must not exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "source_cv": report["source_cv"]["after"],
                      "public_validation": report["public_validation"]["clean"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
