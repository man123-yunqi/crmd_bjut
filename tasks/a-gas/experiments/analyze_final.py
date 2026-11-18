"""Compare saved A checkpoints on the same authorized public validation JSONL."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest


def evaluate(model, data):
    labels = model.meta["classes"]
    scores = model.predict(data["x"])
    if not np.all(np.isfinite(scores)) or not np.allclose(scores.sum(axis=1), 1):
        raise ValueError("invalid probabilities")
    if np.any(np.sum(scores == scores.max(axis=1, keepdims=True), axis=1) != 1):
        raise ValueError("prediction has a tied highest score")
    predicted, truth = scores.argmax(axis=1), data["y"]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    rows = []
    for i, name in enumerate(labels):
        tp, support, predicted_count = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (support + predicted_count) if support + predicted_count else 0.0
        rows.append({"class": name, "support": support, "precision": precision,
                     "recall": recall, "f1": f1, "false_positive": predicted_count - tp})
    e, h = (labels.index(name) for name in ("Ethanol", "Ethylene"))
    return {"macro_f1": float(np.mean([row["f1"] for row in rows])),
            "accuracy": float(np.mean(predicted == truth)), "classes": rows,
            "confusion": matrix.tolist(), "ethanol_to_ethylene": int(matrix[e, h]),
            "ethylene_to_ethanol": int(matrix[h, e]),
            "ethanol_to_ethylene_rate": float(matrix[e, h] / matrix[e].sum()),
            "ethylene_to_ethanol_rate": float(matrix[h, e] / matrix[h].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    parent, candidate = Model.load(args.parent), Model.load(args.candidate)
    if parent.meta["classes"] != candidate.meta["classes"] or parent.meta["paths"] != candidate.meta["paths"]:
        raise ValueError("parent and candidate contracts differ")
    data = read_dataset(args.validation, "classification", parent.meta["classes"], parent.meta["paths"])
    results = {"parent": evaluate(parent, data), "candidate": evaluate(candidate, data)}
    print(json.dumps({"parent_sha256": checkpoint_digest(args.parent),
          "candidate_sha256": checkpoint_digest(args.candidate),
          "validation_sha256": "sha256:" + hashlib.sha256(args.validation.read_bytes()).hexdigest(),
          "results": results}, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
