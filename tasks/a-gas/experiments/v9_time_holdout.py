"""Offline incremental-head diagnosis; never changes the production checkpoint.

The supplied parent may already have seen batch1. This is a held-out check of
the NEW head fit only, not an independent generalization estimate of the parent.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BASELINE_CPU_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset, sha256
from baselines.ethylene_head import fit_ethylene_head, InsufficientEvidence
from baselines.within_sensor_head import fit_within_sensor_head, InsufficientEvidence as WithinInsufficient


def split_rows(rows):
    indices = [row.get("meta", {}).get("source_index") for row in rows]
    if any(type(index) is not int for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("unique integer meta.source_index required; do not infer time from IDs")
    if any(row.get("meta", {}).get("source_batch") != 1 for row in rows):
        raise ValueError("this diagnostic requires batch1 only")
    order = np.argsort(indices)
    cut = int(len(rows) * .8)
    if not 0 < cut < len(rows):
        raise ValueError("insufficient rows")
    return order[:cut], order[cut:]


def score(model, x, y):
    predicted = model.predict(x).argmax(axis=1)
    matrix = np.zeros((6, 6), dtype=int)
    np.add.at(matrix, (y, predicted), 1)
    f1 = 2 * matrix.diagonal() / np.maximum(matrix.sum(0) + matrix.sum(1), 1)
    return dict(macro_f1=float(f1.mean()), accuracy=float(np.mean(y == predicted)),
                f1=dict(zip(model.meta["classes"], f1.tolist())),
                support=dict(zip(model.meta["classes"], matrix.sum(1).tolist())),
                confusion_matrix=matrix.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output must not exist")
    parent = Model.load(args.parent)
    rows = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines() if line.strip()]
    fit, held = split_rows(rows)
    data = read_dataset(args.train, "classification", parent.meta["classes"])
    x, y = data["x"], data["y"]
    before = score(parent, x[held], y[held])
    result = dict(purpose="offline_incremental_head_diagnostic", official_scoring_ready=False,
                  limitation="Parent may have seen all batch1; only new head fitting excludes held-out rows.",
                  train_sha256=sha256(args.train.read_bytes()), parent_sha256=checkpoint_digest(args.parent),
                  fit_rows=len(fit), held_rows=len(held), before=before, candidates=[])
    for name, fitter, exception in (("ethylene_head", fit_ethylene_head, InsufficientEvidence),
                                    ("within_sensor_head", fit_within_sensor_head, WithinInsufficient)):
        candidate = copy.deepcopy(parent)
        item = dict(action=name, eligible=False)
        if name == "within_sensor_head" and "ethylene_head" not in parent.meta:
            item["reason"] = "parent has no ethylene head"
        else:
            try:
                candidate.meta[name] = fitter(x[fit], y[fit], parent.meta["classes"])
                after = score(candidate, x[held], y[held])
                supported = all(before["support"][c] >= 20 for c in ("Ethanol", "Ethylene"))
                item.update(after=after, source_non_degradation=after["macro_f1"] >= before["macro_f1"],
                            target_support_sufficient=supported,
                            eligible=supported and after["macro_f1"] >= before["macro_f1"],
                            reason=("source check only; separate official public gate still required" if supported
                                    else "insufficient Ethanol/Ethylene held-out support; no acceptance evidence"))
            except (exception, ValueError) as exc:
                item["reason"] = str(exc)
        result["candidates"].append(item)
    result["parent_unchanged"] = checkpoint_digest(args.parent) == result["parent_sha256"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
