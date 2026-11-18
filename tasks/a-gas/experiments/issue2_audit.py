"""Reproducible task-A issue #2 fixtures and synthetic sensor-group stress.

All model fitting uses the supplied public train batch. Public validation is
used only to evaluate the fixed scenarios below. This is not a platform run.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
from baselines.data import read_dataset, sha256
from baselines.model import Model, checkpoint_digest
from baselines.pair_head import fit_pair_head

PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
CLASSES = json.loads((TASK / "baselines/configs/A.json").read_text())["classes"]
SEEDS = (42, 43, 44)
MIN_TRAIN = MIN_HISTORY = 20
MIN_CONFUSION = .10
MIN_MACRO_GAIN = .005


def diagnostic(expected, predicted):
    expected = np.asarray(expected, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    if expected.shape != predicted.shape or expected.ndim != 1:
        raise ValueError("label vectors must have equal one-dimensional shape")
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (expected, predicted), 1)
    support = confusion.sum(axis=1)
    f1 = np.divide(2 * np.diag(confusion), support + confusion.sum(axis=0),
                   out=np.zeros(len(CLASSES)), where=(support + confusion.sum(axis=0)) > 0)
    a, e = CLASSES.index("Acetaldehyde"), CLASSES.index("Ethanol")
    recall = float(confusion[a, a] / support[a]) if support[a] else None
    return {"confusion": confusion.tolist(), "support": dict(zip(CLASSES, support.tolist())),
            "class_f1": dict(zip(CLASSES, f1.tolist())), "macro_f1": float(f1.mean()),
            "acetaldehyde_recall": recall, "acetaldehyde_to_ethanol": int(confusion[a, e]),
            "acetaldehyde_to_ethanol_rate": float(confusion[a, e] / support[a]) if support[a] else None,
            "false_positive_rate": {name: float((confusion[:, index].sum() - confusion[index, index]) /
                max(1, len(expected) - support[index])) for index, name in enumerate(CLASSES)}}


def eligibility(before, source_counts):
    """Proposed two-stage rule; common Harness still owns the actual gate."""
    if min(source_counts.get(name, 0) for name in ("Ethanol", "Acetaldehyde")) < MIN_TRAIN:
        return False, "insufficient current training support"
    if before["support"]["Acetaldehyde"] < MIN_HISTORY:
        return False, "insufficient independent historical support"
    rate = before["acetaldehyde_to_ethanol_rate"]
    if rate is None or rate < MIN_CONFUSION:
        return False, "specific confusion below threshold"
    return True, "eligible for candidate fit"


def accept(before, after, eligible):
    return bool(eligible and after["macro_f1"] >= before["macro_f1"] + MIN_MACRO_GAIN
                and after["class_f1"]["Acetaldehyde"] >= before["class_f1"]["Acetaldehyde"])


def fixtures():
    labels = np.repeat(np.arange(len(CLASSES)), 20)
    a, e, other = (CLASSES.index(name) for name in ("Acetaldehyde", "Ethanol", "Ethylene"))
    a_rows = np.flatnonzero(labels == a)
    cases = {}
    for name, wrong, destination in (("high_a_to_e", 4, e), ("high_a_to_other", 4, other),
                                     ("good_recall", 1, e), ("threshold_equal", 2, e)):
        before = labels.copy()
        before[a_rows[:wrong]] = destination
        after = before.copy()
        if name == "high_a_to_e":
            after[a_rows[:3]] = a
        initial, candidate = diagnostic(labels, before), diagnostic(labels, after)
        allowed, reason = eligibility(initial, {"Ethanol": 90, "Acetaldehyde": 30})
        cases[name] = {"synthetic": True, "before": initial, "candidate": candidate,
                       "eligible": allowed, "reason": reason, "accept": accept(initial, candidate, allowed)}
    return cases


def perturb(x, train_x, scenario, seed):
    """Fixed 16-by-8 feature layout; sensor indices have no inferred physical names."""
    rng = np.random.default_rng(seed)
    result = x.reshape(-1, 16, 8).copy()
    source = train_x.reshape(-1, 16, 8)
    if scenario == "group_gain":
        gains = rng.uniform(1.20, 1.35, size=(1, 4, 8))
        result[:, :4, :] *= gains
    elif scenario == "group_offset":
        scale = source[:, 4:8, :].std(axis=0, keepdims=True)
        signs = rng.choice((-1, 1), size=(1, 4, 8))
        result[:, 4:8, :] += signs * scale * .5
    elif scenario == "saturation_attenuation":
        low, high = np.quantile(source[:, 8:12, :], [.2, .8], axis=0)
        result[:, 8:12, :] = np.clip(result[:, 8:12, :], low, high)
        result[:, 12:16, :] *= rng.uniform(.5, .7, size=(1, 4, 8))
    else:
        raise ValueError(scenario)
    return result.reshape(-1, 128)


def stress(plain, headed, train, validation):
    y = validation["y"]
    clean_plain = diagnostic(y, plain.predict(validation["x"]).argmax(axis=1))
    clean_head = diagnostic(y, headed.predict(validation["x"]).argmax(axis=1))
    output = {"clean": {"mlp": clean_plain, "pair_head": clean_head}, "scenarios": {}}
    for scenario in ("group_gain", "group_offset", "saturation_attenuation"):
        rows = []
        for seed in SEEDS:
            changed = perturb(validation["x"], train["x"], scenario, seed)
            scores = {}
            for key, model, clean in (("mlp", plain, clean_plain), ("pair_head", headed, clean_head)):
                item = diagnostic(y, model.predict(changed).argmax(axis=1))
                drops = {name: clean["class_f1"][name] - item["class_f1"][name] for name in CLASSES}
                item["largest_f1_drop_class"] = max(drops, key=drops.get)
                item["largest_f1_drop"] = max(drops.values())
                scores[key] = item
            rows.append({"seed": seed, "mlp": scores["mlp"], "pair_head": scores["pair_head"]})
        output["scenarios"][scenario] = rows
    return output


def new_drift_paths(plain, headed, train, validation):
    """Same synthetic shift for source fit and independent public validation eval."""
    current_train = perturb(train["x"], train["x"], "group_gain", 42)
    current_eval = perturb(validation["x"], train["x"], "group_gain", 42)
    refitted = Model.load(PACK / "checkpoint.npz")
    refitted.meta["pair_head"] = fit_pair_head(current_train, train["y"], CLASSES)
    refitted.validate()
    result = {}
    for key, model in (("retain_old_head", headed), ("refit_current_train", refitted),
                       ("historical_unheaded", plain)):
        result[key] = diagnostic(validation["y"], model.predict(current_eval).argmax(axis=1))
    return {"synthetic": True, "shift": "group_gain/seed=42 on source and evaluation",
            "historical_unheaded_available": True, "paths": result}


def main():
    plain = Model.load(PACK / "checkpoint.npz")
    train_path, val_path = PACK / "public/train.jsonl", PACK / "public/validation.jsonl"
    train = read_dataset(train_path, "classification", CLASSES)
    val = read_dataset(val_path, "classification", CLASSES, train["paths"])
    headed = Model.load(PACK / "checkpoint.npz")
    headed.meta["pair_head"] = fit_pair_head(train["x"], train["y"], CLASSES)
    headed.validate()
    report = {"format": "contest.a-issue2-audit.v1", "synthetic_fixtures": fixtures(),
              "grouped_stress": stress(plain, headed, train, val),
              "new_drift_paths": new_drift_paths(plain, headed, train, val),
              "seeds": list(SEEDS), "input_sha256": {"train": sha256(train_path.read_bytes()),
                  "validation": sha256(val_path.read_bytes())},
              "official_checkpoint_sha256": checkpoint_digest(PACK / "checkpoint.npz"),
              "code_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
