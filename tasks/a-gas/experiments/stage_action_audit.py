"""Compare the three task A actions from the same checked parent and snapshot."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import controlled_resume as run
from a_evaluation import classification_metrics, evaluate_once
from baselines.ethylene_head import InsufficientEvidence
from contest_scoring import recovery


def audit_stage(parent_path, training, validation, holdouts, output, *, can_train, previous_f1=None):
    if "current" in holdouts:
        raise ValueError("'current' is reserved for the selected window")
    parent_sha = run.checkpoint_digest(parent_path)
    parent = run.Model.load(parent_path)
    fit_rows = {x.tobytes() for x in run.feature_rows(training)}
    validation_rows = {x.tobytes() for x in run.feature_rows(validation)}
    holdout_rows = {x.tobytes() for data in holdouts.values() for x in run.feature_rows(data)}
    if fit_rows & (validation_rows | holdout_rows) or validation_rows & holdout_rows:
        raise ValueError("Training, current validation and independent holdout features must be disjoint")

    before = evaluate_once(parent, validation)
    old = {name: evaluate_once(parent, data) for name, data in holdouts.items()}
    datasets = {"current": validation, **holdouts}
    options = run.actions.sdk_options(run.CONFIG, parent.meta, training, run.CLASSES)
    decisions = {"keep": {"validation": before, "holdouts": old, "checkpoint_sha256": parent_sha}}
    for action in ("fit_ethylene_head", "retrain"):
        if not can_train or action not in options:
            decisions[action] = {"status": "blocked", "reason": "budget" if not can_train else "training_support"}
            continue
        config = options[action]
        model = deepcopy(parent)
        model.meta["learning_rate"] = config["learning_rate"]
        cpu, wall = time.process_time(), time.perf_counter()
        refit = False
        if action == "fit_ethylene_head":
            try:
                model.meta["ethylene_head"] = run.fit_ethylene_head(training["x"], training["y"], run.CLASSES)
            except InsufficientEvidence as exc:
                decisions[action] = {"status": "blocked", "reason": str(exc)}
                continue
        else:
            refit, _ = run.actions.pair_head_allowed(run.CONFIG, before, training, run.CLASSES)
            if refit:
                model.meta["pair_head"] = run.fit_pair_head(training["x"], training["y"], run.CLASSES)
            model.fit(training["x"], training["y"], config["epochs"])
        fit_wall, fit_cpu = time.perf_counter() - wall, time.process_time() - cpu
        checkpoint = output / f"{action}.npz"
        model.save(checkpoint)
        readback = run.Model.load(checkpoint)
        scores = {}
        for name, data in datasets.items():
            actual = readback.predict(data["x"])
            if not run.np.array_equal(actual, model.predict(data["x"])):
                raise RuntimeError("Reload changed a candidate's predictions")
            scores[name] = classification_metrics(readback.meta["classes"], data["y"], actual.argmax(axis=1))
        after = scores.pop("current")
        gate = run.gates.compare(run.CONFIG, before, {**after, "training_seconds": fit_wall})
        failures = run.nonregression(before, after)
        holdout_failures = {name: run.nonregression(old[name], value) for name, value in scores.items()}
        decisions[action] = {
            "status": "measured", "validation": after, "holdouts": scores, "gate": gate,
            "validation_regressions": failures, "holdout_regressions": holdout_failures,
            "passes_local_checks": gate["accepted"] and not failures and not any(holdout_failures.values()),
            "checkpoint_sha256": run.checkpoint_digest(checkpoint), "epochs": config["epochs"],
            "pair_head_refitted": refit, "train_wall_s": fit_wall, "train_cpu_s": fit_cpu,
        }
    if previous_f1 is not None:
        for row in decisions.values():
            if "validation" in row:
                measured = {"before_drift": previous_f1, "first_after_drift": row["validation"]["metrics"]["macro_f1"]}
                row["validation_first_stage_recovery"] = recovery("A", measured, ["first_after_drift"])["events"]["first_after_drift"]
    if run.checkpoint_digest(parent_path) != parent_sha:
        raise RuntimeError("Parent checkpoint changed")
    return {"parent_sha256": parent_sha, "train_sha256": training["sha256"],
            "validation_sha256": validation["sha256"], "holdout_sha256": {
                name: data["sha256"] for name, data in holdouts.items()
            }, "actions": decisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="one authorized task A parent and its hashed local snapshots")
    parser.add_argument("output", type=Path)
    parser.add_argument("--round", type=int, default=1, help="1-based window in the manifest")
    parser.add_argument("--previous-f1", type=float, help="actual selected Macro F1 just before the drift event")
    args = parser.parse_args()
    if args.previous_f1 is not None and not 0 <= args.previous_f1 <= 1:
        parser.error("--previous-f1 must be within [0, 1]")
    parent, rounds, holdouts = run.manifest(args.manifest)
    if not 1 <= args.round <= len(rounds):
        parser.error("--round must identify an existing window")
    if "current" in holdouts:
        parser.error("'current' is reserved for the selected window")
    args.output.mkdir(parents=True, exist_ok=False)
    training, validation, can_train = rounds[args.round - 1]
    result = audit_stage(parent, training, validation, holdouts, args.output, can_train=can_train,
                         previous_f1=args.previous_f1)
    result["manifest_sha256"] = run.sha256(args.manifest.read_bytes())
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
