"""Replay an unchanged v10 decision policy and one controlled A trigger offline."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import formal3_replay as common
from v10_trigger import RECALL_FLOOR, assess, resolve_action, retention_losses

from baselines.ethylene_head import InsufficientEvidence
from harness.sdk_runner import _training_signatures

np = common.np


def evaluate_once(model, validation):
    """Reuse the existing per-class confusion to compute overall A metrics."""
    groups = common._classification_groups(model, validation)
    classes = model.meta["classes"]
    counts = np.array([[groups.get(f"class:{label}", {}).get("confusion", {}).get(predicted, 0)
                        for predicted in classes] for label in classes])
    correct = counts.diagonal()
    denominator = counts.sum(axis=0) + counts.sum(axis=1)
    present = denominator > 0
    return {"metrics": {"accuracy": float(correct.sum() / counts.sum()),
                        "macro_f1": float(np.mean(2 * correct[present] / denominator[present]))},
            "groups": groups}


def authorized(path):
    root = path.resolve().parent
    spec = json.loads(path.read_text(encoding="utf-8"))
    parent = root / spec["parent"]
    if common.checkpoint_digest(parent) != spec["parent_sha256"]:
        raise ValueError("Initial parent SHA-256 mismatch")
    rounds = []
    for record in spec["rounds"]:
        paths = {key: root / record[key] for key in ("train", "validation")}
        for key, source in paths.items():
            digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != record[f"{key}_sha256"]:
                raise ValueError(f"{key} snapshot hash mismatch in {source}")
        if type(record["budget_available"]) is not bool:
            raise ValueError("budget_available must be a recorded boolean")
        rounds.append({**record, **paths})
    return parent, rounds, spec["baseline_description"]


def proxy(public, output):
    """Expand the existing approved starter files into two rounds per window."""
    schedule = list(common.proxy_rounds(public, output, "cumulative", stratified=True))
    parent = output / "proxy-parent"
    common.train_run("A", *schedule[0], parent, epochs=20, seed=42)
    # Fixed decisions for the proxy. There is no LLM call in this experiment.
    # Changed stages include both model-recommended retrain and keep.
    recommendations = ("keep", "keep", "retrain", "keep", "keep",
                       "keep", "keep", "keep", "retrain", "keep")
    rounds = [{"train": train, "validation": val, "stage": f"window-{(i // 2) + 1}",
               "recommended": recommendations[i], "budget_available": i != 6,
               "cumulative": True}
              for i, (train, val) in enumerate(schedule)]
    return parent / "checkpoint.npz", rounds, "v10 A priority with fixed proxy recommendations"


def candidate_result(config, data, before, validation, parent, action, dest, *, evaluate, balanced=False):
    extra = action["extra_train_args"]
    supported = {"--pair-head", "--ethylene-head", "--within-sensor-head", "--head-only"}
    if set(extra) - supported:
        raise ValueError(f"Unexpected task A training arguments: {extra}")
    trained = common.train_run("A", data["train"], data["validation"], dest, resume=parent,
                               epochs=action["epochs"], learning_rate=action["learning_rate"],
                               batch_size=action.get("batch_size"), sampling="balanced" if balanced else None,
                               pair_head="--pair-head" in extra, ethylene_head="--ethylene-head" in extra,
                               within_sensor_head="--within-sensor-head" in extra,
                               head_only="--head-only" in extra)
    checkpoint = dest / "checkpoint.npz"
    model = common.Model.load(checkpoint)
    after = evaluate(model, validation)
    if (after["metrics"] != trained["validation_after"]
            or before["metrics"] != trained["validation_before"]
            or not np.array_equal(model.predict(validation["x"]),
                                  common.Model.load(checkpoint).predict(validation["x"]))):
        raise RuntimeError("Checkpoint evaluation mismatch")
    after["training_seconds"] = trained["training_seconds"]
    return checkpoint, {"after": after, "candidate_sha256": common.checkpoint_digest(checkpoint),
                        "gate": common.gates.compare(config, before, after)}


def old_class_losses(config, parent_before, candidate_after):
    gate = config["gates"]
    minimum = gate["min_group_support"]
    return {name: group["macro_f1"] - candidate_after["groups"][name]["macro_f1"]
            for name, group in parent_before["groups"].items()
            if group["support"] >= minimum and name in candidate_after["groups"]
            and group["macro_f1"] - candidate_after["groups"][name]["macro_f1"] > gate["max_group_delta"]}


def replay(config, initial, schedule, output, *, controlled, protect_retention=False, evaluate=common.evaluate):
    parent, previous_validation, reference = initial, None, None
    seen, rejected, records = set(), set(), []
    classes = common.CLASSES
    for index, frame in enumerate(schedule, 1):
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        ds = common.read_dataset(frame["train"], "classification", classes)
        vd = common.read_dataset(frame["validation"], "classification", classes, ds["paths"])
        if set(ds["ids"]) & set(vd["ids"]):
            raise ValueError("Training/validation IDs overlap")
        new_indices = []
        for row, key in enumerate(common.identities(ds)):
            if key not in seen:
                new_indices.append(row)
                seen.add(key)
        if reference is None:
            reference = common.drift.reference_stats(ds, "classification", classes)
        shift = None
        minimum = config["gates"]["min_group_support"]
        if len(new_indices) >= minimum:
            new = {**ds, "x": ds["x"][new_indices], "y": ds["y"][new_indices]}
            shift = common.drift.compare(reference, new, config, classes)["drifted"]
        model = common.Model.load(parent)
        digest = common.checkpoint_digest(parent)
        before = evaluate(model, vd)
        old = evaluate(model, previous_validation) if previous_validation is not None else {}
        signal = assess(before, old, new_rows=len(new_indices) if index > 1 else None,
                        min_support=minimum, min_drop=config["drift"]["metric_drop_threshold"], input_drift=shift)
        options = common.actions.sdk_options(config, model.meta, ds, classes)
        recommended = frame["recommended"]
        if recommended not in ({"keep"} | set(common.actions.SDK_TRAINING_ACTIONS)) or recommended not in options:
            raise ValueError(f"Replay requires a supported keep/training recommendation, got {recommended!r}")
        hashes = {"train_sha256": ds["sha256"], "validation_sha256": vd["sha256"]}
        signatures, _ = _training_signatures(options, config, before, ds, classes, digest, hashes)
        keys = {name: json.dumps(signature, sort_keys=True)
                for name, signature in signatures.items()}
        action, reason = resolve_action(
            recommended, options, model.meta, before, signal, enabled=controlled,
            budget_available=frame["budget_available"],
            rejected_actions={name for name, key in keys.items() if key in rejected},
            head_min_f1=config["actions"].get("head_min_parent_f1", 0.85))
        record = {"round": index, "stage": frame["stage"], "parent_sha256": digest, **hashes,
                  "before": before, "same_parent_previous": old, "signal": signal,
                  "groups_of_interest": {label: before["groups"].get(f"class:{label}")
                                         for label in ("Toluene", "Ethanol")},
                  "recommended": recommended, "action": action, "action_reason": reason,
                  "status": "triggered_not_run" if controlled and signal["triggered"] else "not_triggered"}
        selected = before
        if action in signatures:
            dest = output / f"round-{index:02d}"
            try:
                checkpoint, result = candidate_result(config, frame, before, vd, parent,
                                                      signatures[action]["action"], dest, evaluate=evaluate)
            except InsufficientEvidence as exc:
                record.update(status="training_error", error=str(exc))
            else:
                record.update(result)
                forced_update = controlled and reason == "controlled_trigger"
                shadow_eligible = forced_update and frame.get("cumulative") is True
                old_after = None
                if previous_validation is not None and (shadow_eligible or (forced_update and protect_retention)):
                    old_after = evaluate(common.Model.load(checkpoint), previous_validation)
                failures = {}
                if forced_update and protect_retention:
                    if not result["gate"]["accepted"]:
                        failures["original_gate"] = result["gate"]["reasons"]
                    for name, pair in (("current", (before, result["after"])), ("previous", (old, old_after))):
                        if pair[1] is not None:
                            losses = retention_losses(*pair)
                            if losses:
                                failures[name] = losses
                    record["retention_failures"] = failures
                if result["gate"]["accepted"] and not failures:
                    record["status"] = "adopted_offline"
                    selected, next_parent = result["after"], checkpoint
                else:
                    record["status"] = "trained_rejected"
                    selected, next_parent = before, parent
                    rejected.add(keys[action])
                if shadow_eligible and old_after is not None:
                    losses = old_class_losses(config, old, old_after)
                    if losses:
                        _, balance = candidate_result(config, frame, before, vd, parent,
                                                      signatures[action]["action"],
                                                      output / f"balanced-{index:02d}",
                                                      evaluate=evaluate, balanced=True)
                        balance["unbalanced_old_validation"] = old_after
                        balance["old_class_losses"] = losses
                        balance_checkpoint = output / f"balanced-{index:02d}/checkpoint.npz"
                        balance["balanced_old_validation"] = evaluate(
                            common.Model.load(balance_checkpoint), previous_validation)
                        record["balanced_shadow"] = balance
                if common.checkpoint_digest(parent) != digest:
                    raise RuntimeError("Parent checkpoint changed during training")
                parent = next_parent
        record.update(selected=selected, wall_s=time.perf_counter() - wall_start,
                      cpu_s=time.process_time() - cpu_start)
        records.append(record)
        previous_validation = vd
    return records


def summarize(rounds, minimum):
    stages = {row["stage"]: row["selected"]["metrics"]["macro_f1"] for row in rounds}
    event = next((row for row in rounds if row["signal"]["triggered"]), None)
    delays = {}
    if event is not None:
        subsequent = rounds[event["round"] - 1:]
        weak = event["signal"]["weak_classes"]
        criteria = {
            "attempt": lambda row: row["action"] in common.actions.SDK_TRAINING_ACTIONS,
            "local_gate_pass": lambda row: row.get("gate", {}).get("accepted", False),
            "offline_adoption": lambda row: row["status"] == "adopted_offline",
            "recall_recovery": lambda row: all(
                row["selected"]["groups"].get(name, {}).get("support", 0) >= minimum
                and row["selected"]["groups"][name]["recall"] >= max(
                    RECALL_FLOOR, evidence["recall"] + (evidence["same_parent_recall_drop"] or 0))
                for name, evidence in weak.items()),
        }
        delays = {name: next((row["round"] - event["round"] for row in subsequent if eligible(row)), None)
                  for name, eligible in criteria.items()}
    return {"stage_end_macro_f1": stages, "stage_equal_mean": sum(stages.values()) / len(stages),
            "worst_stage": min(stages, key=stages.get), "worst_stage_macro_f1": min(stages.values()),
            "first_trigger_round": event["round"] if event else None, "recovery_delays": delays,
            "training_attempts": sum(row["action"] in common.actions.SDK_TRAINING_ACTIONS for row in rounds),
            "balanced_trials": sum("balanced_shadow" in row for row in rounds),
            "wall_s": sum(row["wall_s"] for row in rounds), "cpu_s": sum(row["cpu_s"] for row in rounds)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--protect-retention", action="store_true",
                        help="add an offline track guarding current and previous validation metrics")
    parser.add_argument("--single-pass-evaluation", action="store_true",
                        help="compare a single-prediction equivalent of the task A validation")
    parser.add_argument("--config", type=Path, default=common.REPO / "configs/harness-a.member.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    parent, schedule, description = (authorized(args.source) if args.manifest
                                     else proxy(args.source, args.output))
    if len(schedule) != 10:
        raise ValueError("Expected ten rounds")
    config = common.load_config(args.config)
    if config["profile"] != "A":
        raise ValueError("Expected a task A configuration")
    output = {"mode": "authorized" if args.manifest else "starter_proxy",
              "baseline_description": description, "seed": common.Model.load(parent).meta["seed"],
              "initial_parent_sha256": common.checkpoint_digest(parent),
              "single_pass_evaluation": args.single_pass_evaluation,
              "gates": config["gates"], "recall_floor": RECALL_FLOOR,
              "recall_drop_threshold": config["drift"]["metric_drop_threshold"]}
    tracks = [("original", False, False), ("controlled", True, False)]
    if args.protect_retention:
        tracks.append(("protected", True, True))
    for name, enabled, protect in tracks:
        evaluate = evaluate_once if args.single_pass_evaluation else common.evaluate
        rounds = replay(config, parent, schedule, args.output / name, controlled=enabled,
                        protect_retention=protect, evaluate=evaluate)
        output[name] = {"summary": summarize(rounds, config["gates"]["min_group_support"]), "rounds": rounds}
    output["peak_rss_kib"] = common.resource.getrusage(common.resource.RUSAGE_SELF).ru_maxrss
    (args.output / "result.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
