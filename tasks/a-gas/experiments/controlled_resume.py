"""Replay one bounded A short-train attempt when new training evidence supports it."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parents[1]
sys.path[:0] = [str(TASK), str(REPO)]

from baselines.data import read_dataset, sha256
from baselines.ethylene_head import fit_ethylene_head
from baselines.model import Model, checkpoint_digest
from baselines.pair_head import fit_pair_head
from baselines.train import metrics, train_run
from harness import actions, drift, gates
from harness._worker import _classification_groups
from harness.config import load_config
import numpy as np

CONFIG = load_config(REPO / "configs/harness-a.member.json")
PROFILE = json.loads((TASK / "baselines/configs/A.json").read_text(encoding="utf-8"))
CLASSES = PROFILE["classes"]
MIN_SUPPORT = CONFIG["gates"].get("min_group_support", 20)
CLASS_DROP = CONFIG["drift"]["metric_drop_threshold"]
LOW_RECALL = 0.50
EPOCHS = 3
LEARNING_RATE = 0.003
SEED = 42
V6_PARENT_SHA = "sha256:636defedd876ecac58c2e6881b4e29a2b2cebfa2587404904860dce5c4aab5a1"


def evaluate(model, data):
    return {"metrics": metrics(model, data), "groups": _classification_groups(model, data)}


def feature_rows(data):
    # Canonical numeric content ignores ID, JSON representation, and signed zero.
    return np.where(data["x"] == 0, 0.0, data["x"]).astype("<f8")


def unique_rows(data, seen):
    """Return stable row indices for unique current data and previously unseen content."""
    indices, fresh = [], []
    current = set()
    for index, (row, label) in enumerate(zip(feature_rows(data), data["y"])):
        key = hashlib.sha256(row.tobytes() + bytes([label])).digest()
        if key not in current:
            indices.append(index)
            current.add(key)
            if key not in seen:
                fresh.append(index)
    seen.update(current)
    return indices, fresh


def trigger(current, previous, fresh_count, can_train, recommended_action="keep"):
    """Return a task A recommendation for the captain's action-priority check."""
    weak = []
    for label, group in current["groups"].items():
        if group["support"] < MIN_SUPPORT:
            continue
        prior = previous["groups"].get(label) if previous else None
        drop = None
        if prior and prior["support"] >= MIN_SUPPORT:
            drop = prior["macro_f1"] - group["macro_f1"]
        if group["recall"] < LOW_RECALL or (drop is not None and drop >= CLASS_DROP):
            weak.append({"class": label, "support": group["support"],
                         "recall": group["recall"], "f1_drop": drop})
    if previous is None or fresh_count < MIN_SUPPORT or not weak:
        reason = "initial_observation" if previous is None else (
            "insufficient_unique_new_rows" if fresh_count < MIN_SUPPORT else "no_supported_weak_class")
        return {"signal": False, "action": recommended_action, "reason": reason, "weak": weak}
    if not can_train:
        return {"signal": True, "action": "keep", "reason": "budget", "weak": weak}
    # A supported weak-class regression needs a six-class update, including for strong parents.
    return {"signal": True, "action": "retrain", "reason": "supported_weak_class", "weak": weak}


def nonregression(before, after):
    failures = [key for key, old in before["metrics"].items() if after["metrics"][key] < old]
    for name, old in before["groups"].items():
        for key in ("macro_f1", "recall"):
            if after["groups"][name][key] < old[key]:
                failures.append(f"{name}.{key}")
    return failures


def select(data, indices, x=None):
    matrix = data["x"][indices] if x is None else x
    labels = data["y"][indices]
    identity = sha256(feature_rows({"x": matrix}).tobytes() + labels.astype("<i8").tobytes())
    return {"x": matrix, "y": labels, "paths": data["paths"], "sha256": identity,
            "ids": [data["ids"][index] for index in indices]}


def shifted(x, seed, spread):
    gain = np.exp(np.random.default_rng(seed).uniform(-spread, spread, size=16))
    return x * np.repeat(gain, 8)


def proxy(source, public, output, schedule):
    """Use disjoint class-ordered source rows for fitting, arrivals, and acceptance."""
    blocks = [np.array_split(np.flatnonzero(source["y"] == i), 10) for i in range(len(CLASSES))]

    def indices(start, stop):
        return np.sort(np.concatenate([part for group in blocks for part in group[start:stop]]))

    initial = select(source, indices(0, 5))
    held = indices(8, 10)
    initial_model = Model("classification", initial["paths"], CLASSES, initial["x"], initial["y"],
                          hidden=PROFILE["hidden"], seed=SEED, learning_rate=LEARNING_RATE,
                          batch_size=PROFILE["batch_size"])
    initial_model.meta["profile"] = "A"
    initial_model.fit(initial["x"], initial["y"], PROFILE["epochs"])
    initial_model.meta["pair_head"] = fit_pair_head(initial["x"], initial["y"], CLASSES)
    initial_model.fit(initial["x"], initial["y"], EPOCHS)
    initial_model.meta["ethylene_head"] = fit_ethylene_head(initial["x"], initial["y"], CLASSES)
    parent = output / "proxy-parent.npz"
    initial_model.save(parent)
    if not np.array_equal(Model.load(parent).predict(source["x"][held]),
                          initial_model.predict(source["x"][held])):
        raise RuntimeError("proxy parent did not reload identically")

    every_public = np.arange(len(public["y"]))
    stages = [(initial, public, True)]
    holdouts = {"source_tail": select(source, held)}
    rows_by_id = dict(zip(initial["ids"], initial["x"]))
    for i, spread in enumerate((0.4, 0.55, 0.7)):
        arrival = indices(5 + i, 6 + i)
        new = shifted(source["x"][arrival], 100 + i, spread)
        start = 0 if schedule == "cumulative" else 5 + i
        train_indices = indices(start, 6 + i)
        if schedule == "cumulative":
            # Preserve fit order. The renamed replay snapshot is not used as history.
            rows_by_id.update(zip((source["ids"][j] for j in arrival), new))
            current = np.asarray([rows_by_id[source["ids"][j]] for j in train_indices])
        else:
            current = new
        train = select(source, train_indices, current)
        valid = select(public, every_public, shifted(public["x"], 200 + i, spread))
        holdouts[f"source_tail_gain_{i + 1}"] = select(source, held, shifted(source["x"][held], 200 + i, spread))
        stages.append((train, valid, True))
        reverse = select(train, np.arange(len(train["y"]) - 1, -1, -1))
        reverse["ids"] = [f"renamed-{i}-{j}" for j in range(len(reverse["y"]))]
        stages.append((reverse, valid, True))
    return parent, stages, holdouts


def read_data(path, paths=None):
    data = read_dataset(path, "classification", CLASSES, paths)
    if len(data["paths"]) != 128:
        raise ValueError("task A requires sixteen sensors with eight features each")
    return data


def manifest(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    root = path.resolve().parent
    parent = root / spec["parent"]
    if checkpoint_digest(parent) != spec["parent_sha256"]:
        raise ValueError("initial checkpoint SHA-256 mismatch")
    paths = Model.load(parent).meta["paths"]
    stages = []
    for row in spec["rounds"]:
        train, validation = (read_data(root / row[key], paths) for key in ("train", "validation"))
        if (train["sha256"], validation["sha256"]) != (row["train_sha256"], row["validation_sha256"]):
            raise ValueError("snapshot SHA-256 mismatch")
        if type(row["can_train"]) is not bool:
            raise ValueError("can_train must be a boolean from the round budget check")
        stages.append((train, validation, row["can_train"]))
    holdouts = {}
    for name, entry in spec["holdouts"].items():
        holdouts[name] = read_data(root / entry["path"], paths)
        if holdouts[name]["sha256"] != entry["sha256"]:
            raise ValueError("acceptance snapshot SHA-256 mismatch")
    if not stages or not holdouts:
        raise ValueError("a replay requires stages and an independent acceptance set")
    return parent, stages, holdouts


def balanced_history(raw, unique, fresh):
    """Replace a quarter of old rows with a class-balanced draw from this snapshot."""
    new = set(fresh)
    historical = np.asarray([i for i in unique if i not in new], dtype=int)
    budget = len(historical) // 4
    buckets = [historical[raw["y"][historical] == i] for i in range(len(CLASSES))]
    available = [bucket for bucket in buckets if len(bucket)]
    if not budget or len(available) < 2:
        return None
    rng = np.random.default_rng(SEED)
    destinations = np.sort(rng.choice(historical, size=budget, replace=False))
    draws = [int(rng.choice(available[index % len(available)])) for index in range(budget)]
    replacements = dict(zip(destinations, draws))
    return select(raw, [replacements.get(i, i) for i in unique])


def train_candidate(parent, before, train, validation, holdouts, dest, pair):
    fitted = deepcopy(parent)
    fitted.meta["learning_rate"] = LEARNING_RATE
    started, cpu = time.monotonic(), time.process_time()
    if pair:
        fitted.meta["pair_head"] = fit_pair_head(train["x"], train["y"], CLASSES)
    fitted.fit(train["x"], train["y"], EPOCHS)
    train_seconds, train_cpu_s = time.monotonic() - started, time.process_time() - cpu
    fitted.save(dest)
    candidate = Model.load(dest)
    for data in (validation, *holdouts.values()):
        if not np.array_equal(fitted.predict(data["x"]), candidate.predict(data["x"])):
            raise RuntimeError("candidate predictions changed on reload")
    after = evaluate(candidate, validation)
    gate = gates.compare(CONFIG, before, {**after, "training_seconds": train_seconds})
    independent = {name: {"before": evaluate(parent, data), "candidate": evaluate(candidate, data)}
                   for name, data in holdouts.items()}
    holdout_failures = {name: nonregression(scores["before"], scores["candidate"])
                        for name, scores in independent.items()}
    return {"after": after, "gate": gate, "independent": independent,
            "public_failures": nonregression(before, after), "holdout_failures": holdout_failures,
            "candidate": dest.name, "candidate_sha256": checkpoint_digest(dest), "reload_identical": True,
            "train_seconds": train_seconds, "train_cpu_s": train_cpu_s, "train_sha256": train["sha256"],
            "train_support": np.bincount(train["y"], minlength=len(CLASSES)).tolist()}


def replay(parent_path, stages, holdouts, output, compare_balanced=False):
    seen = set()
    previous_validation = None
    reference = None
    rounds = []
    selected_paths = [parent_path]
    fixed_parent = Model.load(parent_path)
    stage_validations = {}
    all_fit = {row.tobytes() for train, _, _ in stages for row in feature_rows(train)}
    gate_rows = {row.tobytes() for _, valid, _ in stages for row in feature_rows(valid)}
    independent_rows = {row.tobytes() for data in holdouts.values() for row in feature_rows(data)}
    if all_fit & (gate_rows | independent_rows) or gate_rows & independent_rows:
        raise ValueError("fitting, gate, and acceptance data must be disjoint by feature content")

    for index, (raw, validation, budget) in enumerate(stages, 1):
        started, cpu = time.monotonic(), time.process_time()
        parent_path = selected_paths[-1]
        parent_sha = checkpoint_digest(parent_path)
        parent = Model.load(parent_path)
        if parent.meta["seed"] != SEED or parent.meta["classes"] != CLASSES or parent.meta["paths"] != raw["paths"]:
            raise ValueError("incompatible task A parent")
        indices, fresh = unique_rows(raw, seen)
        train = select(raw, indices)
        before = evaluate(parent, validation)
        previous = evaluate(parent, previous_validation) if previous_validation is not None else None
        proposal = trigger(before, previous, len(fresh), budget)
        if reference is None:
            reference = drift.reference_stats(train, "classification", CLASSES)
        shift = drift.compare(reference, select(raw, fresh), CONFIG, CLASSES) if len(fresh) >= MIN_SUPPORT else None
        record = {"round": index, "parent_sha256": parent_sha, "raw_train_sha256": raw["sha256"],
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "rows": len(raw["y"]), "unique": len(indices), "new": len(fresh),
                  "current_support": np.bincount(train["y"], minlength=len(CLASSES)).tolist(),
                  "new_support": np.bincount(raw["y"][fresh], minlength=len(CLASSES)).tolist(),
                  "shift": shift, "proposal": proposal, "before": before, "status": "not_triggered"}
        if proposal["signal"]:
            record["status"] = "blocked"
        if proposal["action"] == "retrain":
            pair, pair_reason = actions.pair_head_allowed(CONFIG, before, train, CLASSES)
            dest = output / f"candidate-{index:02}.npz"
            record.update(train_candidate(parent, before, train, validation, holdouts, dest, pair))
            # Public selection drives the simulated history. Independent scores are acceptance evidence.
            accepted = record["gate"]["accepted"] and not record["public_failures"]
            if accepted:
                selected_paths.append(dest)
            record.update(status="adopted" if accepted else "rejected", pair_head=pair, pair_reason=pair_reason)
            # Offline ablation only. It shares the parent and never drives the simulated history.
            if compare_balanced:
                balanced = balanced_history(raw, indices, fresh)
                if balanced is not None:
                    dest = output / f"balanced-{index:02}.npz"
                    record["balanced_history"] = train_candidate(
                        parent, before, balanced, validation, holdouts, dest, pair)
        if checkpoint_digest(parent_path) != parent_sha:
            raise RuntimeError("parent checkpoint changed")
        previous_validation = validation
        record["selected_sha256"] = checkpoint_digest(selected_paths[-1])
        selected_scores = record["after"] if record["status"] == "adopted" else before
        stage_validations[validation["sha256"]] = {
            "keep": evaluate(fixed_parent, validation)["metrics"],
            "selected": selected_scores["metrics"],
        }
        record["wall_s"] = time.monotonic() - started
        record["cpu_s"] = time.process_time() - cpu
        rounds.append(record)
    final = Model.load(selected_paths[-1])
    acceptance = {}
    for name, data in holdouts.items():
        baseline, selected = evaluate(fixed_parent, data), evaluate(final, data)
        acceptance[name] = {"sha256": data["sha256"], "before": baseline, "selected": selected,
                            "failures": nonregression(baseline, selected)}
    overview = {}
    for label in ("keep", "selected"):
        values = [entry[label]["macro_f1"] for entry in stage_validations.values()]
        overview[label] = {"mean_public_f1": float(np.mean(values)), "worst_public_f1": min(values)}
    return {"rounds": rounds, "final_sha256": checkpoint_digest(selected_paths[-1]),
            "public_summary": overview, "independent_acceptance": acceptance,
            "first_signal_round": next((r["round"] for r in rounds if r["proposal"]["signal"]), None),
            "first_attempt_round": next((r["round"] for r in rounds if "candidate" in r), None),
            "first_public_gate_pass_round": next((r["round"] for r in rounds
                                                 if r.get("gate", {}).get("accepted")), None),
            "first_adopted_round": next((r["round"] for r in rounds if r["status"] == "adopted"), None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="official initial public directory or a verified manifest")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proxy", choices=("cumulative", "current"))
    mode.add_argument("--manifest", action="store_true")
    parser.add_argument("--v6-parent", type=Path, help="verify the documented V6 replay checkpoint on the full public set")
    parser.add_argument("--compare-balanced", action="store_true",
                        help="also measure a same-parent class-balanced history ablation")
    args = parser.parse_args()
    if args.manifest and args.v6_parent:
        parser.error("--v6-parent requires --proxy and the official initial public directory")
    args.output.mkdir(parents=True, exist_ok=False)
    started, cpu = time.monotonic(), time.process_time()
    report = {"mode": args.proxy or "manifest", "seed": SEED, "epochs": EPOCHS,
              "learning_rate": LEARNING_RATE, "classes": CLASSES, "numpy": np.__version__,
              "policy": {"min_support": MIN_SUPPORT, "min_recent_f1_drop": CLASS_DROP, "low_recall": LOW_RECALL}}
    if args.manifest:
        parent, stages, holdouts = manifest(args.source)
        report["manifest_sha256"] = sha256(args.source.read_bytes())
    else:
        source = read_data(args.source / "train.jsonl")
        public = read_data(args.source / "validation.jsonl", source["paths"])
        parent, stages, holdouts = proxy(source, public, args.output, args.proxy)
        report.update(source_sha256=source["sha256"], public_sha256=public["sha256"])
        if args.v6_parent:
            if checkpoint_digest(args.v6_parent) != V6_PARENT_SHA:
                raise ValueError("V6 replay SHA-256 mismatch")
            report["v6_public"] = evaluate(Model.load(args.v6_parent), public)
    report.update(replay(parent, stages, holdouts, args.output, args.compare_balanced))
    report.update(wall_s=time.monotonic() - started, cpu_s=time.process_time() - cpu)
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
