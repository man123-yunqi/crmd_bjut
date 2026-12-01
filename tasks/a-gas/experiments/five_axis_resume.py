"""Evaluate one fixed anchored update against short retraining on task A."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
import time

import controlled_resume as run
from a_evaluation import classification_metrics, evaluate_once
from acetaldehyde_gain_head import AcetaldehydeGainHead, InsufficientEvidence, fit_head, load_head, save_head
from contest_scoring import clip, recovery, stability, stage_gain
from gas_drift_diagnostics import diagnose
from toluene_guard import TolueneGuard, load_guard, save_guard

ANCHOR_UPDATE_FRACTION = 0.5
RETENTION_TARGET = 0.95
ENVELOPE_CHOICES = {"gain_pair_envelope": 1, "gain_pair_two_centroids": 2}
GAIN_CHOICES = ("gain_pair", "gain_pair_both", "gain_pair_consensus", *ENVELOPE_CHOICES)
EARLY_GAIN_CHOICE = "gain_pair_early"
RIVAL_GAIN_CHOICE = "gain_pair_rival"
EARLY_CHOICES = (EARLY_GAIN_CHOICE, RIVAL_GAIN_CHOICE)


def fit(parent, training, choice, refit_pair):
    model = deepcopy(parent)
    model.meta["learning_rate"] = run.LEARNING_RATE
    wall, cpu = time.perf_counter(), time.process_time()
    if refit_pair:
        model.meta["pair_head"] = run.fit_pair_head(training["x"], training["y"], run.CLASSES)
    model.fit(training["x"], training["y"], run.EPOCHS)
    if choice in ("anchored", "guarded"):
        # Use the same fit and retain half the learned update in parameter space.
        # Blend the optimizer moments as well so their scale tracks the update.
        for key in model.params:
            for fitted, original in ((model.params, parent.params),
                                     (model.first, parent.first), (model.second, parent.second)):
                fitted[key] = original[key] + ANCHOR_UPDATE_FRACTION * (fitted[key] - original[key])
    return model, {"wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu}


def auditable_metrics(model, data, cache, identity, predict):
    if cache is None:
        return evaluate_once(model, data)
    key = identity, data["sha256"]
    if key not in cache:
        probabilities = predict(model, data)
        cache[key] = classification_metrics(model.meta["classes"], data["y"], probabilities.argmax(axis=1))
    return cache[key]


def fit_candidate(parent, initial, initial_path, training, before, choice, dest, *, initial_round=False):
    if choice in GAIN_CHOICES or choice in EARLY_CHOICES:
        wall, cpu = time.perf_counter(), time.process_time()
        early = choice in EARLY_CHOICES
        head = fit_head(training["x"], training["y"], run.CLASSES, bidirectional=choice != "gain_pair",
                        consensus=choice not in ("gain_pair", "gain_pair_both") and not (early and initial_round),
                        envelope_centroids=2 if early else ENVELOPE_CHOICES.get(choice, 0),
                        extend_support=early, confirm_rivals=choice == RIVAL_GAIN_CHOICE)
        timing = {"wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu}
        artifact = dest.with_suffix(".json")
        save_head(artifact, initial_path, head)
        loaded, digest = load_head(artifact)
        return AcetaldehydeGainHead(initial, head), loaded, artifact, digest, timing
    refit, _ = run.actions.pair_head_allowed(run.CONFIG, before, training, run.CLASSES)
    core = parent.core if isinstance(parent, TolueneGuard) else parent
    candidate, timing = fit(core, training, choice, refit)
    candidate.save(dest)
    if choice == "guarded":
        artifact = dest.with_suffix(".json")
        save_guard(artifact, dest, initial_path)
        loaded, digest = load_guard(artifact)
        return TolueneGuard(candidate, initial), loaded, artifact, digest, timing
    return candidate, run.Model.load(dest), dest, run.checkpoint_digest(dest), timing


def replay(initial_path, scheduled, output, choice, *, anchors, drift_starts, cache_enabled,
           audit_rejected_history=False):
    wall, cpu = time.perf_counter(), time.process_time()
    initial_sha = run.checkpoint_digest(initial_path)
    initial = run.Model.load(initial_path)
    parent_path, parent, parent_sha = initial_path, initial, initial_sha
    seen, stage_models, static, activities = set(), {}, {}, []
    cache = {} if cache_enabled else None
    core_probabilities = {}

    def predict(model, data):
        # Every gain candidate in this replay is saved against initial_path.
        # Its loader verifies the checkpoint digest before it may be selected.
        if cache is None or (model is not initial and not isinstance(model, AcetaldehydeGainHead)):
            return model.predict(data["x"])
        key = data["sha256"]
        if key not in core_probabilities:
            probabilities = initial.predict(data["x"])
            probabilities.flags.writeable = False
            core_probabilities[key] = probabilities
        scores = core_probabilities[key]
        return scores if model is initial else model.apply(data["x"], scores)

    previous_data = None
    for index, (stage, raw, current, budget) in enumerate(scheduled, 1):
        unique, fresh = run.unique_rows(raw, seen)
        before = auditable_metrics(parent, current, cache, parent_sha, predict)
        static[stage] = auditable_metrics(initial, current, cache, initial_sha, predict)
        same_parent_previous = (auditable_metrics(parent, previous_data, cache, parent_sha, predict)
                                if previous_data is not None else None)
        signal = run.trigger(before, same_parent_previous, len(fresh), budget)
        if choice in EARLY_CHOICES and index == 1 and budget and len(fresh) >= run.MIN_SUPPORT:
            if any(item["class"] in ("class:Ethanol", "class:Acetaldehyde") for item in signal["weak"]):
                signal = {**signal, "signal": True, "action": "retrain", "reason": "initial_supported_pair_error"}
        selected = before
        row = {"round": index, "stage": stage, "train_sha256": raw["sha256"],
               "validation_sha256": current["sha256"], "parent_sha256": parent_sha,
               "new_rows": len(fresh), "signal": signal, "before": before, "decision": "keep"}
        attempt = None
        if choice != "static" and signal["action"] == "retrain":
            training = run.select(raw, unique)
            try:
                attempt = fit_candidate(parent, initial, initial_path, training, before,
                                        choice, output / f"{choice}-{index:02}.npz", initial_round=index == 1)
            except InsufficientEvidence as exc:
                row["blocked"] = str(exc)
        if attempt is not None:
            candidate, loaded, dest, digest, timing = attempt
            candidate_probabilities = predict(candidate, current)
            defer_reload_check = choice == RIVAL_GAIN_CHOICE and not audit_rejected_history
            if not defer_reload_check and not run.np.array_equal(loaded.predict(current["x"]), candidate_probabilities):
                raise RuntimeError("Candidate predictions changed after reload")
            after = classification_metrics(loaded.meta["classes"], current["y"], candidate_probabilities.argmax(axis=1))
            if cache is not None:
                cache[digest, current["sha256"]] = after
            gate = run.gates.compare(run.CONFIG, before, {**after, "training_seconds": timing["wall_s"]})
            failures = run.nonregression(before, after)
            old = {}
            passes_current = gate["accepted"] and not failures
            if choice != RIVAL_GAIN_CHOICE or passes_current or audit_rejected_history:
                for prior_stage, (data, at_stage) in stage_models.items():
                    if prior_stage == stage:
                        continue
                    old_f1 = at_stage["metrics"]["macro_f1"]
                    actual = auditable_metrics(loaded, data, cache, digest, predict)
                    rate = actual["metrics"]["macro_f1"] / old_f1 if old_f1 else 1.0
                    old[prior_stage] = {"retention": rate, "metrics": actual}
            else:
                row["historical_check"] = "skipped_after_current_rejection"
            passes_history = all(item["retention"] >= RETENTION_TARGET for item in old.values())
            row.update(candidate_file=dest.name, candidate_sha256=digest, candidate=after, original_gate=gate,
                       nonregression_failures=failures, historical=old, training=timing, decision="reject")
            if choice in GAIN_CHOICES or choice in EARLY_CHOICES:
                row["calibration"] = {key: item for key, item in loaded.head.items()
                                      if key not in ("state", "confirmations", "support_envelope", "rival_head")}
                if "rival_head" in loaded.head:
                    row["calibration"]["confirms_acetone_and_ammonia"] = True
            if passes_current and passes_history:
                if defer_reload_check and not run.np.array_equal(loaded.predict(current["x"]), candidate_probabilities):
                    raise RuntimeError("Candidate predictions changed after reload")
                parent_path, parent, parent_sha = dest, loaded, digest
                selected = after
                row["decision"] = "adopt"
            if choice == RIVAL_GAIN_CHOICE:
                row["reload_predictions_verified"] = not defer_reload_check or row["decision"] == "adopt"
        stage_models[stage] = current, selected
        previous_data = current
        row["selected"] = selected
        row["selected_sha256"] = parent_sha
        activities.append(row)
    if run.checkpoint_digest(initial_path) != initial_sha:
        raise RuntimeError("Initial checkpoint changed")
    measured = {stage: scores["metrics"]["macro_f1"] for stage, (_, scores) in stage_models.items()}
    historical = {stage: {"at_stage": measured[stage],
                          "final": auditable_metrics(parent, data, cache, parent_sha, predict)["metrics"]["macro_f1"]}
                  for stage, (data, _) in list(stage_models.items())[:-1]}
    if anchors is None:
        # Explicit proxy only: ideal F1=1 and the task's fixed starting model on each cohort.
        anchors = {stage: {"baseline": data["metrics"]["macro_f1"], "reference": 1.0}
                   for stage, data in static.items()}
    if set(anchors) != set(measured):
        raise ValueError("Baseline and reference must cover the scheduled stage IDs")
    gains = {stage: stage_gain("A", value, **anchors[stage]) for stage, value in measured.items()}
    recovery_detail = recovery("A", measured, drift_starts)
    stability_detail = stability("A", historical)
    time_cpu = time.process_time() - cpu
    resource_cost = time_cpu / 3600
    average, worst = mean(gains.values()), min(gains.values())
    return {"rounds": activities, "stage_f1": measured, "stage_gains": gains,
            "mean_gain": average, "minimum_gain": worst,
            "a_drift_contribution": 5 * clip(average), "a_worst_stage_contribution": (5 / 3) * clip(worst),
            "worst_public_f1": min(measured.values()),
            "recovery": recovery_detail, "validation_history_stability": stability_detail,
            "cpu_seconds": time_cpu, "wall_seconds": time.perf_counter() - wall,
            "proxy_cpu_cost": resource_cost,
            "proxy_gain_per_cpu_cost": max(0, average) / resource_cost if resource_cost else None,
            "final_file": parent_path.name, "final_sha256": parent_sha}, parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="starter public directory, or a stage manifest with --manifest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--protect-toluene", action="store_true", help="test one additional guarded update track")
    parser.add_argument("--gain-pair", action="store_true", help="test gain-invariant pair corrections")
    parser.add_argument("--early-gain-pair", action="store_true",
                        help="compare the two-centroid baseline with a small-sample correction from the first stage")
    parser.add_argument("--rival-gain-pair", action="store_true",
                        help="compare early calibration with extra acetone and ammonia evidence")
    parser.add_argument("--audit-rejected-history", action="store_true",
                        help="also audit historical windows and reloaded predictions for rejected rival candidates")
    parser.add_argument("--no-evaluation-cache", action="store_true", help="measure direct reevaluation")
    parser.add_argument("--diagnostic-archive", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.manifest:
        if args.diagnostic_archive:
            parser.error("archive diagnostic requires the starter public directory")
        spec = json.loads(args.source.read_text(encoding="utf-8"))
        initial, rounds, holdouts = run.manifest(args.source)
        stage_ids = [row["stage"] for row in spec["rounds"]]
        provenance = {"manifest_sha256": run.sha256(args.source.read_bytes())}
        anchors, drift_starts = spec["stage_anchors"], spec["drift_starts"]
        data_source = "authorized_local_validation"
    else:
        source = run.read_data(args.source / "train.jsonl")
        public = run.read_data(args.source / "validation.jsonl", source["paths"])
        initial, rounds, holdouts = run.proxy(source, public, args.output, "cumulative")
        cohort_names = {digest: f"proxy-{i}" for i, digest in enumerate(
            dict.fromkeys(validation["sha256"] for _, validation, _ in rounds), 1)}
        stage_ids = [cohort_names[validation["sha256"]] for _, validation, _ in rounds]
        anchors, drift_starts = None, list(cohort_names.values())[1:]
        provenance = {"source_sha256": source["sha256"], "public_sha256": public["sha256"]}
        data_source = "starter_proxy_without_v12_stage_snapshots"
    if len(set(stage_ids)) < 2 or any(
            stage in stage_ids[:i] and stage != stage_ids[i - 1] for i, stage in enumerate(stage_ids) if i):
        raise ValueError("Use at least two chronologically contiguous stages")
    fit_rows = {row.tobytes() for train, _, _ in rounds for row in run.feature_rows(train)}
    validation_rows = {row.tobytes() for _, valid, _ in rounds for row in run.feature_rows(valid)}
    holdout_rows = {row.tobytes() for data in holdouts.values() for row in run.feature_rows(data)}
    if fit_rows & (validation_rows | holdout_rows) or validation_rows & holdout_rows:
        raise ValueError("Training, validation and holdout rows must be disjoint")
    scheduled = [(stage, *row) for stage, row in zip(stage_ids, rounds)]
    tracks, final = {}, {}
    choices = ["static", "full", "anchored"]
    if args.protect_toluene:
        choices.append("guarded")
    if args.gain_pair:
        choices.extend(GAIN_CHOICES)
    if args.early_gain_pair or args.rival_gain_pair:
        if not args.gain_pair:
            choices.append("gain_pair_two_centroids")
        choices.append(EARLY_GAIN_CHOICE)
    if args.rival_gain_pair:
        choices.append(RIVAL_GAIN_CHOICE)
    for choice in choices:
        tracks[choice], final[choice] = replay(initial, scheduled, args.output, choice,
                                             anchors=anchors, drift_starts=drift_starts,
                                             cache_enabled=not args.no_evaluation_cache,
                                             audit_rejected_history=args.audit_rejected_history)
        tracks[choice]["holdout"] = {name: evaluate_once(final[choice], data) for name, data in holdouts.items()}
    for choice in choices[1:]:
        track = tracks[choice]
        track["holdout_failures_vs_static"] = {
            name: run.nonregression(tracks["static"]["holdout"][name], value)
            for name, value in track["holdout"].items()
        }
    results = {"status": data_source, "classes": run.CLASSES, "seed": run.SEED, **provenance,
               "parent_sha256": run.checkpoint_digest(initial), "anchor_fraction": ANCHOR_UPDATE_FRACTION,
               "drift_start_stages": drift_starts, "evaluation_cache": not args.no_evaluation_cache,
               "tracks": tracks}
    if args.diagnostic_archive:
        results["external_diagnostics"] = diagnose(args.diagnostic_archive, source, public, final)
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
