"""Compute the supplied enterprise drift and efficiency formulas from verified inputs."""

import argparse
import json
from math import floor, fsum, isfinite
from pathlib import Path
from statistics import mean

TASKS = ("A", "B", "C")
ZERO_TOLERANCE = 1e-12
RESOURCE_UNITS = {"cpu_core_seconds": 3600, "gpu_seconds": 3600,
                  "settled_tokens": 1_000_000, "released_labels": 1000}


def number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return value


def stage_gain(task, measured, baseline, reference):
    measured, baseline, reference = map(number, (measured, baseline, reference))
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    direction = 1 if task == "A" else -1
    improvement_range = (reference - baseline) * direction
    if improvement_range <= 0:
        raise ValueError(f"{task}: reference must improve on the same-stage baseline")
    return ((measured - baseline) * direction) / improvement_range


def efficiency_rank(efficiency, other_team_best):
    """Each entry is the best efficiency of one other team in the frozen cohort."""
    others = [number(value) for value in other_team_best]
    if any(value < 0 for value in others):
        raise ValueError("Efficiencies must be nonnegative")
    above = sum(value > efficiency for value in others)
    tied = sum(value == efficiency for value in others)
    rank = 1 + above + tied / 2
    entrants = 1 + len(others)
    points = (0 if efficiency <= 0 else 5 if entrants == 1 else
              max(1, 5 - floor(5 * (rank - 1) / (entrants - 1))))
    return {"rank": rank, "teams": entrants, "points": points}


def score(stages, resources=None, other_team_best=None):
    if set(stages) != set(TASKS):
        raise ValueError("Supply each of A, B, and C")
    by_task = {}
    for task in TASKS:
        if not stages[task]:
            raise ValueError(f"Missing stages for {task}")
        gains = {stage: stage_gain(task, **values) for stage, values in stages[task].items()}
        raw = mean(gains.values())
        by_task[task] = {"stage_gains": gains, "mean_gain": raw, "clipped_mean": min(1, max(0, raw)),
                         "worst_stage_gain": min(gains.values())}
    gain = mean(result["mean_gain"] for result in by_task.values())
    if abs(gain) <= ZERO_TOLERANCE:
        gain = 0.0
    out = {"tasks": by_task,
           "drift_points": 5 * fsum(result["clipped_mean"] for result in by_task.values()),
           "team_mean_gain": gain, "cost": None, "efficiency": None,
           "resource_points": 0 if gain <= 0 else None}
    if resources is not None:
        raw = {key: number(resources[key]) for key in RESOURCE_UNITS}
        if any(value < 0 for value in raw.values()):
            raise ValueError("Resources must be nonnegative")
        cost = fsum(raw[key] / scale for key, scale in RESOURCE_UNITS.items())
        if cost == 0 and gain > 0:
            raise ValueError("A positive gain requires a positive measured cost")
        out.update(cost=cost, efficiency=gain / cost if gain > 0 else 0.0)
        if other_team_best is not None:
            ranking = efficiency_rank(out["efficiency"], other_team_best)
            out.update(ranking=ranking, resource_points=ranking["points"])
    return out


def compare_replays(report):
    """Check raw stage dominance when stage references are unavailable."""
    original = report["original"]["rounds"]
    comparisons = {}
    for name in ("controlled", "protected"):
        if name not in report:
            continue
        candidate = report[name]["rounds"]
        keys = ("round", "stage", "train_sha256", "validation_sha256")
        if len(original) != len(candidate) or any(
                any(old[key] != new[key] for key in keys) for old, new in zip(original, candidate)):
            raise ValueError(f"Mismatched snapshot schedule for {name}")
        stages = {old["stage"]: {
            "original": old["selected"]["metrics"]["macro_f1"],
            "candidate": new["selected"]["metrics"]["macro_f1"],
        } for old, new in zip(original, candidate)}
        losses = {}
        for old, new in zip(original, candidate):
            before, after = old["selected"], new["selected"]
            old_groups, new_groups = before["groups"], after["groups"]
            weak = [label for label, group in old_groups.items() if
                    any(new_groups[label][metric] < group[metric] for metric in ("recall", "macro_f1"))]
            overall = [metric for metric in ("accuracy", "macro_f1")
                       if after["metrics"][metric] < before["metrics"][metric]]
            if weak or overall:
                losses[old["round"]] = {"groups": weak, "overall": overall}
        comparisons[name] = {
            "stage_end_f1": stages,
            "stage_end_f1_non_decreasing": all(row["candidate"] >= row["original"] for row in stages.values()),
            "has_strict_stage_improvement": any(row["candidate"] > row["original"] for row in stages.values()),
            "round_regressions": losses,
            "offline_cpu_delta": report[name]["summary"]["cpu_s"] - report["original"]["summary"]["cpu_s"],
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--replay", action="store_true", help="check paired task A replay evidence")
    args = parser.parse_args()
    spec = json.loads(args.inputs.read_text(encoding="utf-8"))
    result = (compare_replays(spec) if args.replay else
              score(spec["stages"], spec.get("resources"), spec.get("other_team_best")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
