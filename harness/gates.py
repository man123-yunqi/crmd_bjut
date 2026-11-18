"""Evaluation gates: a candidate may only be promoted when it is measurably
better, does not break the worst group, and stays within the compute budget."""

from __future__ import annotations

import math
from typing import Any

EPS = 1e-9


def _primary(metrics: dict[str, Any], metric: str) -> float | None:
    value = metrics.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def compare(config: dict[str, Any], before: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    gates = config["gates"]
    metric = gates.get("metric", "macro_f1")
    direction = gates.get("direction", "higher")
    min_delta = float(gates.get("min_delta", 0.0))
    max_group_delta = float(gates.get("max_group_delta", 0.02))

    before_value = _primary(before.get("metrics", {}), metric)
    candidate_value = _primary(candidate.get("metrics", {}), metric)
    reasons: list[str] = []

    if before_value is None or candidate_value is None:
        return {
            "accepted": False,
            "metric": metric,
            "direction": direction,
            "before": before_value,
            "candidate": candidate_value,
            "reasons": [f"primary metric {metric} missing"],
            "groups_ok": False,
        }

    if direction == "higher":
        delta = candidate_value - before_value
        improvement = delta
        metric_ok = improvement >= min_delta
        if not metric_ok:
            reasons.append(
                f"{metric} delta {delta:+.4f} < required {min_delta:+.4f}"
            )
    else:
        denominator = max(abs(before_value), EPS)
        improvement = (before_value - candidate_value) / denominator
        metric_ok = improvement >= min_delta
        if not metric_ok:
            reasons.append(
                f"{metric} relative improvement {improvement:+.2%} < required {min_delta:+.2%}"
            )

    before_groups = before.get("groups", {}) or {}
    candidate_groups = candidate.get("groups", {}) or {}
    min_support = int(gates.get("min_group_support", 20))
    group_deltas: dict[str, float] = {}
    skipped_groups: list[str] = []
    worst_group: str | None = None
    worst_delta = 0.0
    groups_ok = True

    for name, old in before_groups.items():
        new = candidate_groups.get(name)
        if not new:
            continue
        support = old.get("support")
        if isinstance(support, (int, float)) and support < min_support:
            skipped_groups.append(f"{name} (support={int(support)})")
            continue
        old_value = old.get(metric, old.get("rmse", old.get("macro_f1")))
        new_value = new.get(metric, new.get("rmse", new.get("macro_f1")))
        if not isinstance(old_value, (int, float)) or not isinstance(new_value, (int, float)):
            continue
        if direction == "higher":
            delta = float(new_value) - float(old_value)
            group_deltas[name] = delta
            if delta < worst_delta or worst_group is None:
                worst_group, worst_delta = name, delta
            if delta < -max_group_delta:
                groups_ok = False
        else:
            relative = (float(new_value) - float(old_value)) / max(abs(float(old_value)), EPS)
            group_deltas[name] = relative
            if relative > worst_delta or worst_group is None:
                worst_group, worst_delta = name, relative
            if relative > max_group_delta:
                groups_ok = False

    if not groups_ok:
        reasons.append(
            f"worst group {worst_group} changed by {worst_delta:+.4f}, "
            f"limit {max_group_delta:+.4f}"
        )

    train_seconds = candidate.get("training_seconds")
    budget = float(gates.get("max_train_seconds", 900))
    resource_ok = True
    if isinstance(train_seconds, (int, float)) and float(train_seconds) > budget:
        resource_ok = False
        reasons.append(f"training took {train_seconds:.1f}s > budget {budget:.1f}s")

    accepted = bool(metric_ok and groups_ok and resource_ok)
    if accepted and not reasons:
        reasons.append("primary metric improved and worst group stayed within limits")

    return {
        "accepted": accepted,
        "metric": metric,
        "direction": direction,
        "before": before_value,
        "candidate": candidate_value,
        "improvement": improvement,
        "delta": candidate_value - before_value,
        "metric_ok": metric_ok,
        "groups_ok": groups_ok,
        "resource_ok": resource_ok,
        "group_deltas": group_deltas,
        "skipped_groups": skipped_groups,
        "min_group_support": min_support,
        "worst_group": worst_group,
        "reasons": reasons,
    }
