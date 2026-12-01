"""Task A's proposed short-retrain signal and an offline action-priority fixture."""

from math import isfinite

RECALL_FLOOR = 0.50


def retention_losses(before, after):
    """List measurable losses on one matched validation snapshot."""
    losses = [key for key in ("accuracy", "macro_f1")
              if after["metrics"][key] < before["metrics"][key]]
    for name, old in before["groups"].items():
        new = after["groups"][name]
        for key in ("macro_f1", "recall"):
            if new[key] < old[key]:
                losses.append(f"{name}.{key}")
    return losses


def unit_rate(value):
    return type(value) in (int, float) and isfinite(value) and 0 <= value <= 1


def supported(group, minimum):
    return type(group.get("support")) is int and group["support"] >= minimum


def assess(before, same_parent_previous, *, new_rows, min_support=20, min_drop=0.10,
           input_drift=None):
    """Require new training content and observed class error. Drift is diagnostic."""
    previous = same_parent_previous.get("groups", {})
    weak = {}
    for name, group in before.get("groups", {}).items():
        if not name.startswith("class:") or not supported(group, min_support):
            continue
        recall = group.get("recall")
        if not unit_rate(recall):
            continue
        old = previous.get(name, {})
        prior_recall = old.get("recall")
        drop = prior_recall - recall if supported(old, min_support) and unit_rate(prior_recall) else None
        if recall < RECALL_FLOOR or (drop is not None and drop >= min_drop - 1e-12):
            weak[name] = {"support": group["support"], "recall": recall, "same_parent_recall_drop": drop}
    reason = ("first_snapshot" if new_rows is None else
              "no_new_training_rows" if new_rows == 0 else
              "supported_class_error" if weak else "no_supported_class_error")
    return {"triggered": reason == "supported_class_error", "reason": reason,
            "new_rows": new_rows, "weak_classes": weak, "input_drift": input_drift}


def resolve_action(recommended, options, parent_meta, before, signal, *, enabled,
                   budget_available, rejected_actions, head_min_f1=0.85):
    """Replay the original A priority, with only the supported trigger as a change."""
    requested = enabled and signal["triggered"]
    if not budget_available:
        return "keep", "budget"
    if requested:
        short = options.get("retrain")
        if not short or short["epochs"] != 3:
            return "keep", "short_retrain_unavailable"
        action = "retrain"
    else:
        action = recommended
        score = before.get("metrics", {}).get("macro_f1")
        if (action in ("retrain", "retrain_lower_lr", "retrain_more_epochs")
                and not parent_meta.get("ethylene_head") and "fit_ethylene_head" in options
                and unit_rate(score) and score >= head_min_f1):
            action = "fit_ethylene_head"
    if action in rejected_actions:
        return "keep", "already_rejected"
    return action, "controlled_trigger" if requested else "original_priority"
