"""Whitelisted actions.  The LLM may suggest, but never invent, an action."""

from __future__ import annotations

from typing import Any

from .config import profile_config

ACTIONS = (
    "keep",
    "retrain",
    "retrain_lower_lr",
    "retrain_more_epochs",
    "rollback",
)

TRAINING_ACTIONS = ("retrain", "retrain_lower_lr", "retrain_more_epochs")


def canonical(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    candidate = name.strip().lower().replace("-", "_").replace(" ", "_")
    return candidate if candidate in ACTIONS else None


def build(config: dict[str, Any], name: str) -> dict[str, Any]:
    canonical_name = canonical(name)
    if canonical_name is None:
        raise ValueError(f"action outside whitelist: {name!r}")

    settings = config.get("actions") or {}
    override_lr = settings.get("learning_rate")
    base_lr = float(
        override_lr if override_lr is not None else profile_config(config).get("learning_rate", 0.001)
    )

    if canonical_name == "keep":
        return {"name": "keep"}
    if canonical_name == "rollback":
        return {"name": "rollback"}
    if canonical_name == "retrain_lower_lr":
        return {
            "name": canonical_name,
            "epochs": int(settings.get("retrain_epochs", 3)),
            "learning_rate": base_lr * float(settings.get("lower_lr_factor", 0.5)),
        }
    if canonical_name == "retrain_more_epochs":
        return {
            "name": canonical_name,
            "epochs": int(settings.get("more_epochs", 6)),
            "learning_rate": base_lr,
        }
    return {
        "name": "retrain",
        "epochs": int(settings.get("retrain_epochs", 3)),
        "learning_rate": base_lr,
    }


def pair_head_allowed(
    config: dict[str, Any],
    before: dict[str, Any],
    train_dataset: dict[str, Any],
    classes: list[str],
) -> tuple[bool, str]:
    """Conservative enable rule proposed by the task A owner."""
    if config.get("profile") != "A":
        return True, "not task A"
    settings = config.get("actions") or {}
    min_train = int(settings.get("pair_head_min_train", 20))
    min_support = int(settings.get("pair_head_min_support", 20))
    max_recall = float(settings.get("pair_head_max_recall", 0.9))
    if "Ethanol" not in classes or "Acetaldehyde" not in classes:
        return False, "unexpected class list"

    counts: dict[str, int] = {}
    for value in train_dataset["y"]:
        name = classes[int(value)]
        counts[name] = counts.get(name, 0) + 1
    if counts.get("Ethanol", 0) < min_train or counts.get("Acetaldehyde", 0) < min_train:
        return False, (
            f"train counts ethanol={counts.get('Ethanol', 0)}, "
            f"acetaldehyde={counts.get('Acetaldehyde', 0)}"
        )

    group = (before.get("groups") or {}).get("class:Acetaldehyde")
    if not group:
        return False, "no acetaldehyde group"
    support = group.get("support")
    if not isinstance(support, (int, float)) or support < min_support:
        return False, f"acetaldehyde support={support}"
    recall = group.get("recall")
    if not isinstance(recall, (int, float)):
        return False, "no acetaldehyde recall"
    if float(recall) >= max_recall:
        return False, f"acetaldehyde recall={float(recall):.3f} >= {max_recall}"
    return True, "eligible"


def describe(action: dict[str, Any]) -> str:
    if action["name"] in ("keep", "rollback"):
        return action["name"]
    return (
        f"{action['name']}(epochs={action['epochs']}, "
        f"learning_rate={action['learning_rate']:.6g})"
    )
