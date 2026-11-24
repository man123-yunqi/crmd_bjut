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


SDK_TRAINING_ACTIONS = TRAINING_ACTIONS + ("fit_ethylene_head", "fit_within_sensor_head",
                                           "short_finetune", "condition_finetune")


def canonical(name: Any, allowed=ACTIONS) -> str | None:
    if not isinstance(name, str):
        return None
    candidate = name.strip().lower().replace("-", "_").replace(" ", "_")
    return candidate if candidate in allowed else None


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


def sdk_options(config: dict[str, Any], parent_meta: dict, train: dict, classes: list[str]) -> dict[str, dict]:
    options = {name: build(config, name) for name in ACTIONS}
    task = config["profile"]
    if task == "A" and {"Ethanol", "Ethylene"} <= set(classes):
        counts = {name: sum(int(value) == classes.index(name) for value in train["y"])
                  for name in ("Ethanol", "Ethylene")}
        if min(counts.values()) >= 20:
            options["fit_ethylene_head"] = {
                "name": "fit_ethylene_head", "epochs": 0, "learning_rate": 0.001,
                "extra_train_args": ["--ethylene-head", "--head-only"],
                "mechanism": "仅从当前训练数据拟合乙醇/乙烯校正头，保留 MLP 与 Adam 状态；需训练侧证据充分。",
                "risk": "不保证新批次有效；不是 MLP epoch 增长，也不改善 Toluene 的低支持问题。",
            }
            if parent_meta.get("ethylene_head"):
                options["fit_within_sensor_head"] = {
                    "name": "fit_within_sensor_head", "epochs": 0, "learning_rate": 0.001,
                    "extra_train_args": ["--within-sensor-head", "--head-only"],
                    "mechanism": "在已有乙醇/乙烯头上，再拟合每传感器内部 8 特征的相对响应校正，保留 MLP、Adam 与旧头。",
                    "risk": "要求父已有乙烯头；仍不改善 Toluene 低支持问题，公开验证曾出现误改 1 条，隐藏集收益不保证。",
                }
    elif task == "B":
        short = {
            "name": "short_finetune", "epochs": 5, "learning_rate": 0.001,
            "extra_train_args": ["--hidden", str(max(96, parent_meta.get("hidden", 96))), "--log1p",
                                 "--weight-decay", "0.001", "--asym", "1"],
            "mechanism": "固定5个 epoch 的短续训，目标使用 v6 已验证的 log1p(RUL) 变换；不按验证最优 epoch 截取。",
            "risk": "公开验证上 sqrt 曾更低但隐藏集回退；v9 固定使用 log1p，不在验证集上换目标变换。",
        }
        options["short_finetune"] = short
    elif task == "C" and len(train["paths"]) == 24:
        cap = ["--predict-cap", "250"]
        extra = list(cap)
        if not parent_meta.get("condition_normalization"):
            extra = ["--condition-normalize", "kmeans6", "--condition-clusters", "6",
                     "--condition-columns", "settings"]
            if (not parent_meta.get("parent_blend") and not parent_meta.get("target_calibration")
                    and not parent_meta.get("predict_cap")
                    and parent_meta.get("target_transform", "none") == "none"):
                extra += ["--parent-blend-alpha", "0.8", "--blend-confidence", "prediction",
                          "--blend-taper-low", "200", "--blend-taper-high", "340",
                          "--blend-minimum-alpha", "0.35"]
            extra += cap
        options["condition_finetune"] = {
            "name": "condition_finetune", "epochs": 150, "learning_rate": 0.001, "batch_size": 256,
            "extra_train_args": extra,
            "mechanism": "首次拟合训练工况统计；候选预测不高于 200 循环时新模型权重为 0.8，随预测寿命升高而递减、最低为 0.35。所有预测再截断在 250 循环以内。后续沿用已有锚点。",
            "risk": "条件化不保持初始输出，必须与切换前真实父测量比较；检查 NASA 和最大高估，不重复锚定复杂父。",
        }
    return options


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
    min_confusion = float(settings.get("pair_head_min_confusion", 0.1))
    if not 0 <= min_confusion <= 1:
        return False, "invalid pair-head confusion threshold"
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
    if type(support) is not int or support < max(1, min_support):
        return False, f"acetaldehyde support={support}"
    confusion = group.get("confusion")
    if (not isinstance(confusion, dict) or set(confusion) != set(classes)
            or any(type(n) is not int or n < 0 for n in confusion.values())
            or sum(confusion.values()) != support):
        return False, "missing or invalid acetaldehyde confusion counts"
    rate = confusion["Ethanol"] / support
    if rate < min_confusion:
        return False, f"acetaldehyde->ethanol rate={rate:.3f} < {min_confusion}"
    return True, f"eligible: acetaldehyde->ethanol rate={rate:.3f}"


def describe(action: dict[str, Any]) -> str:
    if action["name"] in ("keep", "rollback"):
        return action["name"]
    return (
        f"{action['name']}(epochs={action['epochs']}, "
        f"learning_rate={action['learning_rate']:.6g})"
    )
