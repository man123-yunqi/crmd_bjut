"""Whitelisted actions.  The LLM may suggest, but never invent, an action."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import profile_config

ACTIONS = (
    "keep",
    "retrain",
    "retrain_lower_lr",
    "retrain_more_epochs",
    "rollback",
)

TRAINING_ACTIONS = ("retrain", "retrain_lower_lr", "retrain_more_epochs")


SDK_TRAINING_ACTIONS = TRAINING_ACTIONS + ("fit_ethylene_head", "fit_within_sensor_head", "fit_sensor_gain_head",
                                           "fit_six_class_head",
                                           "short_finetune", "weighted_short_finetune", "spectral_finetune",
                                           "condition_finetune")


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
    if task == "A" and len(classes) == 6 and train.get("paths") == [
        f'[["key","features"],["index",{index}]]' for index in range(128)
    ]:
        counts = np.bincount(np.asarray(train["y"], dtype=int), minlength=len(classes))
        if counts.min() >= 20:
            options["fit_six_class_head"] = {
                "name": "fit_six_class_head", "epochs": 0,
                "learning_rate": float(parent_meta.get("learning_rate", 0.001)),
                "extra_train_args": ["--six-class-head", "--head-only"],
                "mechanism": "用有符号对数和传感器内相对响应拟合六类判别头。需每类 20 条训练样本和五折逐类召回达标，保留父网络和原校正头。",
                "risk": "作为全类别的备选校正，须用本轮验证检查增益。公开甲苯样本少，跨阶段收益仍需实测。",
            }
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
            if "Acetaldehyde" in classes and len(train.get("paths", [])) == 128:
                acetaldehyde = classes.index("Acetaldehyde")
                if sum(int(value) == acetaldehyde for value in train["y"]) >= 20:
                    extra = ["--sensor-gain-head", "--head-only"]
                    if not parent_meta.get("ethylene_head"):
                        extra.append("--ethylene-head")
                    if not parent_meta.get("pair_head"):
                        extra.append("--pair-head")
                    options["fit_sensor_gain_head"] = {
                        "name": "fit_sensor_gain_head", "epochs": 0, "learning_rate": 0.001,
                        "extra_train_args": extra,
                        "mechanism": "用传感器内和传感器间的相对响应，加上训练侧增益扰动，修正乙醇、乙烯与乙醛的混淆。保留 MLP 与 Adam。",
                        "risk": "只改动这三类之间的高置信预测；真实阶段漂移与增益模拟可能不同，需通过本轮门禁。",
                    }
    elif task == "B":
        short = {
            "name": "short_finetune", "epochs": 5, "learning_rate": 0.001,
            "extra_train_args": ["--hidden", str(max(96, parent_meta.get("hidden", 96))), "--log1p",
                                 "--weight-decay", "0.001", "--asym", "1"],
            "mechanism": "固定5个 epoch 的短续训，不按验证最优 epoch 截取。",
            "risk": "历史公开实验的 low 组恶化接近5%边界，必须在本轮父与授权验证数据上重测。",
        }
        options["short_finetune"] = short
        targets = train.get("y", [])
        min_support = max(1, int(config.get("gates", {}).get("min_group_support", 20)))
        if (parent_meta.get("target_transform", "identity") == "identity"
                and len(train.get("paths", [])) == 34 and len(targets) >= 3 * min_support):
            boundaries = np.quantile(targets, [1 / 3, 2 / 3])
            groups = np.searchsorted(boundaries, targets, side="left")
            if np.bincount(groups, minlength=3).min() >= min_support:
                options["weighted_short_finetune"] = {
                    **short,
                    "name": "weighted_short_finetune",
                    "extra_train_args": [*short["extra_train_args"], "--rul-bucket-weights", "1", "1.5", "1"],
                    "mechanism": "从当前训练 RUL 三等分，为中寿命组赋予 1.5 倍相对权重，固定续训 5 轮。",
                    "risk": "仅用于未做 log1p 的 34 特征父模型。短寿命组仍可能退化，需按本轮父与验证数据重测。",
                }
                options["spectral_finetune"] = {
                    **options["weighted_short_finetune"],
                    "name": "spectral_finetune",
                    "extra_train_args": [*options["weighted_short_finetune"]["extra_train_args"], "--spectral-residual"],
                    "mechanism": "加权短续训后，用本轮训练数据的水平和垂直振动特征拟合残差，单条调整最多 35 分钟。",
                    "risk": "留轴承验证中各组收益不同，采用前核对整体 RMSE 与有足够支持的寿命组。",
                }
    elif task == "C" and len(train["paths"]) == 24:
        extra = []
        if not parent_meta.get("condition_normalization"):
            extra = ["--condition-normalize", "kmeans6", "--condition-clusters", "6",
                     "--condition-columns", "settings"]
            if (not parent_meta.get("parent_blend") and not parent_meta.get("target_calibration")
                    and not parent_meta.get("predict_cap")
                    and parent_meta.get("target_transform", "none") == "none"):
                extra += ["--parent-blend-alpha", "0.8", "--blend-confidence", "prediction",
                          "--blend-taper-low", "200", "--blend-taper-high", "340",
                          "--blend-minimum-alpha", "0.35"]
        options["condition_finetune"] = {
            "name": "condition_finetune", "epochs": 150, "learning_rate": 0.001, "batch_size": 256,
            "extra_train_args": extra,
            "mechanism": "首次拟合训练工况统计。候选预测不高于 200 循环时新模型权重为 0.8，随预测寿命升高而递减、最低为 0.35。后续沿用已有锚点。",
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
