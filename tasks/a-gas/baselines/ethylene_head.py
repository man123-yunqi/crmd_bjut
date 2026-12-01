"""Train-only relative-response correction for Ethanol versus Ethylene."""

import math

import numpy as np

try:
    from .pair_head import relative_features, standardize_features
except ImportError:
    from pair_head import relative_features, standardize_features

FORMAT_V1 = "contest.gas-ethylene-head.v1"
FORMAT = "contest.gas-ethylene-head.v2"


class InsufficientEvidence(ValueError):
    """Training-side folds do not justify enabling this correction."""


def _linear(source, labels, regularization):
    mean = source.mean(axis=0)
    scale = np.maximum(source.std(axis=0), 1e-8)
    design = np.c_[np.ones(len(source)), np.clip((source - mean) / scale, -10, 10)]
    counts = [int(np.sum(labels == 0)), int(np.sum(labels == 1))]
    weights = np.where(labels == 1, len(labels) / (2 * counts[1]), len(labels) / (2 * counts[0]))
    penalty = np.diag(np.r_[0, np.ones(128)]) * regularization
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights * (2 * labels - 1)))
    return mean, scale, coefficients


def fit_ethylene_head(x, y, classes, regularization=1.0):
    if isinstance(regularization, bool) or not isinstance(regularization, (int, float)) or not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    left, right = classes.index("Ethanol"), classes.index("Ethylene")
    y = np.asarray(y)
    if y.shape != (len(x),):
        raise ValueError("ethylene head target shape mismatch")
    selected = (y == left) | (y == right)
    labels = (y[selected] == right).astype(np.float64)
    counts = [int(np.sum(labels == 0)), int(np.sum(labels == 1))]
    if min(counts) < 20:
        raise ValueError("ethylene head needs at least 20 source rows per class")
    source = relative_features(x[selected])
    # Stratified source-only folds select a conservative margin before public validation.
    oof_score = np.empty(len(labels), dtype=np.float64)
    for fold in range(5):
        held = np.zeros(len(labels), dtype=bool)
        for target in (0, 1):
            indices = np.flatnonzero(labels == target)
            held[indices[fold::5]] = True
        fold_mean, fold_scale, fold_coef = _linear(source[~held], labels[~held], regularization)
        standardized = np.clip((source[held] - fold_mean) / fold_scale, -10, 10)
        oof_score[held] = fold_coef[0] + standardized @ fold_coef[1:]
    correct = (oof_score > 0) == (labels == 1)
    accuracy = float(correct.mean())
    if int(correct.sum()) < 20 or accuracy < .95:
        raise InsufficientEvidence(f"source-only pair accuracy {accuracy:.3f} < 0.95")
    margin = float(np.quantile(np.abs(oof_score[correct]), .10))
    mean, scale, coefficients = _linear(source, labels, regularization)
    head = {"format": FORMAT, "indices": [left, right], "regularization": float(regularization),
            "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
            "source_counts": counts, "gate_margin": margin,
            "source_fold_accuracy": accuracy, "gate_parent_top": True}
    validate_ethylene_head(head, classes)
    return head


def validate_ethylene_head(head, classes):
    if not isinstance(head, dict) or head.get("format") not in (FORMAT_V1, FORMAT):
        raise ValueError("invalid ethylene head format")
    if head.get("indices") != [classes.index("Ethanol"), classes.index("Ethylene")]:
        raise ValueError("ethylene head class schema mismatch")
    for field, size in (("mean", 128), ("scale", 128), ("coefficients", 129)):
        values = head.get(field)
        if not isinstance(values, list) or len(values) != size or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError(f"invalid ethylene head {field}")
    if any(v <= 0 for v in head["scale"]):
        raise ValueError("invalid ethylene head scale")
    value = head.get("regularization")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid ethylene head regularization")
    if head["format"] == FORMAT:
        margin = head.get("gate_margin")
        accuracy = head.get("source_fold_accuracy")
        if (isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin)
                or margin < 0 or isinstance(accuracy, bool) or not isinstance(accuracy, (int, float))
                or not .95 <= accuracy <= 1 or head.get("gate_parent_top") is not True):
            raise ValueError("invalid ethylene head gate evidence")


def apply_ethylene_head(head, classes, x, probabilities, *, features=None):
    validate_ethylene_head(head, classes)
    left, right = head["indices"]
    features = relative_features(x) if features is None else features
    mean, scale, coefficients = (np.asarray(head[key]) for key in ("mean", "scale", "coefficients"))
    score = coefficients[0] + standardize_features(features, mean, scale) @ coefficients[1:]
    active = np.ones(len(score), dtype=bool) if head["format"] == FORMAT_V1 else (
        np.isin(probabilities.argmax(axis=1), (left, right)) & (np.abs(score) >= head["gate_margin"]))
    result = probabilities.copy()
    mass = result[:, left] + result[:, right]
    result[active, left] = mass[active] * (score[active] <= 0)
    result[active, right] = mass[active] * (score[active] > 0)
    return result
