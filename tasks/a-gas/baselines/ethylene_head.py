"""Train-only relative-response correction for Ethanol versus Ethylene."""

import math

import numpy as np

try:
    from .pair_head import relative_features
except ImportError:
    from pair_head import relative_features

FORMAT = "contest.gas-ethylene-head.v1"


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
    mean = source.mean(axis=0)
    scale = np.maximum(source.std(axis=0), 1e-8)
    design = np.c_[np.ones(len(source)), np.clip((source - mean) / scale, -10, 10)]
    weights = np.where(labels == 1, len(labels) / (2 * counts[1]), len(labels) / (2 * counts[0]))
    penalty = np.diag(np.r_[0, np.ones(128)]) * regularization
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights * (2 * labels - 1)))
    head = {"format": FORMAT, "indices": [left, right], "regularization": float(regularization),
            "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
            "source_counts": counts}
    validate_ethylene_head(head, classes)
    return head


def validate_ethylene_head(head, classes):
    if not isinstance(head, dict) or head.get("format") != FORMAT:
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


def apply_ethylene_head(head, classes, x, probabilities):
    validate_ethylene_head(head, classes)
    left, right = head["indices"]
    features = relative_features(x)
    mean, scale, coefficients = (np.asarray(head[key]) for key in ("mean", "scale", "coefficients"))
    score = coefficients[0] + np.clip((features - mean) / scale, -10, 10) @ coefficients[1:]
    result = probabilities.copy()
    mass = result[:, left] + result[:, right]
    result[:, left] = mass * (score <= 0)
    result[:, right] = mass * (score > 0)
    return result
