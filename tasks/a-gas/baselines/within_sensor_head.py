"""Optional source-only second correction for the Ethanol/Ethylene pair.

This complements the existing cross-sensor relative response: each row's eight
features are scaled within each of its 16 sensors. No other row is consulted at
prediction time.
"""

import math

import numpy as np


FORMAT = "contest.gas-within-sensor-head.v1"


class InsufficientEvidence(ValueError):
    """Source folds do not support fitting the optional correction."""


def within_sensor_features(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 128 or not np.all(np.isfinite(x)):
        raise ValueError("within-sensor head requires finite 128-feature rows")
    values = x.reshape(-1, 16, 8)
    signed_log = np.sign(values) * np.log1p(np.abs(values))
    scale = np.maximum(np.mean(np.abs(signed_log), axis=2, keepdims=True), 1e-8)
    return (signed_log / scale).reshape(-1, 128)


def _fit_linear(features, labels, regularization):
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-8)
    design = np.c_[np.ones(len(features)), np.clip((features - mean) / scale, -10, 10)]
    counts = np.bincount(labels.astype(int), minlength=2)
    weights = np.where(labels == 1, len(labels) / (2 * counts[1]),
                       len(labels) / (2 * counts[0]))
    penalty = np.diag(np.r_[0, np.ones(128)]) * regularization
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights * (2 * labels - 1)))
    return mean, scale, coefficients


def _score(features, state):
    mean, scale, coefficients = state
    return coefficients[0] + np.clip((features - mean) / scale, -10, 10) @ coefficients[1:]


def fit_within_sensor_head(x, y, classes, regularization=1.0):
    if (isinstance(regularization, bool) or not isinstance(regularization, (int, float))
            or not math.isfinite(regularization) or regularization <= 0):
        raise ValueError("regularization must be finite and positive")
    left, right = classes.index("Ethanol"), classes.index("Ethylene")
    y = np.asarray(y)
    if y.shape != (len(x),):
        raise ValueError("within-sensor head target shape mismatch")
    selected = np.isin(y, (left, right))
    labels = (y[selected] == right).astype(np.float64)
    counts = np.bincount(labels.astype(int), minlength=2)
    if min(counts) < 20:
        raise InsufficientEvidence("within-sensor head needs at least 20 source rows per class")
    features = within_sensor_features(x[selected])
    oof_score = np.empty(len(labels), dtype=np.float64)
    for fold in range(5):
        held = np.zeros(len(labels), dtype=bool)
        for target in (0, 1):
            held[np.flatnonzero(labels == target)[fold::5]] = True
        oof_score[held] = _score(features[held], _fit_linear(features[~held], labels[~held], regularization))
    correct = (oof_score > 0) == (labels == 1)
    accuracy = float(correct.mean())
    if accuracy < .95:
        raise InsufficientEvidence(f"source-only pair accuracy {accuracy:.3f} < 0.95")
    gate = float(np.quantile(np.abs(oof_score[correct]), .10))
    mean, scale, coefficients = _fit_linear(features, labels, regularization)
    head = {"format": FORMAT, "indices": [left, right], "regularization": float(regularization),
            "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
            "source_counts": counts.tolist(), "source_fold_accuracy": accuracy,
            "gate_margin": gate, "gate_parent_top": True}
    validate_within_sensor_head(head, classes)
    return head


def validate_within_sensor_head(head, classes):
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        raise ValueError("invalid within-sensor head format")
    if head.get("indices") != [classes.index("Ethanol"), classes.index("Ethylene")]:
        raise ValueError("within-sensor head class schema mismatch")
    for field, size in (("mean", 128), ("scale", 128), ("coefficients", 129)):
        values = head.get(field)
        if (not isinstance(values, list) or len(values) != size
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in values)):
            raise ValueError(f"invalid within-sensor head {field}")
    if any(value <= 0 for value in head["scale"]):
        raise ValueError("invalid within-sensor head scale")
    for field in ("regularization", "gate_margin", "source_fold_accuracy"):
        value = head.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"invalid within-sensor head {field}")
    if (head["regularization"] <= 0 or head["gate_margin"] < 0
            or not .95 <= head["source_fold_accuracy"] <= 1
            or head.get("gate_parent_top") is not True):
        raise ValueError("invalid within-sensor head gate evidence")
    counts = head.get("source_counts")
    if not isinstance(counts, list) or len(counts) != 2 or any(type(c) is not int or c < 20 for c in counts):
        raise ValueError("invalid within-sensor source counts")


def apply_within_sensor_head(head, classes, x, probabilities):
    validate_within_sensor_head(head, classes)
    left, right = head["indices"]
    features = within_sensor_features(x)
    state = tuple(np.asarray(head[key]) for key in ("mean", "scale", "coefficients"))
    scores = _score(features, state)
    active = (np.isin(probabilities.argmax(axis=1), (left, right))
              & (np.abs(scores) >= head["gate_margin"]))
    result = probabilities.copy()
    mass = result[:, left] + result[:, right]
    result[active, left] = mass[active] * (scores[active] <= 0)
    result[active, right] = mass[active] * (scores[active] > 0)
    return result
