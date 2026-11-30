"""Source-only linear correction for the Ethanol/Acetaldehyde confusion.

The correction uses relative sensor response within each of the eight feature
types. Each measurement is transformed independently, so prediction does not
depend on the composition of the evaluation batch.
"""

import math

import numpy as np


FORMAT = "contest.gas-pair-head.v1"


def relative_features(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 128 or not np.all(np.isfinite(x)):
        raise ValueError("pair head requires finite 128-feature rows")
    groups = x.reshape(-1, 16, 8)
    magnitude = np.abs(groups)
    np.log1p(magnitude, out=magnitude)
    scale = np.maximum(np.mean(magnitude, axis=1, keepdims=True), 1e-8)
    np.copysign(magnitude, groups, out=magnitude)
    # Match sign(x) * log1p(abs(x)), which returns positive zero for -0.0.
    np.add(magnitude, 0.0, out=magnitude)
    np.divide(magnitude, scale, out=magnitude)
    return magnitude.reshape(-1, 128)


def fit_pair_head(x, y, classes, regularization=1.0):
    if (isinstance(regularization, bool) or not isinstance(regularization, (int, float))
            or not math.isfinite(regularization) or regularization <= 0):
        raise ValueError("regularization must be finite and positive")
    left, right = classes.index("Ethanol"), classes.index("Acetaldehyde")
    y = np.asarray(y)
    if y.shape != (len(x),):
        raise ValueError("pair head target shape mismatch")
    selected = (y == left) | (y == right)
    labels = (y[selected] == right).astype(np.float64)
    if len(labels) < 4 or labels.sum() < 2 or (1 - labels).sum() < 2:
        raise ValueError("pair head needs both source classes")
    source = relative_features(x[selected])
    mean = source.mean(axis=0)
    scale = np.maximum(source.std(axis=0), 1e-8)
    design = np.c_[np.ones(len(source)), np.clip((source - mean) / scale, -10, 10)]
    weights = np.where(labels == 1, len(labels) / (2 * labels.sum()),
                       len(labels) / (2 * (1 - labels).sum()))
    target = 2 * labels - 1
    penalty = np.diag(np.r_[0, np.ones(128)]) * regularization
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights * target))
    head = {"format": FORMAT, "indices": [left, right], "regularization": float(regularization),
            "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
            "source_rows": int(len(labels)), "source_counts": [int((labels == 0).sum()), int(labels.sum())]}
    validate_pair_head(head, classes)
    return head


def validate_pair_head(head, classes):
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        raise ValueError("invalid pair head format")
    if (not isinstance(head.get("indices"), list) or len(head["indices"]) != 2
            or any(type(i) is not int for i in head["indices"])):
        raise ValueError("invalid pair head classes")
    left, right = head["indices"]
    if (left == right or not 0 <= left < len(classes) or not 0 <= right < len(classes)
            or classes[left] != "Ethanol" or classes[right] != "Acetaldehyde"):
        raise ValueError("pair head class schema mismatch")
    for field, size in (("mean", 128), ("scale", 128), ("coefficients", 129)):
        values = head.get(field)
        if not isinstance(values, list) or len(values) != size or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values
        ):
            raise ValueError(f"invalid pair head {field}")
    if any(v <= 0 for v in head["scale"]):
        raise ValueError("invalid pair head scale")
    lam = head.get("regularization")
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(lam) or lam <= 0:
        raise ValueError("invalid pair head regularization")


def apply_pair_head(head, classes, x, probabilities, *, features=None):
    validate_pair_head(head, classes)
    left, right = head["indices"]
    choose_right = pair_score(head, x, features=features) > 0
    result = probabilities.copy()
    pair_mass = result[:, left] + result[:, right]
    result[:, left] = pair_mass * (~choose_right)
    result[:, right] = pair_mass * choose_right
    return result


def pair_score(head, x, *, features=None):
    transformed = relative_features(x) if features is None else features
    mean = np.asarray(head["mean"])
    scale = np.asarray(head["scale"])
    coefficients = np.asarray(head["coefficients"])
    standardized = standardize_features(transformed, mean, scale)
    return coefficients[0] + standardized @ coefficients[1:]


def standardize_features(features, mean, scale):
    standardized = features - mean
    np.divide(standardized, scale, out=standardized)
    return np.clip(standardized, -10, 10, out=standardized)
