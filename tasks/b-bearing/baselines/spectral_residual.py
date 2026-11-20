"""Bounded RUL correction using the two vibration axes of each snapshot."""

import json

import numpy as np


FORMAT = "contest.bearing-spectral-residual.v1"
AXIS_FEATURES = 17
FEATURE_COUNT = 3 * AXIS_FEATURES + 1
CORRECTION_FRACTION = 0.35
RESIDUAL_CAP = 100.0


def validate_schema(paths):
    if len(paths) != 2 * AXIS_FEATURES:
        raise ValueError("spectral residual requires 17 matching features on each vibration axis")
    horizontal, vertical = (list(map(json.loads, axis)) for axis in (paths[:AXIS_FEATURES], paths[AXIS_FEATURES:]))
    for left, right in zip(horizontal, vertical):
        if (not isinstance(left, list) or len(left) != 3 or left[:2] != [["key", "features"], ["key", "horizontal"]]
                or right != [["key", "features"], ["key", "vertical"], left[2]]):
            raise ValueError("spectral residual requires matching horizontal and vertical feature paths")


def _features(x, predicted, magnitude):
    absolute = np.abs(x)
    larger = np.maximum(absolute, magnitude)
    # Evaluate log1p(abs(x) / magnitude) without overflowing for large finite inputs.
    signed_log = np.sign(x) * (np.log(larger) - np.log(magnitude) + np.log1p(np.minimum(absolute, magnitude) / larger))
    difference = signed_log[:, :AXIS_FEATURES] - signed_log[:, AXIS_FEATURES:]
    return np.c_[signed_log, difference, np.log1p(predicted) / 5]


def fit_spectral_residual(x, y, predicted):
    magnitude = np.maximum(np.median(np.abs(x), axis=0), 1e-10)
    features = _features(x, predicted, magnitude)
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-8)
    design = np.c_[np.ones(len(x)), np.clip((features - mean) / scale, -5, 5)]
    penalty = np.diag(np.r_[0, np.full(FEATURE_COUNT, 0.004 * len(x))])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ (y - predicted))
    head = {"format": FORMAT, "magnitude": magnitude.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "coefficients": coefficients.tolist()}
    validate_spectral_residual(head)
    return head


def validate_spectral_residual(head):
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        raise ValueError("invalid spectral residual format")
    for name, length in (("magnitude", 2 * AXIS_FEATURES), ("mean", FEATURE_COUNT), ("scale", FEATURE_COUNT),
                         ("coefficients", FEATURE_COUNT + 1)):
        values = np.asarray(head.get(name), dtype=np.float64)
        if (values.shape != (length,) or not np.all(np.isfinite(values))
                or (name in ("magnitude", "scale") and np.any(values <= 0))):
            raise ValueError("invalid spectral residual tensors")


def apply_spectral_residual(head, x, predicted):
    features = _features(x, predicted, head["magnitude"])
    standardized = np.clip((features - head["mean"]) / head["scale"], -5, 5)
    coefficients = np.asarray(head["coefficients"])
    delta = coefficients[0] + standardized @ coefficients[1:]
    # Suppress upward corrections when the base predicts near zero minutes.
    delta = np.where(delta > 0, delta * np.minimum(predicted, 1), delta)
    return np.maximum(0, predicted + CORRECTION_FRACTION * np.clip(delta, -RESIDUAL_CAP, RESIDUAL_CAP))
