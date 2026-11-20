"""A source-fitted shrinkage discriminant on absolute and relative responses."""
import json

import numpy as np

try:
    from .within_sensor_head import within_sensor_features
except ImportError:
    from within_sensor_head import within_sensor_features


def features(x):
    relative = within_sensor_features(x)
    return np.column_stack((np.sign(x) * np.log1p(np.abs(x)), relative))


def coefficients(x, y):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = np.clip((x - mean) / scale, -8, 8)
    centers = np.stack([z[y == i].mean(axis=0) for i in range(6)])
    residuals = z - centers[y]
    covariance = residuals.T @ residuals / (len(y) - 6)
    # Identity shrinkage stabilizes 256 correlated coordinates on a small batch.
    weights = np.linalg.solve(0.75 * covariance + 0.25 * np.eye(256), centers.T)
    bias = -0.5 * np.sum(centers * weights.T, axis=1)
    return dict(mean=mean.tolist(), scale=scale.tolist(),
                weights=weights.tolist(), bias=bias.tolist())


def logits(head, x):
    z = np.clip((x - head["mean"]) / head["scale"], -8, 8)
    return z @ head["weights"] + head["bias"]


def fit_six_class_head(x, y, classes, paths):
    counts = np.bincount(y, minlength=6)
    if len(counts) != 6 or min(counts) < 20:
        raise ValueError("six-class fit needs 20 source rows per class")
    z = features(x)
    assignment = np.empty(len(y), dtype=int)
    rng = np.random.default_rng(42)
    for i in range(6):
        indices = rng.permutation(np.flatnonzero(y == i))
        assignment[indices] = np.arange(len(indices)) % 5
    out = np.empty((len(y), 6))
    for fold in range(5):
        held = assignment == fold
        out[held] = logits(coefficients(z[~held], y[~held]), z[held])
    correct = out.argmax(axis=1) == y
    recalls = [float(correct[y == i].mean()) for i in range(6)]
    if min(recalls) < 0.8:
        raise ValueError("six-class source fold recall below 0.8")
    margins = np.sort(out, axis=1)
    gate = float(np.quantile((margins[:, -1] - margins[:, -2])[correct], 0.25))
    head = dict(format="gas.six-class.v1", classes=list(classes), margin=gate,
                source_counts=counts.tolist(), source_recalls=recalls, **coefficients(z, y))
    validate(head, classes, paths)
    return head


def validate(head, classes, paths):
    expected = [[["key", "features"], ["index", i]] for i in range(128)]
    if (not isinstance(head, dict) or len(classes) != 6 or [json.loads(p) for p in paths] != expected or
            head.get("format") != "gas.six-class.v1" or head.get("classes") != classes):
        raise ValueError("unexpected six-class sensor schema")
    for key, shape in (("weights", (256, 6)), ("mean", (256,)), ("bias", (6,)),
                       ("scale", (256,)), ("source_recalls", (6,)), ("margin", ())):
        value = np.asarray(head.get(key))
        if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError(f"invalid six-class {key}")
    counts = np.asarray(head.get("source_counts"))
    recalls = np.array(head["source_recalls"])
    if (counts.shape != (6,) or counts.dtype.kind not in "iu" or counts.min() < 20
            or np.min(head["scale"]) <= 0 or head["margin"] < 0
            or recalls.min() < 0.8 or recalls.max() > 1):
        raise ValueError("invalid six-class fit evidence")


def apply(head, x, parent):
    scores = logits(head, features(x))
    ordered = np.sort(scores, axis=1)
    active = ordered[:, -1] - ordered[:, -2] >= head["margin"]
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    result = parent.copy()
    result[active] = 0.4 * parent[active] + 0.6 * probs[active]
    return result
