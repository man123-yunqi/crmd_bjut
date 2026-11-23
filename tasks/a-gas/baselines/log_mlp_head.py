"""Source-only signed-log MLP correction for drifted gas batches.

The head is a small 128-32-6 MLP trained from scratch on the current authorized
training batch after a signed-log transform.  It never changes the parent MLP,
Adam state or normalization.  At prediction time it only overrides the parent
when the parent is uncertain, the head is confident, and the head margin is
large enough.
"""
import math

import numpy as np

FORMAT = "contest.gas-log-mlp-head.v1"
DEFAULT_EPOCHS = 20
DEFAULT_HIDDEN = 32
DEFAULT_LEARNING_RATE = 0.003
DEFAULT_BATCH_SIZE = 128
DEFAULT_PARENT_MAX = 0.9
DEFAULT_HEAD_MIN = 0.5
DEFAULT_MARGIN = 0.1


def features(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 128 or not np.all(np.isfinite(x)):
        raise ValueError("log MLP head requires finite 128-feature rows")
    return np.sign(x) * np.log1p(np.abs(x))


def _softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)


def fit_log_mlp_head(x, y, classes, paths, *, seed=42, epochs=DEFAULT_EPOCHS,
                     hidden=DEFAULT_HIDDEN, learning_rate=DEFAULT_LEARNING_RATE,
                     batch_size=DEFAULT_BATCH_SIZE, parent_max=DEFAULT_PARENT_MAX,
                     head_min=DEFAULT_HEAD_MIN, margin=DEFAULT_MARGIN):
    # Import lazily: model.py imports this module, so a top-level import would cycle.
    try:
        from .model import Model
    except ImportError:
        from model import Model
    if len(classes) != 6:
        raise ValueError("log MLP head requires the six A gases")
    counts = np.bincount(np.asarray(y, dtype=int), minlength=6)
    if counts.shape != (6,) or counts.min() < 20:
        raise ValueError("log MLP head needs at least 20 training rows per gas")
    transformed = features(x)
    model = Model("classification", paths, classes, transformed, np.asarray(y, dtype=int),
                  hidden=hidden, seed=int(seed), learning_rate=learning_rate, batch_size=batch_size)
    model.fit(transformed, np.asarray(y, dtype=int), int(epochs))
    head = {
        "format": FORMAT,
        "classes": list(classes),
        "hidden": int(hidden),
        "epochs": int(epochs),
        "seed": int(seed),
        "learning_rate": float(learning_rate),
        "batch_size": int(batch_size),
        "mean": model.mean.tolist(),
        "scale": model.scale.tolist(),
        "w1": model.params["w1"].tolist(),
        "b1": model.params["b1"].tolist(),
        "w2": model.params["w2"].tolist(),
        "b2": model.params["b2"].tolist(),
        "source_counts": counts.tolist(),
        "thresholds": {"parent_max": float(parent_max), "head_min": float(head_min),
                       "margin": float(margin)},
    }
    validate_log_mlp_head(head, classes, paths)
    return head


def validate_log_mlp_head(head, classes, paths):
    expected_paths = [f'[["key","features"],["index",{index}]]' for index in range(128)]
    if (not isinstance(head, dict) or head.get("format") != FORMAT
            or len(classes) != 6 or paths != expected_paths
            or head.get("classes") != list(classes)):
        raise ValueError("invalid A log MLP head schema")
    hidden = head.get("hidden")
    if type(hidden) is not int or not 1 <= hidden <= 128:
        raise ValueError("invalid log MLP hidden width")
    counts = np.asarray(head.get("source_counts"))
    if counts.shape != (6,) or counts.dtype.kind not in "iu" or counts.min() < 20:
        raise ValueError("invalid log MLP training support")
    shapes = (("mean", (128,)), ("scale", (128,)), ("w1", (128, hidden)),
              ("b1", (hidden,)), ("w2", (hidden, 6)), ("b2", (6,)))
    for field, shape in shapes:
        value = np.asarray(head.get(field))
        if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError(f"invalid log MLP {field}")
        if field == "scale" and np.any(value <= 0):
            raise ValueError("log MLP scale must be positive")
    thresholds = head.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != {"parent_max", "head_min", "margin"}:
        raise ValueError("invalid log MLP thresholds")
    for name, value in thresholds.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"invalid log MLP threshold {name}")
    if not 0 < thresholds["parent_max"] <= 1 or not 0 < thresholds["head_min"] <= 1 or thresholds["margin"] < 0:
        raise ValueError("invalid log MLP threshold range")


_ARRAY_CACHE: dict[int, tuple[dict, tuple[np.ndarray, ...]]] = {}


def _arrays(head):
    """Cache the JSON lists as NumPy arrays; predict is called once per row."""
    cached = _ARRAY_CACHE.get(id(head))
    if cached is None or cached[0] is not head:
        cached = (head, tuple(np.asarray(head[key], dtype=np.float64)
                              for key in ("mean", "scale", "w1", "b1", "w2", "b2")))
        _ARRAY_CACHE[id(head)] = cached
    return cached[1]


def _probabilities(head, x):
    mean, scale, w1, b1, w2, b2 = _arrays(head)
    z = np.clip((features(x) - mean) / scale, -10, 10)
    hidden = np.tanh(z @ w1 + b1)
    return _softmax(hidden @ w2 + b2)


def apply_log_mlp_head(head, classes, x, parent):
    probabilities = _probabilities(head, x)
    ordered = np.sort(probabilities, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    thresholds = head["thresholds"]
    active = ((parent.max(axis=1) < thresholds["parent_max"])
              & (probabilities.max(axis=1) > thresholds["head_min"])
              & (margin >= thresholds["margin"]))
    result = parent.copy()
    rows = np.flatnonzero(active)
    result[rows, :] = 0.0
    result[rows, probabilities[rows].argmax(axis=1)] = 1.0
    return result
