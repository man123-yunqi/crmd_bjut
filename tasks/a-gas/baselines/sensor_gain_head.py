"""Train a three-gas correction robust to changes in individual sensor gain."""

import numpy as np

try:
    from .pair_head import relative_features
    from .within_sensor_head import within_sensor_features
except ImportError:
    from pair_head import relative_features
    from within_sensor_head import within_sensor_features


FORMAT = "contest.gas-sensor-gain-head.v1"
GASES = ("Ethanol", "Ethylene", "Acetaldehyde")
MIN_SOURCE = 20
MARGIN = 0.5
FEATURE_COUNT = 256


def _features(x):
    return np.concatenate((relative_features(x), within_sensor_features(x)), axis=1)


def fit_sensor_gain_head(x, y, classes):
    indices = [classes.index(name) for name in GASES]
    if y.shape != (len(x),):
        raise ValueError("sensor-gain head target shape mismatch")
    selected = np.isin(y, indices)
    x = x[selected]
    encoded = (y[selected, None] == indices).astype(np.float64)
    counts = encoded.sum(axis=0).astype(int)
    if counts.min() < MIN_SOURCE:
        raise ValueError("sensor-gain head needs at least 20 training rows per gas")

    # One gain per sensor preserves the pattern across its eight features.
    rng = np.random.default_rng(20261121)
    rows = x.reshape(-1, 16, 8)
    augmented = [_features(x)]
    for _ in range(3):
        gain = np.exp(rng.normal(0.0, 0.45, size=(len(y), 16, 1))[selected])
        augmented.append(_features((rows * gain).reshape(-1, 128)))
    features = np.concatenate(augmented)
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    design = np.c_[np.ones(len(features)), np.clip((features - mean) / scale, -8, 8)]
    weights = np.tile(len(x) / (len(indices) * counts[encoded.argmax(axis=1)]), len(augmented))
    targets = np.tile(encoded, (len(augmented), 1))
    penalty = np.diag(np.r_[0, np.full(FEATURE_COUNT, 20.0)])
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights[:, None] * targets))
    head = {"format": FORMAT, "indices": indices, "mean": mean.tolist(), "scale": scale.tolist(),
            "coefficients": coefficients.tolist(), "source_counts": counts.tolist()}
    validate_sensor_gain_head(head, classes)
    return head


def validate_sensor_gain_head(head, classes):
    if (not isinstance(head, dict) or head.get("format") != FORMAT
            or not set(GASES) <= set(classes) or head.get("indices") != [classes.index(name) for name in GASES]):
        raise ValueError("invalid sensor-gain head format or classes")
    counts = head.get("source_counts")
    if not isinstance(counts, list) or len(counts) != len(GASES) or any(type(n) is not int or n < MIN_SOURCE for n in counts):
        raise ValueError("invalid sensor-gain head source counts")
    for name, shape in (("mean", (FEATURE_COUNT,)), ("scale", (FEATURE_COUNT,)),
                        ("coefficients", (FEATURE_COUNT + 1, len(GASES)))):
        values = np.asarray(head.get(name), dtype=np.float64)
        if values.shape != shape or not np.all(np.isfinite(values)) or (name == "scale" and np.any(values <= 0)):
            raise ValueError("invalid sensor-gain head tensors")


def apply_sensor_gain_head(head, x, probabilities):
    indices = head["indices"]
    eligible = np.flatnonzero(np.isin(probabilities.argmax(axis=1), indices))
    if not len(eligible):
        return probabilities
    features = np.clip((_features(x[eligible]) - head["mean"]) / head["scale"], -8, 8)
    coefficients = np.asarray(head["coefficients"])
    scores = coefficients[0] + features @ coefficients[1:]
    best = scores.argmax(axis=1)
    ordered = np.partition(scores, -2, axis=1)
    confident = ordered[:, -1] - ordered[:, -2] >= MARGIN
    rows = eligible[confident]
    result = probabilities.copy()
    group = np.ix_(rows, indices)
    mass = result[group].sum(axis=1)
    result[group] = 0
    result[rows, np.asarray(indices)[best[confident]]] = mass
    return result
