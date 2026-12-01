"""Four sensor panels must agree to change an ethanol/ethylene prediction."""
import numpy as np

try:
    from .pair_head import relative_features
    from .within_sensor_head import within_sensor_features
except ImportError:
    from pair_head import relative_features
    from within_sensor_head import within_sensor_features


GASES = {"Ethanol", "Ethylene", "Acetaldehyde", "Acetone", "Ammonia", "Toluene"}
FORMAT = "contest.gas-panel-pair.v1"


def _panel_inputs(x):
    relative = relative_features(x)
    signed_log = np.sign(x) * np.log1p(np.abs(x))
    values = np.stack((signed_log, within_sensor_features(x), relative), axis=-1)
    sensors = values.reshape(len(x), 16, 24)
    for start in range(4):
        yield sensors[:, start::4, :].reshape(len(x), 96)


def fit_panel_head(x, y, classes):
    if len(classes) != 6 or set(classes) != GASES:
        raise ValueError("panel head requires the six A gases")
    counts = np.bincount(y, minlength=6)
    if counts.shape != (6,) or counts.min() < 20:
        raise ValueError("panel head needs at least 20 training rows per gas")
    panels = []
    for values in _panel_inputs(x):
        mean = values.mean(axis=0)
        scale = np.maximum(values.std(axis=0), 1e-6)
        normalized = np.clip((values - mean) / scale, -8, 8)
        centers = np.stack([normalized[y == k].mean(axis=0) for k in range(6)])
        residuals = normalized - centers[y]
        covariance = residuals.T @ residuals / (len(y) - 6)
        weights = np.linalg.solve(0.65 * covariance + 0.35 * np.eye(96), centers.T)
        bias = -0.5 * np.sum(centers * weights.T, axis=1)
        panels.append(dict(mean=mean.tolist(), scale=scale.tolist(),
                           weights=weights.tolist(), bias=bias.tolist()))
    return dict(format=FORMAT, classes=list(classes), counts=counts.tolist(), panels=panels)


def validate_panel_head(head, classes, paths):
    expected_paths = [f'[["key","features"],["index",{i}]]' for i in range(128)]
    if (not isinstance(head, dict) or head.get("format") != FORMAT or paths != expected_paths
            or len(classes) != 6 or set(classes) != GASES or head.get("classes") != classes):
        raise ValueError("invalid A panel head schema")
    counts = np.asarray(head.get("counts"))
    if counts.shape != (6,) or counts.dtype.kind not in "iu" or counts.min() < 20:
        raise ValueError("invalid A panel training support")
    panels = head.get("panels")
    if not isinstance(panels, list) or len(panels) != 4:
        raise ValueError("expected four sensor panels")
    for panel in panels:
        if not isinstance(panel, dict):
            raise ValueError("invalid sensor panel")
        for field, shape in (("mean", (96,)), ("scale", (96,)), ("weights", (96, 6)), ("bias", (6,))):
            value = np.asarray(panel.get(field))
            if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError(f"invalid sensor panel {field}")
            if field == "scale" and np.any(value <= 0):
                raise ValueError("sensor panel scale must be positive")


def apply_panel_head(head, classes, x, parent):
    pair = [classes.index("Ethanol"), classes.index("Ethylene")]
    current = parent.argmax(axis=1)
    eligible = np.flatnonzero(np.isin(current, pair))
    if not len(eligible):
        return parent
    votes = []
    for panel, values in zip(head["panels"], _panel_inputs(x[eligible])):
        normalized = np.clip((values - panel["mean"]) / panel["scale"], -8, 8)
        scores = normalized @ panel["weights"] + panel["bias"]
        winner = scores.argmax(axis=1)
        # Abstain on tied panel scores.
        votes.append(np.where((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1, winner, -1))
    votes = np.stack(votes, axis=1)
    first = votes[:, 0]
    agree = (votes == first[:, None]).all(axis=1) & np.isin(first, pair) & (first != current[eligible])
    rows, new = eligible[agree], first[agree]
    result = parent.copy()
    result[rows, new] = parent[rows, current[rows]]
    result[rows, current[rows]] = parent[rows, new]
    return result
