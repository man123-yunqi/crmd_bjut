"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

TARGET_TRANSFORMS = ("none", "sqrt", "log1p")


def _encode_target(y, transform):
    y = np.asarray(y, dtype=np.float64)
    if transform == "none":
        return y
    if transform == "sqrt":
        return np.sqrt(np.maximum(y, 0.0))
    if transform == "log1p":
        return np.log1p(np.maximum(y, 0.0))
    raise ValueError("unsupported target transform")


def _decode_target(z, transform):
    z = np.asarray(z, dtype=np.float64)
    if transform == "sqrt":
        return np.maximum(z, 0.0) ** 2
    if transform == "log1p":
        return np.expm1(np.maximum(z, 0.0))
    if transform == "none":
        return np.maximum(z, 0.0)
    raise ValueError("unsupported target transform")


CONDITION_METHODS = ("kmeans6",)


def condition_from_meta(meta):
    """Return the stored operating-condition normalization or None (old checkpoints)."""
    stored = meta.get("condition_normalization")
    if stored is None:
        return None
    if not isinstance(stored, dict) or stored.get("method") not in CONDITION_METHODS:
        raise ValueError("invalid condition normalization")
    columns = stored.get("columns", "prefix3")
    if columns not in ("prefix3", "settings"):
        raise ValueError("invalid condition columns")
    centers = np.asarray(stored.get("centers"), dtype=np.float64)
    sensor_mean = np.asarray(stored.get("sensor_mean"), dtype=np.float64)
    sensor_std = np.asarray(stored.get("sensor_std"), dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or not 2 <= len(centers) <= 64:
        raise ValueError("invalid condition centers")
    if sensor_mean.shape != (len(centers), 21) or sensor_std.shape != sensor_mean.shape:
        raise ValueError("invalid condition sensor statistics")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(sensor_mean)) or not np.all(np.isfinite(sensor_std)) or np.any(sensor_std <= 0):
        raise ValueError("invalid condition normalization values")
    if type(stored.get("rows")) is not int or stored["rows"] <= 0:
        raise ValueError("invalid condition row count")
    settings_mean = stored.get("settings_mean")
    settings_std = stored.get("settings_std")
    if columns == "settings":
        settings_mean = np.asarray(settings_mean, dtype=np.float64)
        settings_std = np.asarray(settings_std, dtype=np.float64)
        if settings_mean.shape != (3,) or settings_std.shape != (3,):
            raise ValueError("invalid condition settings statistics")
        if not np.all(np.isfinite(settings_mean)) or not np.all(np.isfinite(settings_std)) or np.any(settings_std <= 0):
            raise ValueError("invalid condition settings values")
    elif settings_mean is not None or settings_std is not None:
        raise ValueError("unexpected condition settings statistics")
    return {"method": stored["method"], "columns": columns, "centers": centers,
            "sensor_mean": sensor_mean, "sensor_std": sensor_std,
            "settings_mean": settings_mean, "settings_std": settings_std, "rows": stored["rows"]}


def condition_cap_from_meta(meta):
    """Training-fitted per-condition prediction ceilings, or None for old checkpoints."""
    stored = meta.get("condition_predict_cap")
    if stored is None:
        return None
    if not isinstance(stored, dict) or stored.get("method") != "condition_target_quantile":
        raise ValueError("invalid condition prediction cap")
    quantile = stored.get("quantile")
    if (isinstance(quantile, bool) or not isinstance(quantile, (int, float))
            or not math.isfinite(quantile) or not 0 < quantile <= 1):
        raise ValueError("invalid condition prediction cap quantile")
    caps = np.asarray(stored.get("caps"), dtype=np.float64)
    condition = condition_from_meta(meta)
    if condition is None or caps.shape != (len(condition["centers"]),):
        raise ValueError("condition prediction cap requires matching condition normalization")
    if not np.all(np.isfinite(caps)) or np.any(caps <= 0):
        raise ValueError("invalid condition prediction cap values")
    if type(stored.get("rows")) is not int or stored["rows"] <= 0:
        raise ValueError("invalid condition prediction cap row count")
    return {"method": stored["method"], "quantile": float(quantile), "caps": caps,
            "rows": stored["rows"]}


def blend_from_meta(meta):
    """Return the stored conservative parent blend or None."""
    stored = meta.get("parent_blend")
    if stored is None:
        return None
    if not isinstance(stored, dict):
        raise ValueError("invalid parent blend")
    alpha = stored.get("alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha <= 1 or not math.isfinite(alpha):
        raise ValueError("invalid parent blend weight")
    params = stored.get("params")
    if not isinstance(params, dict) or set(params) != set(PARAMETERS):
        raise ValueError("invalid parent blend parameters")
    tensors = {name: np.asarray(value, dtype=np.float64) for name, value in params.items()}
    mean = np.asarray(stored.get("mean"), dtype=np.float64)
    scale = np.asarray(stored.get("scale"), dtype=np.float64)
    if mean.shape != scale.shape or mean.ndim != 1 or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("invalid parent blend normalization")
    for name in PARAMETERS:
        if not np.all(np.isfinite(tensors[name])):
            raise ValueError("invalid parent blend tensor")
    target_mean = stored.get("target_mean")
    target_scale = stored.get("target_scale")
    for value in (target_mean, target_scale):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid parent blend target scaling")
    if target_scale <= 0:
        raise ValueError("invalid parent blend target scaling")
    confidence = stored.get("confidence")
    if confidence is not None:
        if not isinstance(confidence, dict) or confidence.get("method") not in ("distance_taper", "prediction_taper"):
            raise ValueError("invalid blend confidence")
        if confidence["method"] == "distance_taper":
            q_low = confidence.get("q_low")
            q_high = confidence.get("q_high")
            min_support = confidence.get("min_support")
            support = confidence.get("support")
            for value in (q_low, q_high):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid blend confidence quantile")
            if q_high <= q_low:
                raise ValueError("invalid blend confidence quantile range")
            if type(min_support) is not int or min_support <= 0:
                raise ValueError("invalid blend confidence support threshold")
            supports = np.asarray(support, dtype=np.int64)
            if supports.ndim != 1 or len(supports) < 2 or np.any(supports < 0):
                raise ValueError("invalid blend confidence support counts")
            confidence = {"method": "distance_taper", "q_low": float(q_low), "q_high": float(q_high),
                          "min_support": int(min_support), "support": supports}
        else:
            t_low = confidence.get("t_low")
            t_high = confidence.get("t_high")
            for value in (t_low, t_high):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError("invalid blend confidence taper bound")
            if t_high <= t_low:
                raise ValueError("invalid blend confidence taper range")
            minimum_alpha = confidence.get("minimum_alpha", 0.0)
            if (isinstance(minimum_alpha, bool) or not isinstance(minimum_alpha, (int, float))
                    or not math.isfinite(minimum_alpha) or not 0 <= minimum_alpha <= alpha):
                raise ValueError("invalid prediction taper minimum weight")
            confidence = {"method": "prediction_taper", "t_low": float(t_low), "t_high": float(t_high),
                          "minimum_alpha": float(minimum_alpha)}
    return {"alpha": float(alpha), "params": tensors, "mean": mean, "scale": scale,
            "target_mean": float(target_mean), "target_scale": float(target_scale),
            "confidence": confidence}


PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128, target_transform="none"):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if target_transform not in TARGET_TRANSFORMS:
            raise ValueError("unsupported target transform")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        if task == "regression":
            encoded = _encode_target(y, target_transform)
            target_mean = float(encoded.mean())
            target_scale = max(float(encoded.std()), 1.0)
        else:
            target_mean, target_scale = 0.0, 1.0
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_transform": target_transform,
                     "target_mean": target_mean,
                     "target_scale": target_scale,
                     "condition_normalization": None,
                     "condition_predict_cap": None,
                     "parent_blend": None,
                     "predict_cap": None}
        self.condition = None
        self.condition_cap = None
        self.blend = None
        self.cap = None
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        if m.get("target_transform", "none") not in TARGET_TRANSFORMS:
            raise ValueError("invalid checkpoint target transform")
        calibration = m.get("target_calibration")
        if calibration is not None and (not isinstance(calibration, dict) or not isinstance(calibration.get("slope"), (int, float)) or not isinstance(calibration.get("intercept"), (int, float)) or not np.isfinite(calibration["slope"]) or not np.isfinite(calibration["intercept"])):
            raise ValueError("invalid checkpoint target calibration")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        input_size, hidden = len(m["paths"]), m["hidden"]
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")
        stored_condition = condition_from_meta(m)
        if (self.condition is None) != (stored_condition is None):
            raise ValueError("checkpoint condition normalization state mismatch")
        if stored_condition is not None:
            for name in ("centers", "sensor_mean", "sensor_std"):
                if not np.array_equal(self.condition[name], stored_condition[name]):
                    raise ValueError("checkpoint condition normalization does not match metadata")
        stored_blend = blend_from_meta(m)
        if (self.blend is None) != (stored_blend is None):
            raise ValueError("checkpoint parent blend state mismatch")
        if stored_blend is not None:
            if len(stored_blend["mean"]) != input_size:
                raise ValueError("parent blend feature schema mismatch")
            for name in ("mean", "scale"):
                if not np.array_equal(self.blend[name], stored_blend[name]):
                    raise ValueError("checkpoint parent blend normalization mismatch")
            for name in PARAMETERS:
                if self.blend["params"][name].shape != shapes[name] or not np.array_equal(self.blend["params"][name], stored_blend["params"][name]):
                    raise ValueError("checkpoint parent blend tensors mismatch")
            if stored_blend.get("confidence") is not None and self.condition is None:
                raise ValueError("blend confidence requires condition normalization")
            stored_confidence = stored_blend.get("confidence")
            if (self.blend.get("confidence") is None) != (stored_confidence is None):
                raise ValueError("checkpoint blend confidence state mismatch")
            if stored_confidence is not None and stored_confidence["method"] == "distance_taper" and self.condition is not None:
                if len(stored_confidence["support"]) != len(self.condition["centers"]):
                    raise ValueError("blend confidence cluster count mismatch")
        cap = m.get("predict_cap")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))
                                or not math.isfinite(cap) or cap <= 0):
            raise ValueError("invalid checkpoint prediction cap")
        if cap != self.cap:
            raise ValueError("checkpoint prediction cap state mismatch")
        stored_condition_cap = condition_cap_from_meta(m)
        if (self.condition_cap is None) != (stored_condition_cap is None):
            raise ValueError("checkpoint condition prediction cap state mismatch")
        if stored_condition_cap is not None:
            if not np.array_equal(self.condition_cap["caps"], stored_condition_cap["caps"]):
                raise ValueError("checkpoint condition prediction caps do not match metadata")
            if self.condition_cap["quantile"] != stored_condition_cap["quantile"]:
                raise ValueError("checkpoint condition prediction cap quantile mismatch")
            if cap is not None:
                raise ValueError("global and condition prediction caps are mutually exclusive")

    def set_parent_blend(self, parent, alpha, confidence=None):
        """Anchor predictions to a stored parent network with weight alpha on this model."""
        alpha = float(alpha)
        if not 0 < alpha <= 1:
            raise ValueError("parent blend weight must be in (0, 1]")
        if parent.meta.get("paths") != self.meta["paths"] or parent.meta.get("task") != self.meta["task"]:
            raise ValueError("parent blend schema mismatch")
        if parent.meta.get("target_transform", "none") != "none" or parent.meta.get("target_calibration"):
            raise ValueError("parent blend does not support transformed or calibrated parents")
        if parent.condition is not None or parent.blend is not None or parent.cap is not None:
            raise ValueError("父锚定不支持已经条件化或混合的父模型，也不支持限幅父；请沿用原锚点")
        if confidence is not None and self.condition is None:
            raise ValueError("blend confidence requires condition normalization")
        payload = {"alpha": alpha,
                   "params": {name: parent.params[name].tolist() for name in PARAMETERS},
                   "mean": parent.mean.tolist(), "scale": parent.scale.tolist(),
                   "target_mean": parent.meta["target_mean"], "target_scale": parent.meta["target_scale"]}
        if confidence is not None:
            payload["confidence"] = confidence
        blend = blend_from_meta({"parent_blend": payload})
        if blend.get("confidence") is not None and blend["confidence"]["method"] == "distance_taper":
            if len(blend["confidence"]["support"]) != len(self.condition["centers"]):
                raise ValueError("blend confidence cluster count mismatch")
        self.meta["parent_blend"], self.blend = payload, blend
        self.validate()

    def set_predict_cap(self, value):
        """Cap very high RUL predictions at a training-only distribution bound."""
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("prediction cap must be a positive finite number")
        self.meta["condition_predict_cap"] = None
        self.condition_cap = None
        self.meta["predict_cap"] = value
        self.cap = value
        self.validate()

    def set_condition_predict_cap(self, quantile, caps, rows):
        """Set per-condition ceilings estimated exclusively from training targets."""
        quantile = float(quantile)
        caps = np.asarray(caps, dtype=np.float64)
        if self.condition is None:
            raise ValueError("condition prediction cap requires condition normalization")
        if not math.isfinite(quantile) or not 0 < quantile <= 1:
            raise ValueError("condition prediction cap quantile must be in (0, 1]")
        if caps.shape != (len(self.condition["centers"]),) or not np.all(np.isfinite(caps)) or np.any(caps <= 0):
            raise ValueError("invalid condition prediction caps")
        self.meta["predict_cap"] = None
        self.cap = None
        payload = {"method": "condition_target_quantile", "quantile": quantile,
                   "caps": caps.tolist(), "rows": int(rows)}
        self.meta["condition_predict_cap"] = payload
        self.condition_cap = condition_cap_from_meta(self.meta)
        self.validate()

    def set_condition_normalization(self, centers, sensor_mean, sensor_std, rows, columns="prefix3",
                                    settings_mean=None, settings_std=None):
        """Enable operating-condition sensor normalization from training-only statistics."""
        if columns not in ("prefix3", "settings"):
            raise ValueError("invalid condition columns")
        payload = {"method": "kmeans6", "columns": columns,
                   "centers": np.asarray(centers, dtype=np.float64).tolist(),
                   "sensor_mean": np.asarray(sensor_mean, dtype=np.float64).tolist(),
                   "sensor_std": np.asarray(sensor_std, dtype=np.float64).tolist(), "rows": int(rows)}
        if columns == "settings":
            payload["settings_mean"] = np.asarray(settings_mean, dtype=np.float64).tolist()
            payload["settings_std"] = np.asarray(settings_std, dtype=np.float64).tolist()
        self.meta["condition_normalization"] = payload
        self.condition = condition_from_meta(self.meta)
        self.validate()

    def condition_labels(self, x):
        if self.condition is None:
            raise ValueError("condition normalization is not configured")
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        cond = self.condition
        if cond["columns"] == "settings":
            base = (x[:, -3:] - cond["settings_mean"]) / cond["settings_std"]
        else:
            base = x[:, :3]
        distances = ((base[:, None, :] - cond["centers"][None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        scaled = np.clip((x - self.mean) / self.scale, -10, 10)
        if self.condition is not None:
            cond = self.condition
            labels = self.condition_labels(x)
            scaled = scaled.copy()
            if cond["columns"] == "settings":
                scaled[:, :21] = np.clip(
                    (x[:, :21] - cond["sensor_mean"][labels]) / cond["sensor_std"][labels], -10, 10)
            else:
                scaled[:, 3:] = np.clip(
                    (x[:, 3:] - cond["sensor_mean"][labels]) / cond["sensor_std"][labels], -10, 10)
        return scaled

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def prepare(self, x, y):
        """Normalize features and encode targets once for repeated epochs."""
        prepared_x = self.normalized(x)
        if y.shape != (len(prepared_x),) or not len(prepared_x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            encoded = _encode_target(y, self.meta.get("target_transform", "none"))
            prepared_y = (encoded - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            prepared_y = y
        return prepared_x, prepared_y

    def fit(self, x, y, epochs):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        prepared_x, prepared_y = self.prepare(x, y)
        return self.fit_prepared(prepared_x, prepared_y, epochs)

    def fit_prepared(self, x, target, epochs):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if target.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def _blend_weights(self, x, value=None):
        """Per-row weight on this model; low-confidence rows fall back to the parent."""
        blend = self.blend
        alpha = blend["alpha"]
        confidence = blend.get("confidence")
        if not confidence:
            return np.full(len(x), alpha, dtype=np.float64)
        if confidence["method"] == "prediction_taper":
            if value is None:
                raise ValueError("prediction taper requires candidate values")
            taper = np.clip((confidence["t_high"] - value) / (confidence["t_high"] - confidence["t_low"]), 0.0, 1.0)
            return np.maximum(confidence["minimum_alpha"], alpha * taper)
        if self.condition is None:
            return np.full(len(x), alpha, dtype=np.float64)
        cond = self.condition
        if cond["columns"] == "settings":
            base = (x[:, -3:] - cond["settings_mean"]) / cond["settings_std"]
        else:
            base = x[:, :3]
        d2 = ((base[:, None, :] - cond["centers"][None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        distance = np.sqrt(d2[np.arange(len(x)), labels])
        q_low, q_high = confidence["q_low"], confidence["q_high"]
        taper = np.clip((q_high - distance) / (q_high - q_low), 0.0, 1.0)
        support = confidence["support"][labels].astype(np.float64)
        support_factor = np.minimum(1.0, support / float(confidence["min_support"]))
        return alpha * taper * support_factor

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        value = logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
        value = _decode_target(value, self.meta.get("target_transform", "none"))
        calibration = self.meta.get("target_calibration")
        if calibration:
            value = np.maximum(value * calibration["slope"] + calibration["intercept"], 0.0)
        if self.blend is not None:
            parent = self.blend
            scaled = np.clip((x - parent["mean"]) / parent["scale"], -10, 10)
            hidden = np.tanh(scaled @ parent["params"]["w1"] + parent["params"]["b1"])
            parent_logits = hidden @ parent["params"]["w2"] + parent["params"]["b2"]
            parent_value = np.maximum(parent_logits[:, 0] * parent["target_scale"] + parent["target_mean"], 0.0)
            weights = self._blend_weights(x, value)
            value = weights * value + (1.0 - weights) * parent_value
        if self.condition_cap is not None:
            value = np.minimum(value, self.condition_cap["caps"][self.condition_labels(x)])
        if self.cap is not None:
            value = np.minimum(value, self.cap)
        return value

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
            model.condition = condition_from_meta(model.meta)
            model.condition_cap = condition_cap_from_meta(model.meta)
            model.blend = blend_from_meta(model.meta)
            model.cap = model.meta.get("predict_cap")
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
