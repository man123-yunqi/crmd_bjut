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

try:
    from .spectral_residual import apply_spectral_residual, fit_spectral_residual, validate_schema, validate_spectral_residual
except ImportError:
    from spectral_residual import apply_spectral_residual, fit_spectral_residual, validate_schema, validate_spectral_residual

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
TARGET_TRANSFORMS = ("identity", "log1p", "sqrt", "cbrt")


def _forward_transform(y, transform):
    if transform == "log1p":
        return np.log1p(y)
    if transform == "sqrt":
        return np.sqrt(y)
    if transform == "cbrt":
        return np.cbrt(y)
    return y


def _inverse_transform(z, transform):
    if transform == "log1p":
        return np.expm1(z)
    if transform == "sqrt":
        return np.square(z)
    if transform == "cbrt":
        return z ** 3
    return z


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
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
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_transform": "identity",
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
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
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        if m.get("target_transform", "identity") not in TARGET_TRANSFORMS:
            raise ValueError("invalid target_transform")
        if "spectral_residual" in m:
            if (m.get("profile") != "B" or m["task"] != "regression" or m.get("target_unit") != "minutes"
                    or m.get("target_transform") != "log1p"):
                raise ValueError("spectral residual requires a log1p B RUL checkpoint in minutes")
            validate_schema(m["paths"])
            validate_spectral_residual(m["spectral_residual"])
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

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, *, weight_decay=0.0, asym=1.0, units_aux=0.0, sample_weights=None):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if sample_weights is not None:
            sample_weights = np.asarray(sample_weights, dtype=float)
            if (self.meta["task"] != "regression" or sample_weights.shape != y.shape
                    or not np.all(np.isfinite(sample_weights) & (sample_weights > 0))):
                raise ValueError("sample weights require one finite positive weight per regression target")
        if self.meta["task"] == "regression":
            y_raw = y
            y = _forward_transform(y, self.meta.get("target_transform", "identity"))
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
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
                    weights = sample_weights[indices] if sample_weights is not None else 1.0
                    penalty = weights if asym == 1.0 else weights * np.where(error > 0.0, asym, 1.0)
                    loss_sum += float(np.sum(penalty * error ** 2))
                    delta = (2.0 * penalty * error / len(indices))[:, None]
                    if units_aux > 0.0 and self.meta.get("target_transform") == "log1p":
                        z = logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
                        pred_minutes = np.expm1(z)
                        e_minutes = pred_minutes - y_raw[indices]
                        strength = units_aux * weights
                        loss_sum += float(np.sum(strength * e_minutes ** 2))
                        delta[:, 0] += 2.0 * strength * e_minutes * (pred_minutes + 1.0) * self.meta["target_scale"] / len(indices)
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                if weight_decay:
                    gradients["w1"] = gradients["w1"] + weight_decay * self.params["w1"]
                    gradients["w2"] = gradients["w2"] + weight_decay * self.params["w2"]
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

    def _predict_mlp(self, x):
        _, logits = self.forward(self.normalized(x))
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        raw = logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"]
        raw = _inverse_transform(raw, self.meta.get("target_transform", "identity"))
        return np.maximum(0, raw)

    def predict(self, x):
        predicted = self._predict_mlp(x)
        if "spectral_residual" in self.meta:
            predicted = apply_spectral_residual(self.meta["spectral_residual"], x, predicted)
        return predicted

    def fit_spectral_residual(self, x, y):
        self.meta["spectral_residual"] = fit_spectral_residual(x, y, self._predict_mlp(x))
        self.validate()

    def set_target_transform(self, transform, y):
        """切换目标变换：重初始化输出层，并基于 y 重算目标缩放统计量。"""
        if transform not in TARGET_TRANSFORMS:
            raise ValueError("unsupported transform")
        if self.meta.get("target_transform") == transform:
            return
        if self.meta["task"] != "regression":
            raise ValueError("target transform only for regression")
        old = self.meta.get("target_transform", "identity")
        rng = np.random.default_rng(self.meta["seed"])
        self.params["w2"] = rng.normal(0, math.sqrt(1.0 / self.meta["hidden"]), (self.meta["hidden"], 1))
        self.params["b2"] = np.zeros((1,))
        for k in self.params:
            self.first[k] = np.zeros_like(self.params[k])
            self.second[k] = np.zeros_like(self.params[k])
        self.meta["epochs"] = 0
        self.meta["steps"] = 0
        ty = _forward_transform(y, transform)
        self.meta["target_mean"] = float(ty.mean())
        self.meta["target_scale"] = max(float(ty.std()), 1.0)
        self.meta["target_transform"] = transform
        self.meta.pop("spectral_residual", None)
        self.meta["migration"] = f"target_transform {old}->{transform}: output layer reinit, Adam reset, target stats recomputed"
        self.validate()

    @classmethod
    def widen(cls, source, new_hidden):
        """Net2Net 加宽：复制前 h0 个隐藏单元，新增单元输出连接置 0，迁移后输出不变。"""
        h0 = source.meta["hidden"]
        if new_hidden <= h0:
            raise ValueError("new_hidden must be larger than current hidden")
        input_size = len(source.meta["paths"])
        output = len(source.meta["classes"]) if source.meta["task"] == "classification" else 1
        rng = np.random.default_rng(source.meta["seed"])
        model = cls.__new__(cls)
        model.params = {
            "w1": rng.normal(0, math.sqrt(1.0 / input_size), (input_size, new_hidden)),
            "b1": np.zeros(new_hidden),
            "w2": np.zeros((new_hidden, output)),
            "b2": source.params["b2"].copy(),
        }
        model.params["w1"][:, :h0] = source.params["w1"]
        model.params["b1"][:h0] = source.params["b1"]
        model.params["w2"][:h0, :] = source.params["w2"]
        model.first = {k: np.zeros_like(v) for k, v in model.params.items()}
        model.second = {k: np.zeros_like(v) for k, v in model.params.items()}
        model.mean = source.mean.copy()
        model.scale = source.scale.copy()
        model.meta = dict(source.meta)
        model.meta["hidden"] = new_hidden
        model.meta["epochs"] = 0
        model.meta["steps"] = 0
        model.meta["parameter_count"] = sum(v.size for v in model.params.values())
        model.meta["widened_from"] = h0
        model.meta["migration"] = f"widen {h0}->{new_hidden}: Net2Net, first {h0} units copied, new units zero output, Adam reset"
        model.validate()
        return model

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
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
