"""Ethanol/acetaldehyde correction using within-sensor gain invariants."""

import hashlib
import json
from pathlib import Path

from controlled_resume import Model, checkpoint_digest, np
from baselines.within_sensor_head import _fit_linear, _score

RULE = "task-a/acetaldehyde-gain/v2"
FOLDS = 4
MIN_PER_CLASS = 3 * FOLDS


class InsufficientEvidence(ValueError):
    pass


def gain_invariant_features(x):
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 128 or not np.isfinite(values).all():
        raise ValueError("Expected finite, 128-feature sensor rows")
    groups = values.reshape(-1, 16, 8)
    divisor = np.max(np.abs(groups), axis=2, keepdims=True)
    ratios = np.divide(groups, divisor, out=np.zeros_like(groups), where=divisor > 0)
    return np.arcsinh(10 * ratios).reshape(-1, 128)


def fit_rule(features, labels, folds, *, bidirectional):
    oof = np.empty((len(labels),), dtype=np.float64)
    for left, right in zip(*folds):
        held = np.zeros(len(labels), dtype=bool)
        held[np.concatenate((left, right))] = True
        oof[held] = _score(features[held], _fit_linear(features[~held], labels[~held], 1.0))
    threshold = max(0.0, float(oof[labels == 0].max()))
    above = int(np.count_nonzero(oof[labels == 1] > threshold))
    if above == 0:
        raise InsufficientEvidence("Source folds offer no safe acetaldehyde corrections")
    state = _fit_linear(features, labels, 1.0)
    reverse = min(0.0, float(oof[labels == 1].min())) if bidirectional else None
    return {"state": [value.tolist() for value in state], "threshold": threshold, "reverse_threshold": reverse,
            "source_oof_acetaldehyde_above_threshold": above}


def fit_head(x, y, classes, *, bidirectional=False, consensus=False):
    ethanol, acetaldehyde = (classes.index(name) for name in ("Ethanol", "Acetaldehyde"))
    pair = np.isin(y, (ethanol, acetaldehyde))
    labels = (y[pair] == acetaldehyde).astype(int)
    counts = np.bincount(labels, minlength=2)
    if counts.min() < MIN_PER_CLASS:
        raise InsufficientEvidence(f"Need at least {MIN_PER_CLASS} training rows per target gas")
    features = gain_invariant_features(x[pair])
    folds = [np.array_split(np.flatnonzero(labels == value), FOLDS) for value in (0, 1)]
    head = fit_rule(features, labels, folds, bidirectional=bidirectional)
    if consensus:
        # Two fixed, non-overlapping panels. Zeroed columns have zero ridge weight.
        panels = (np.repeat(np.arange(16) % 2 == i, 8) for i in (0, 1))
        head["confirmations"] = [fit_rule(features * mask, labels, folds, bidirectional=bidirectional) for mask in panels]
    head["source_support"] = counts.tolist()
    return head


def load_rule(rule):
    reverse = rule.get("reverse_threshold")
    state = tuple(np.asarray(value, dtype=np.float64) for value in rule["state"])
    if (tuple(x.shape for x in state) != ((128,), (128,), (129,))
            or not all(np.isfinite(x).all() for x in state) or np.any(state[1] <= 0)
            or not np.isfinite(rule["threshold"]) or rule["threshold"] < 0
            or (reverse is not None and (not np.isfinite(reverse) or reverse > 0))):
        raise ValueError("Invalid gain head parameters")
    return state, rule["threshold"], reverse


class AcetaldehydeGainHead:
    def __init__(self, core, head):
        self.core, self.meta, self.head = core, core.meta, head
        self.ethanol, self.acetaldehyde = (self.meta["classes"].index(name)
                                          for name in ("Ethanol", "Acetaldehyde"))
        self.rules = [load_rule(rule) for rule in (head, *head.get("confirmations", ()))]

    def predict(self, x):
        result = self.core.predict(x)
        predicted = result.argmax(axis=1)
        eligible_mask = predicted == self.ethanol
        if self.rules[0][2] is not None:
            eligible_mask |= predicted == self.acetaldehyde
        eligible = np.flatnonzero(eligible_mask)
        if not len(eligible):
            return result
        features = gain_invariant_features(x[eligible])
        can_forward = predicted[eligible] == self.ethanol
        can_reverse = predicted[eligible] == self.acetaldehyde
        for state, threshold, reverse_threshold in self.rules:
            score = _score(features, state)
            can_forward &= score > threshold
            can_reverse &= (score < reverse_threshold if reverse_threshold is not None else False)
        forward = eligible[can_forward]
        reverse = eligible[can_reverse]
        if len(forward) or len(reverse):
            # Keep an exact pair decision even when the incumbent probabilities tie.
            result = result.copy()
            result[forward] = 0
            result[forward, self.acetaldehyde] = 1
            result[reverse] = 0
            result[reverse, self.ethanol] = 1
        return result


def save_head(path, core_path, head):
    model = {"rule": RULE, "core": str(core_path.resolve()),
             "core_sha256": checkpoint_digest(core_path), "head": head}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(model, stream, sort_keys=True, indent=2, allow_nan=False)


def load_head(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    core = Path(model["core"])
    if model["rule"] != RULE or checkpoint_digest(core) != model["core_sha256"]:
        raise ValueError("Gain head artifact does not match its immutable core")
    canonical = {key: value for key, value in model.items() if key != "core"}
    digest = "sha256:" + hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return AcetaldehydeGainHead(Model.load(core), model["head"]), digest
