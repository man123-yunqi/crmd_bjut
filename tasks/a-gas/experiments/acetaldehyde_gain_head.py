"""Ethanol/acetaldehyde correction using within-sensor gain invariants."""

import hashlib
import json
from pathlib import Path

from controlled_resume import Model, checkpoint_digest, np
from baselines.pair_head import standardize_features
from baselines.within_sensor_head import _fit_linear, _score, within_sensor_features

RULE = "task-a/acetaldehyde-gain/v2"
FOLDS = 4
MIN_PER_CLASS = 3 * FOLDS
ENVELOPE_QUANTILE = 0.90
ENVELOPE_SCALE_FLOOR = 0.10
RIVAL_GASES = ("Acetone", "Ammonia")


class InsufficientEvidence(ValueError):
    pass


def gain_invariant_features(x):
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 128 or not np.isfinite(values).all():
        raise ValueError("Expected finite, 128-feature sensor rows")
    groups = values.reshape(-1, 16, 8)
    divisor = np.max(np.abs(groups), axis=2, keepdims=True)
    ratios = np.divide(groups, divisor, out=np.zeros_like(groups), where=divisor > 0)
    ratios *= 10
    return np.arcsinh(ratios, out=ratios).reshape(-1, 128)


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


def envelope_centers(rows, count):
    center = rows.mean(axis=0)
    scale = np.maximum(rows.std(axis=0), ENVELOPE_SCALE_FLOOR)
    if count == 1:
        return center[None, :], scale
    # Split the observed class along its largest standardized variation.
    _, _, axes = np.linalg.svd((rows - center) / scale, full_matrices=False)
    order = np.argsort(((rows - center) / scale) @ axes[0], kind="stable")
    return np.array([rows[cluster].mean(axis=0) for cluster in np.array_split(order, count)]), scale


def envelope_distance(rows, centers, scale):
    return np.minimum.reduce([np.mean(np.square((rows - center) / scale), axis=1) for center in centers])


def peak_distance(rows, centers, scale):
    return np.minimum.reduce([np.max(np.abs((rows - center) / scale), axis=1) for center in centers])


def finite_sample_limit(distances):
    sample_count = len(distances)
    rank = min(sample_count, int(np.ceil((sample_count + 1) * ENVELOPE_QUANTILE)))
    return float(np.partition(distances, rank - 1)[rank - 1])


def support_envelope(features, folds, count, *, extend_support=False):
    """Calibrate distances to aggregate source prototypes on disjoint folds."""
    centers, scales, limits = [], [], []
    extended_limits, peak_limits = [], []
    for group in folds:
        distances, peaks = [], []
        for i, held in enumerate(group):
            train = np.concatenate(group[:i] + group[i + 1:])
            prototypes, scale = envelope_centers(features[train], count)
            distances.extend(envelope_distance(features[held], prototypes, scale))
            if extend_support:
                peaks.extend(peak_distance(features[held], prototypes, scale))
        prototypes, scale = envelope_centers(features[np.concatenate(group)], count)
        centers.append(prototypes.tolist())
        scales.append(scale.tolist())
        limits.append(float(np.quantile(distances, ENVELOPE_QUANTILE)))
        if extend_support:
            extended_limits.append(finite_sample_limit(distances))
            peak_limits.append(finite_sample_limit(peaks))
    envelope = {"centers": centers, "scales": scales, "limits": limits, "quantile": ENVELOPE_QUANTILE}
    if extend_support:
        envelope.update(extended_limits=extended_limits, peak_limits=peak_limits)
    return envelope


def fit_rival_head(x, y, classes):
    """Fit independent multiclass evidence with equal total weight per gas."""
    counts = np.bincount(y, minlength=len(classes))
    if not set(RIVAL_GASES) <= set(classes) or counts.min() < MIN_PER_CLASS:
        return None
    features = within_sensor_features(x)
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), ENVELOPE_SCALE_FLOOR)
    design = np.c_[np.ones(len(y)), standardize_features(features, mean, scale)]
    weights = len(y) / (len(classes) * counts[y])
    penalty = np.diag(np.r_[0, np.ones(features.shape[1])])
    weighted = design.T * weights
    coefficients = np.linalg.solve(weighted @ design + penalty, weighted @ np.eye(len(classes))[y])
    return [mean.tolist(), scale.tolist(), coefficients.tolist()]


def fit_head(x, y, classes, *, bidirectional=False, consensus=False, envelope_centroids=0,
             extend_support=False, confirm_rivals=False):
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
    if envelope_centroids:
        head["support_envelope"] = support_envelope(features, folds, envelope_centroids,
                                                    extend_support=extend_support)
        if extend_support:
            head["envelope_calibration"] = "finite_sample_order_statistic"
            if confirm_rivals:
                rival = fit_rival_head(x, y, classes)
                if rival is not None:
                    head["rival_head"] = rival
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
    def __init__(self, core, head, *, shared_projection=True):
        self.core, self.meta, self.head = core, core.meta, head
        self.ethanol, self.acetaldehyde = (self.meta["classes"].index(name)
                                          for name in ("Ethanol", "Acetaldehyde"))
        self.rules = [load_rule(rule) for rule in (head, *head.get("confirmations", ()))]
        self.shared_projection = shared_projection and self._has_shared_scaling()
        self.envelope = None
        self.extension = None
        self.rival = None
        if "support_envelope" in head:
            envelope = head["support_envelope"]
            center, scale, limit = (np.asarray(envelope[key], dtype=np.float64)
                                    for key in ("centers", "scales", "limits"))
            if center.shape == (2, 128):
                center = center[:, None, :]
            if (center.shape not in ((2, 1, 128), (2, 2, 128)) or scale.shape != (2, 128) or limit.shape != (2,)
                    or not all(np.isfinite(value).all() for value in (center, scale, limit))
                    or np.any(scale <= 0) or np.any(limit < 0)):
                raise ValueError("Invalid source support envelope")
            self.envelope = center, scale, limit
            if "extended_limits" in envelope or "peak_limits" in envelope:
                extended = np.asarray(envelope.get("extended_limits"), dtype=np.float64)
                peak = np.asarray(envelope.get("peak_limits"), dtype=np.float64)
                if (extended.shape != (2,) or peak.shape != (2,) or not np.isfinite(extended).all()
                        or not np.isfinite(peak).all() or np.any(extended < limit) or np.any(peak < 0)):
                    raise ValueError("Invalid source support extension")
                self.extension = extended, peak
                self.other_classes = [i for i in range(len(self.meta["classes"]))
                                      if i not in (self.ethanol, self.acetaldehyde)]
        if "rival_head" in head:
            classes = self.meta["classes"]
            state = tuple(np.asarray(value, dtype=np.float64) for value in head["rival_head"])
            if (self.extension is None or not set(RIVAL_GASES) <= set(classes)
                    or tuple(item.shape for item in state) != ((128,), (128,), (129, len(classes)))
                    or not all(np.isfinite(item).all() for item in state) or np.any(state[1] <= 0)):
                raise ValueError("Invalid rival head parameters")
            self.rival = state
            self.rival_indices = [classes.index(name) for name in RIVAL_GASES]

    def _has_shared_scaling(self):
        mean, scale, _ = self.rules[0][0]
        for (panel_mean, panel_scale, coefficients), _, _ in self.rules[1:]:
            used = coefficients[1:] != 0
            if not (np.array_equal(panel_mean[used], mean[used]) and np.array_equal(panel_scale[used], scale[used])):
                return False
        return True

    def predict(self, x):
        return self.apply(x, self.core.predict(x))

    def apply(self, x, result):
        """Apply a correction to probabilities from this head's fixed core."""
        predicted = result.argmax(axis=1)
        eligible_mask = predicted == self.ethanol
        if self.rules[0][2] is not None:
            eligible_mask |= predicted == self.acetaldehyde
        eligible = np.flatnonzero(eligible_mask)
        if not len(eligible):
            return result
        features = gain_invariant_features(x[eligible])
        if self.shared_projection:
            mean, scale, _ = self.rules[0][0]
            standardized = standardize_features(features, mean, scale)
        can_forward = predicted[eligible] == self.ethanol
        can_reverse = predicted[eligible] == self.acetaldehyde
        rival_rows = None
        for state, threshold, reverse_threshold in self.rules:
            coefficients = state[2]
            score = (coefficients[0] + standardized @ coefficients[1:]
                     if self.shared_projection else _score(features, state))
            can_forward &= score > threshold
            can_reverse &= (score < reverse_threshold if reverse_threshold is not None else False)
        if self.envelope is not None:
            centers, scales, limits = self.envelope
            for allowed, target in ((can_forward, 1), (can_reverse, 0)):
                chosen = np.flatnonzero(allowed)
                if len(chosen):
                    distance = envelope_distance(features[chosen], centers[target], scales[target])
                    supported = distance <= limits[target]
                    if self.extension is not None:
                        extended, peak = self.extension
                        near = np.flatnonzero(~supported & (distance <= extended[target]))
                        if len(near):
                            probabilities = result[eligible[chosen[near]]]
                            pair = probabilities[:, self.ethanol] + probabilities[:, self.acetaldehyde]
                            if self.other_classes:
                                other = probabilities[:, self.other_classes].max(axis=1)
                                near = near[pair >= 2 * other]
                            supported[near] = peak_distance(
                                features[chosen[near]], centers[target], scales[target]
                            ) <= peak[target]
                            if self.rival is not None and target == 1:
                                rival_rows = eligible[chosen[near[supported[near]]]]
                    allowed[chosen] = supported
        forward = eligible[can_forward]
        reverse = eligible[can_reverse]
        if len(forward) or len(reverse):
            # Keep an exact pair decision even when the incumbent probabilities tie.
            result = result.copy()
            result[forward] = 0
            result[forward, self.acetaldehyde] = 1
            result[reverse] = 0
            result[reverse, self.ethanol] = 1
            if rival_rows is not None and len(rival_rows):
                mean, scale, coefficients = self.rival
                projected = standardize_features(within_sensor_features(x[rival_rows]), mean, scale)
                labels = (coefficients[0] + projected @ coefficients[1:]).argmax(axis=1)
                accept = np.isin(labels, self.rival_indices)
                rows = rival_rows[accept]
                result[rows] = 0
                result[rows, labels[accept]] = 1
        return result


def save_head(path, core_path, head):
    model = {"rule": RULE, "core": str(core_path.resolve()),
             "core_sha256": checkpoint_digest(core_path), "head": head}
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(model, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def load_head(path, *, shared_projection=True):
    model = json.loads(path.read_text(encoding="utf-8"))
    core = Path(model["core"])
    if model["rule"] != RULE or checkpoint_digest(core) != model["core_sha256"]:
        raise ValueError("Gain head artifact does not match its immutable core")
    canonical = {key: value for key, value in model.items() if key != "core"}
    digest = "sha256:" + hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return AcetaldehydeGainHead(Model.load(core), model["head"], shared_projection=shared_projection), digest
