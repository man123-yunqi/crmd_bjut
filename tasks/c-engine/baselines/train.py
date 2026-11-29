"""Train or continue a CPU baseline from public train/validation JSONL only."""
import re
import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    import resource
except ImportError:  # pragma: no cover - Windows development hosts
    resource = None


def _peak_memory_kb():
    if resource is None:
        return None
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

try:
    from .model import Model, blend_from_meta, checkpoint_digest, _THREADS, _encode_target
    from .data import read_dataset, sha256
except ImportError:
    from model import Model, blend_from_meta, checkpoint_digest, _THREADS, _encode_target
    from data import read_dataset, sha256
import numpy as np

ROOT = Path(__file__).resolve().parent


def _fit_condition_normalization(x, seed=42, clusters=6, sample=20000, iterations=25, columns="settings"):
    """Deterministic k-means over the operating-condition columns, then per-cluster sensor statistics."""
    x = np.asarray(x, dtype=np.float64)
    if columns == "settings":
        raw = x[:, -3:]
        settings_mean = raw.mean(axis=0)
        settings_std = raw.std(axis=0)
        settings_std = np.where(settings_std > 0, settings_std, 1.0)
        settings = (raw - settings_mean) / settings_std
    elif columns == "prefix3":
        settings = x[:, :3]
        settings_mean = None
        settings_std = None
    else:
        raise ValueError("unsupported condition columns")
    rng = np.random.default_rng(seed)
    subset = settings if len(settings) <= sample else settings[rng.choice(len(settings), sample, replace=False)]
    centers = [subset[rng.integers(len(subset))]]
    while len(centers) < clusters:
        distances = np.min(((subset[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
        if not np.isfinite(distances).all() or distances.sum() <= 0:
            centers.append(subset[rng.integers(len(subset))])
            continue
        centers.append(subset[rng.choice(len(subset), p=distances / distances.sum())])
    centers = np.asarray(centers, dtype=np.float64)
    labels = None
    for _ in range(iterations):
        labels = ((settings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        for index in range(clusters):
            members = labels == index
            if members.any():
                centers[index] = settings[members].mean(axis=0)
    labels = ((settings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    sensor_mean = np.zeros((clusters, 21))
    sensor_std = np.ones((clusters, 21))
    sensor_block = x[:, :21] if columns == "settings" else x[:, 3:]
    for index in range(clusters):
        members = labels == index
        if int(members.sum()) < 2:
            raise ValueError("condition cluster has too few training rows")
        block = sensor_block[members]
        sensor_mean[index] = block.mean(axis=0)
        std = block.std(axis=0)
        std[std < 1e-12] = 1.0
        sensor_std[index] = std
    return centers, sensor_mean, sensor_std, settings_mean, settings_std


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def blend_confidence_from_train(x, model, min_support=20, q_low=0.95, q_high=0.999):
    """Training-side support counts and distance quantiles for the confidence taper."""
    cond = model.condition
    if cond is None:
        raise ValueError("blend confidence requires condition normalization")
    x = np.asarray(x, dtype=np.float64)
    if cond["columns"] == "settings":
        base = (x[:, -3:] - cond["settings_mean"]) / cond["settings_std"]
    else:
        base = x[:, :3]
    d2 = ((base[:, None, :] - cond["centers"][None, :, :]) ** 2).sum(axis=2)
    labels = d2.argmin(axis=1)
    distance = np.sqrt(d2[np.arange(len(x)), labels])
    support = np.bincount(labels, minlength=len(cond["centers"])).astype(np.int64)
    low = float(np.quantile(distance, q_low))
    high = float(np.quantile(distance, q_high))
    if not high > low:
        high = low + 1e-12
    return {"method": "distance_taper", "q_low": low, "q_high": high,
            "min_support": int(min_support), "support": support.tolist()}


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              target_transform="none", target_calibration="none", condition_normalize="none",
              condition_clusters=6, condition_columns="settings", parent_blend_alpha=None,
              blend_confidence="none", blend_taper_low=None, blend_taper_high=None,
              blend_minimum_alpha=0.0, predict_cap_percentile=None, predict_cap=None,
              condition_cap_quantile=None, preprocess_once=False, validation_every=1):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"], target_transform=target_transform)
    parent_model = Model.load(resume) if (resume and parent_blend_alpha is not None) else None
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    validation_before = metrics(model, validation)
    switched = model.meta.get("target_transform", "none") != target_transform
    if switched:
        model.meta["target_transform"] = target_transform
        if model.meta["task"] == "regression":
            encoded = _encode_target(train["y"], target_transform)
            model.meta["target_mean"] = float(encoded.mean())
            model.meta["target_scale"] = max(float(encoded.std()), 1.0)
    model.meta["profile"] = config["profile"]
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    if target_calibration not in ("none", "linear_holdout"):
        raise ValueError("unsupported target calibration")
    if condition_normalize not in ("none", "kmeans6"):
        raise ValueError("unsupported condition normalization")
    if isinstance(condition_clusters, bool) or not isinstance(condition_clusters, int) or not 2 <= condition_clusters <= 32:
        raise ValueError("condition clusters must be an integer in [2, 32]")
    condition_switched = False
    if condition_normalize == "kmeans6":
        if model.meta["task"] != "regression" or len(model.meta["paths"]) != 24:
            raise ValueError("condition normalization requires the 24-feature regression schema")
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(train["x"], clusters=condition_clusters, columns=condition_columns)
        condition_switched = model.meta.get("condition_normalization") is None
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(train["ids"]), columns=condition_columns,
                                        settings_mean=settings_mean, settings_std=settings_std)
    blend_switched = False
    blend_method = "inherited_anchor" if model.blend is not None else "none"
    if blend_minimum_alpha and (parent_blend_alpha is None or blend_confidence != "prediction"):
        raise ValueError("minimum blend weight requires a prediction taper")
    if parent_blend_alpha is not None:
        if isinstance(parent_blend_alpha, bool) or not isinstance(parent_blend_alpha, (int, float)) or not 0 < parent_blend_alpha <= 1:
            raise ValueError("parent blend weight must be in (0, 1]")
        if parent_model is None:
            raise ValueError("parent blend requires a resumable parent checkpoint")
        if blend_confidence not in ("none", "distance", "prediction"):
            raise ValueError("unsupported blend confidence")
        inherited = parent_model.meta.get("parent_blend")
        if inherited is not None:
            # The parent is already anchored: reuse its anchor instead of nesting a
            # second anchor, which would compare against the wrong parent product.
            model.meta["parent_blend"] = inherited
            model.blend = blend_from_meta(model.meta)
            blend_method = "inherited_anchor"
        else:
            confidence = None
            if blend_confidence == "distance":
                confidence = blend_confidence_from_train(train["x"], model)
            elif blend_confidence == "prediction":
                if blend_taper_low is None or blend_taper_high is None:
                    raise ValueError("prediction taper requires low and high bounds")
                low, high = float(blend_taper_low), float(blend_taper_high)
                if not (0 < low < high) or not math.isfinite(low) or not math.isfinite(high):
                    raise ValueError("prediction taper bounds must satisfy 0 < low < high")
                confidence = {"method": "prediction_taper", "t_low": low, "t_high": high,
                              "minimum_alpha": blend_minimum_alpha}
            blend_switched = model.meta.get("parent_blend") is None
            model.set_parent_blend(parent_model, float(parent_blend_alpha), confidence=confidence)
            blend_method = "parent_anchor"
    elif blend_confidence != "none":
        raise ValueError("blend confidence requires a parent blend")
    cap_switched = False
    cap_options = sum(value is not None for value in (predict_cap, predict_cap_percentile, condition_cap_quantile))
    if cap_options > 1:
        raise ValueError('global, percentile and condition prediction caps are mutually exclusive')
    if predict_cap is not None:
        if isinstance(predict_cap, bool) or not isinstance(predict_cap, (int, float)) or not np.isfinite(predict_cap) or predict_cap <= 0:
            raise ValueError('predict cap must be a positive finite number')
        if model.meta['task'] != 'regression':
            raise ValueError('predict cap requires a regression target')
        cap_switched = model.meta.get('predict_cap') is None
        model.set_predict_cap(float(predict_cap))
    elif predict_cap_percentile is not None:
        if isinstance(predict_cap_percentile, bool) or not isinstance(predict_cap_percentile, (int, float)) or not 0 < predict_cap_percentile <= 100:
            raise ValueError("predict cap percentile must be in (0, 100]")
        if model.meta["task"] != "regression":
            raise ValueError("predict cap requires a regression target")
        cap_switched = model.meta.get("predict_cap") is None
        model.set_predict_cap(float(np.percentile(train["y"], float(predict_cap_percentile))))
    condition_cap_switched = False
    inherited_condition_cap = model.condition_cap
    if condition_cap_quantile is None and inherited_condition_cap is not None:
        # Continuation inherits the method but refreshes ceilings from this round's train split.
        condition_cap_quantile = inherited_condition_cap["quantile"]
    if condition_cap_quantile is not None:
        if (isinstance(condition_cap_quantile, bool)
                or not isinstance(condition_cap_quantile, (int, float))
                or not np.isfinite(condition_cap_quantile) or not 0 < condition_cap_quantile <= 1):
            raise ValueError("condition cap quantile must be in (0, 1]")
        if model.meta["task"] != "regression" or model.condition is None:
            raise ValueError("condition prediction cap requires regression condition normalization")
        labels = model.condition_labels(train["x"])
        caps = [float(np.quantile(train["y"][labels == index], condition_cap_quantile))
                for index in range(len(model.condition["centers"]))]
        condition_cap_switched = model.condition_cap is None
        model.set_condition_predict_cap(condition_cap_quantile, caps, len(train["ids"]))
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    if type(validation_every) is not int or validation_every < 0:
        raise ValueError("validation interval must be a nonnegative integer")
    prepare_started = time.monotonic()
    prepared = model.prepare(train["x"], train["y"]) if preprocess_once else None
    preprocess_seconds = time.monotonic() - prepare_started
    started = time.monotonic()
    validation_seconds = 0.0
    records = []
    for epoch_index in range(count):
        if prepared is None:
            loss = model.fit(train["x"], train["y"], 1)[0]
        else:
            loss = model.fit_prepared(prepared[0], prepared[1], 1)[0]
        compute_validation = (validation_every == 0 and epoch_index == count - 1) or \
            (validation_every > 0 and ((epoch_index + 1) % validation_every == 0 or epoch_index == count - 1))
        record = {"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                  "validation_computed": compute_validation}
        if compute_validation:
            validation_started = time.monotonic()
            record["validation"] = metrics(model, validation)
            validation_seconds += time.monotonic() - validation_started
        records.append(record)
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    if target_calibration == "linear_holdout" and model.meta["task"] == "regression":
        units = [int(re.search(r"_u(\d+)_", identity).group(1)) if re.search(r"_u(\d+)_", identity) else None
                 for identity in train["ids"]]
        if any(unit is None for unit in units):
            raise ValueError("target calibration requires unit identifiers in sample IDs")
        holdout = np.array([unit % 4 == 0 for unit in units])
        if int(holdout.sum()) < 1000:
            raise ValueError("target calibration holdout is too small")
        predicted = model.predict(train["x"][holdout])
        design = np.c_[predicted, np.ones(len(predicted))]
        slope, intercept = np.linalg.lstsq(design, train["y"][holdout], rcond=None)[0]
        model.meta["target_calibration"] = {"method": "linear_holdout", "slope": float(slope),
                                            "intercept": float(intercept), "rows": int(holdout.sum())}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"], "target_transform": model.meta.get("target_transform", "none"), "target_transform_switched": switched, "target_calibration": model.meta.get("target_calibration"),
                  "condition_normalization": None if model.condition is None else {
                      "method": model.condition["method"], "columns": model.condition["columns"], "clusters": int(len(model.condition["centers"])),
                      "rows": int(model.condition["rows"])},
                  "condition_normalization_switched": condition_switched,
                  "parent_blend": None if model.blend is None else {
                      "alpha": model.blend["alpha"], "method": blend_method,
                      "confidence": None if model.blend.get("confidence") is None else {
                          key: (value.tolist() if isinstance(value, np.ndarray) else value)
                          for key, value in model.blend["confidence"].items()}},
                  "parent_blend_switched": blend_switched,
                  "predict_cap": model.cap,
                  "predict_cap_percentile": predict_cap_percentile,
                  "predict_cap_switched": cap_switched,
                  "condition_predict_cap": None if model.condition_cap is None else {
                      "method": model.condition_cap["method"],
                      "quantile": model.condition_cap["quantile"],
                      "caps": model.condition_cap["caps"].tolist(),
                      "rows": model.condition_cap["rows"]},
                  "condition_cap_switched": condition_cap_switched,
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "preprocess_seconds": preprocess_seconds,
                  "validation_seconds": validation_seconds, "loop_seconds": duration,
                  "preprocess_once": bool(preprocess_once), "validation_every": int(validation_every),
                  "peak_memory_kb": _peak_memory_kb(),
                  "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": metrics(model, validation),
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "condition_wise_sensor_mean_std" if model.condition is not None else "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    parser.add_argument("--target-transform", choices=("none", "sqrt", "log1p"), default="none", help="Optional regression target transform; default off")
    parser.add_argument("--target-calibration", choices=("none", "linear_holdout"), default="none", help="Optional post-hoc linear calibration fitted on held-out training engines; default off")
    parser.add_argument("--condition-normalize", choices=("none", "kmeans6"), default="none", help="Optional operating-condition sensor normalization (k-means clusters on the first 3 feature columns, statistics from train only); default off")
    parser.add_argument("--condition-clusters", type=int, default=6, help="Number of k-means clusters for --condition-normalize (2..32, default 6)")
    parser.add_argument("--condition-columns", choices=("prefix3", "settings"), default="settings", help="Feature columns used for condition clustering: settings (default) uses the trailing 3 settings columns with standardized distance; prefix3 keeps the legacy first-three-columns behaviour")
    parser.add_argument("--parent-blend-alpha", type=float, default=None, help="Optional conservative anchor to the parent network; alpha in (0, 1] is the weight on the new model; default off")
    parser.add_argument("--blend-confidence", choices=("none", "distance", "prediction"), default="none", help="Optional per-row taper of the parent-blend weight (distance: far-from-cluster rows fall back to the parent; prediction: high predicted RUL falls back); requires --condition-normalize and --parent-blend-alpha; default off")
    parser.add_argument("--blend-taper-low", type=float, default=None, help="Prediction taper start (cycles): full candidate weight below this value")
    parser.add_argument("--blend-taper-high", type=float, default=None, help="Prediction taper end (cycles): minimum candidate weight above this value")
    parser.add_argument("--blend-minimum-alpha", type=float, default=0.0,
                        help="Minimum candidate weight for prediction taper")
    parser.add_argument("--predict-cap", type=float, default=None, help="Optional absolute RUL prediction cap (cycles)")
    parser.add_argument("--predict-cap-percentile", type=float, default=None, help="Optional RUL prediction ceiling taken from this percentile of training targets (0, 100]; default off")
    parser.add_argument("--condition-cap-quantile", type=float, default=None, help="Per-condition RUL ceilings from this quantile of training targets (0, 1]; requires condition normalization; default off and inherited on continuation")
    parser.add_argument("--preprocess-once", action="store_true", help="Normalize features and encode targets once before the epoch loop; identical update path, default off")
    parser.add_argument("--validation-every", type=int, default=1, help="Compute full validation metrics every N epochs (0 = only the last epoch); the final validation is always computed; default 1")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    if args.validation_every < 0:
        parser.error("validation interval must be nonnegative")
    if args.parent_blend_alpha is not None and not 0 < args.parent_blend_alpha <= 1:
        parser.error("parent blend alpha must be in (0, 1]")
    if args.blend_confidence != "none":
        if args.parent_blend_alpha is None:
            parser.error("blend confidence requires --parent-blend-alpha")
        if args.condition_normalize == "none":
            parser.error("blend confidence requires --condition-normalize")
        if args.blend_confidence == "prediction":
            if args.blend_taper_low is None or args.blend_taper_high is None:
                parser.error("prediction taper requires --blend-taper-low and --blend-taper-high")
            if not 0 < args.blend_taper_low < args.blend_taper_high:
                parser.error("taper bounds must satisfy 0 < low < high")
    if args.predict_cap_percentile is not None and not 0 < args.predict_cap_percentile <= 100:
        parser.error("predict cap percentile must be in (0, 100]")
    if args.condition_cap_quantile is not None and not 0 < args.condition_cap_quantile <= 1:
        parser.error("condition cap quantile must be in (0, 1]")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance, target_transform=args.target_transform, target_calibration=args.target_calibration,
        condition_normalize=args.condition_normalize,
        condition_clusters=args.condition_clusters, condition_columns=args.condition_columns,
        parent_blend_alpha=args.parent_blend_alpha, blend_confidence=args.blend_confidence,
        blend_taper_low=args.blend_taper_low, blend_taper_high=args.blend_taper_high,
        blend_minimum_alpha=args.blend_minimum_alpha,
        predict_cap_percentile=args.predict_cap_percentile, predict_cap=args.predict_cap,
        condition_cap_quantile=args.condition_cap_quantile,
        preprocess_once=args.preprocess_once, validation_every=args.validation_every)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
