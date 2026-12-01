"""Train or continue a CPU baseline from public train/validation JSONL only.

Added B RUL options (all optional; without them behaviour matches the official baseline):
  --hidden INT        widen the hidden layer via Net2Net migration if it differs from the checkpoint
  --log1p             use log(RUL+1) target transform (inverse applied in eval/predict)
  --asym FLOAT        overestimate penalty coefficient (pred > true gets multiplied)
  --weight-decay FLOAT  L2 weight decay on w1/w2
  --rul-bucket-weights LOW MID HIGH  reweight B training targets by training-set tertiles
  --spectral-residual  fit a bounded correction from B training snapshots
  --save-best         also save the checkpoint at the best public-validation epoch
                      (selection bias: chosen on public validation, not an unbiased estimate)
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import shutil
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import read_dataset, sha256
    from .spectral_residual import CORRECTION_FRACTION, RESIDUAL_CAP, validate_schema
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import read_dataset, sha256
    from spectral_residual import CORRECTION_FRACTION, RESIDUAL_CAP, validate_schema
import numpy as np

ROOT = Path(__file__).resolve().parent


def _validate_asym(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"asym must be a finite number, got {value!r}")
    if value < 1.0:
        raise ValueError(f"asym must be >= 1 (overestimate penalty multiplier; 1 means symmetric), got {value}")
    return float(value)


def _validate_weight_decay(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"weight_decay must be a finite number, got {value!r}")
    if value < 0.0:
        raise ValueError(f"weight_decay must be non-negative, got {value}")
    return float(value)


def _rul_weights(targets, bucket_weights):
    ratios = np.asarray(bucket_weights, dtype=float)
    if ratios.shape != (3,) or not np.all(np.isfinite(ratios) & (ratios >= 0.75) & (ratios <= 1.5)):
        raise ValueError("RUL bucket weights must be three finite ratios in [0.75, 1.5]")
    boundaries = np.quantile(targets, [1 / 3, 2 / 3])
    buckets = np.searchsorted(boundaries, targets, side="left")
    weights = ratios[buckets]
    normalized = ratios / weights.mean()
    return normalized[buckets], {
        "target_unit": "minutes",
        "training_tertiles": boundaries.tolist(),
        "training_rows_by_bucket": np.bincount(buckets, minlength=3).tolist(),
        "requested_low_mid_high": ratios.tolist(),
        "normalized_low_mid_high": normalized.tolist(),
    }


def _save_checkpoint(model, path):
    path = Path(path)
    if path.exists():
        path.unlink()
    model.save(path)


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


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              hidden=None, log1p=False, asym=1.0, weight_decay=0.0, save_best=False, selection_path=None,
              units_aux=0.0, rul_bucket_weights=None, spectral_residual=False, sqrt=False, cbrt=False):
    # 参数校验在任何副作用（建目录/加载模型/迁移）之前
    asym = _validate_asym(asym)
    weight_decay = _validate_weight_decay(weight_decay)
    units_aux = _validate_weight_decay(units_aux)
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
    bearing_rul = config["profile"] == "B" and config["task"] == "regression"
    if bearing_rul and config.get("target_unit") != "minutes":
        raise ValueError("B RUL requires target_unit=minutes")
    if rul_bucket_weights is not None and not bearing_rul:
        raise ValueError("RUL bucket weights are only supported for B regression")
    if spectral_residual and not bearing_rul:
        raise ValueError("spectral residual is only supported for B regression")
    if config["profile"] == "B" and config["task"] == "classification":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    sample_weights = weighting = None
    if rul_bucket_weights is not None:
        sample_weights, weighting = _rul_weights(train["y"], rul_bucket_weights)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    selection = read_dataset(selection_path, config["task"], classes, train["paths"]) if selection_path else None
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    if selection is not None and (set(train["ids"]) & set(selection["ids"]) or set(validation["ids"]) & set(selection["ids"])):
        raise ValueError("selection set must not overlap train or validation IDs")
    parent = checkpoint_digest(resume) if resume else None
    parent_state = None
    migration = []
    if resume:
        model = Model.load(resume)
        # 记录真实父状态（任何迁移之前）
        parent_state = {
            "steps": model.meta["steps"],
            "epochs": model.meta["epochs"],
            "hidden": model.meta["hidden"],
            "target_transform": model.meta.get("target_transform", "identity"),
        }
    else:
        model = Model(config["task"], train["paths"], classes, train["x"], train["y"],
                      hidden=hidden if hidden is not None else config["hidden"],
                      seed=config["seed"] if seed is None else seed,
                      learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if bearing_rul and resume and model.meta.get("target_unit") != "minutes":
        raise ValueError("B RUL checkpoint must use minutes")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    # 结构冲突与加宽迁移：显式 --hidden 才允许改宽度
    if resume:
        if hidden is not None:
            if hidden < model.meta["hidden"]:
                raise ValueError(f"cannot shrink hidden width ({model.meta['hidden']} -> {hidden}); only widening is supported")
            if hidden > model.meta["hidden"]:
                old = model.meta["hidden"]
                model = Model.widen(model, hidden)
                migration.append(f"widen {old}->{hidden} (Net2Net: first {old} units copied, new units zero output; Adam reset)")
        else:
            if config["hidden"] != model.meta["hidden"]:
                raise ValueError(f"hidden width conflict: profile declares hidden={config['hidden']} but parent has hidden={model.meta['hidden']}; pass --hidden to migrate explicitly")
    # 目标变换：--log1p / --sqrt 且当前不一致时切换
    if log1p and model.meta.get("target_transform", "identity") != "log1p":
        old = model.meta.get("target_transform", "identity")
        model.set_target_transform("log1p", train["y"])
        migration.append(f"target_transform {old}->log1p (output layer reinit, target stats recomputed; Adam reset)")
    if sqrt and model.meta.get("target_transform", "identity") != "sqrt":
        old = model.meta.get("target_transform", "identity")
        model.set_target_transform("sqrt", train["y"])
        migration.append(f"target_transform {old}->sqrt (output layer reinit, target stats recomputed; Adam reset)")
    if cbrt and model.meta.get("target_transform", "identity") != "cbrt":
        old = model.meta.get("target_transform", "identity")
        model.set_target_transform("cbrt", train["y"])
        migration.append(f"target_transform {old}->cbrt (output layer reinit, target stats recomputed; Adam reset)")
    model.meta["profile"] = config["profile"]
    if bearing_rul:
        model.meta["target_unit"] = "minutes"
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.meta["asym"] = asym
    model.meta["weight_decay"] = weight_decay
    model.meta["units_aux"] = units_aux
    model.meta.pop("rul_weighting", None)
    if weighting is not None:
        model.meta["rul_weighting"] = weighting
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    refit_residual = spectral_residual or "spectral_residual" in model.meta
    if refit_residual:
        validate_schema(train["paths"])
        if model.meta.get("target_transform") != "log1p":
            raise ValueError("spectral residual requires log1p training")
        model.meta.pop("spectral_residual", None)
    started = time.monotonic()
    # --save-best：临时保存验证最优 checkpoint
    best_tmp_path = None
    best_rmse = float("inf")
    best_epoch = None
    best_metrics = None
    if save_best:
        best_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".npz", dir=output.parent)
        best_tmp_path = Path(best_tmp.name)
        best_tmp.close()
    records = []
    for epoch in range(count):
        loss = model.fit(train["x"], train["y"], 1, weight_decay=weight_decay, asym=asym,
                         units_aux=units_aux, sample_weights=sample_weights)[0]
        fitted_residual = refit_residual and (save_best or epoch == count - 1)
        if fitted_residual:
            model.fit_spectral_residual(train["x"], train["y"])
        val_metrics = metrics(model, validation)
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": val_metrics})
        if refit_residual:
            records[-1]["spectral_residual_fitted"] = fitted_residual
        if save_best:
            sel_metrics = metrics(model, selection) if selection is not None else val_metrics
            if sel_metrics["rmse"] < best_rmse:
                best_rmse = sel_metrics["rmse"]
                best_epoch = model.meta["epochs"]
                best_metrics = sel_metrics
                _save_checkpoint(model, best_tmp_path)
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        best_checkpoint_sha = None
        if save_best and best_tmp_path is not None and best_tmp_path.exists():
            best_dir = staging / "best"
            best_dir.mkdir()
            best_path = best_dir / "checkpoint.npz"
            shutil.copyfile(best_tmp_path, best_path)
            best_checkpoint_sha = checkpoint_digest(best_path)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint),
                  "best_checkpoint_sha256": best_checkpoint_sha,
                  "parent_state": parent_state, "migration": migration or ["none"],
                  "initial_steps": initial_steps, "initial_epochs": initial_epochs,
                  "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": records[-1]["validation"],
                  "validation_best": ({"epoch": best_epoch, "mae": best_metrics["mae"], "rmse": best_metrics["rmse"]} if save_best and best_metrics else None),
                  "save_best": save_best,
                  "selection_source": ("training-side selection set" if (save_best and selection is not None) else ("public validation (selection bias)" if save_best else None)),
                  "selection_note": ("best epoch selected on the training-side selection set; public validation used only for final measurement" if (save_best and selection is not None) else ("best epoch selected on the public validation set; this is selection bias, not an unbiased generalization estimate" if save_best else None)),
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"],
                      "target_transform": model.meta.get("target_transform", "identity"),
                      "asym": asym, "weight_decay": weight_decay, "units_aux": units_aux},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py", "spectral_residual.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if bearing_rul:
            report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
        if weighting is not None:
            report["configuration"]["rul_weighting"] = weighting
        if refit_residual:
            report["configuration"]["spectral_residual"] = {"format": model.meta["spectral_residual"]["format"],
                "source_rows": len(train["ids"]), "maximum_correction_minutes": RESIDUAL_CAP * CORRECTION_FRACTION}
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    if best_tmp_path is not None and best_tmp_path.exists():
        try:
            best_tmp_path.unlink()
        except OSError:
            pass
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserves weights, Adam, normalization, seed and epoch for same-structure continuation. Passing --hidden/--log1p triggers an explicit migration that resets optimizer state.")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required only for historical B classification profiles: JSON with status and method")
    parser.add_argument("--hidden", type=int, help="hidden width; Net2Net widen if larger than checkpoint")
    parser.add_argument("--log1p", action="store_true", help="use log(RUL+1) target transform")
    parser.add_argument("--sqrt", action="store_true", help="use sqrt(RUL) target transform")
    parser.add_argument("--cbrt", action="store_true", help="use cbrt(RUL) target transform")
    parser.add_argument("--asym", type=float, default=1.0, help="overestimate penalty coefficient (>=1; 1=symmetric)")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="L2 weight decay (>=0)")
    parser.add_argument("--save-best", action="store_true", help="also save the checkpoint at the best selection epoch")
    parser.add_argument("--selection", help="training-side selection JSONL (held-out bearing) used to pick the best epoch; avoids public-validation selection bias")
    parser.add_argument("--units-aux", type=float, default=0.0, help="original-units (minutes) error auxiliary weight for log1p target mismatch")
    parser.add_argument("--rul-bucket-weights", nargs=3, type=float, metavar=("LOW", "MID", "HIGH"),
                        help="B only, ratios in [0.75, 1.5] for training RUL tertiles")
    parser.add_argument("--spectral-residual", action="store_true", help="fit a capped RUL correction on B training snapshots")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    if args.hidden is not None and not 1 <= args.hidden <= 128:
        parser.error("hidden must be in 1..128")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance,
        hidden=args.hidden, log1p=args.log1p, asym=args.asym, weight_decay=args.weight_decay,
        save_best=args.save_best, selection_path=args.selection, units_aux=args.units_aux,
        rul_bucket_weights=args.rul_bucket_weights, spectral_residual=args.spectral_residual,
        sqrt=args.sqrt, cbrt=args.cbrt)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
