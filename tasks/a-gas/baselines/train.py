"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .pair_head import fit_pair_head
    from .panel_head import fit_panel_head
    from .log_mlp_head import fit_log_mlp_head
    from .ethylene_head import fit_ethylene_head, InsufficientEvidence
    from .within_sensor_head import fit_within_sensor_head, InsufficientEvidence as WithinSensorInsufficientEvidence
    from .data import read_dataset, sha256
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from pair_head import fit_pair_head
    from panel_head import fit_panel_head
    from log_mlp_head import fit_log_mlp_head
    from ethylene_head import fit_ethylene_head, InsufficientEvidence
    from within_sensor_head import fit_within_sensor_head, InsufficientEvidence as WithinSensorInsufficientEvidence
    from data import read_dataset, sha256
import numpy as np

ROOT = Path(__file__).resolve().parent
PAIR_HEAD_MIN_TRAIN_PER_CLASS = 20


def pair_head_source_counts(labels, classes):
    """Count the two source classes by name, regardless of class order."""
    return {name: int(np.count_nonzero(labels == classes.index(name)))
            for name in ("Ethanol", "Acetaldehyde")}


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
              sampling=None, input_noise=None, pair_head=False, ethylene_head=False,
              within_sensor_head=False, head_only=False, panel_head=False, log_mlp_head=False,
              final_validation_only=False):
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
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    if input_noise is not None:
        model.meta["input_noise"] = input_noise
    if sampling is not None:
        if sampling not in ("uniform", "balanced"):
            raise ValueError("sampling must be uniform or balanced")
        model.meta["sampling"] = sampling
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.validate()
    if panel_head and (not head_only or config["profile"] != "A" or not resume
                       or "pair_head" not in model.meta or "ethylene_head" not in model.meta):
        raise ValueError("panel-head requires head-only and an A parent with pair and ethylene corrections")
    if log_mlp_head and (not head_only or config["profile"] != "A"):
        raise ValueError("log-MLP head requires head-only and task A")
    if head_only and (sum(map(bool, (ethylene_head, within_sensor_head, panel_head, log_mlp_head))) != 1
                      or pair_head or epochs not in (None, 0)):
        raise ValueError("head-only requires exactly one requested head and zero MLP epochs")
    count = 0 if head_only else config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 0 <= count <= 10000 or (count == 0 and not head_only):
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    started = time.monotonic()
    pair_head_counts = None
    pair_head_action = "retained_without_refit" if "pair_head" in model.meta else "not_requested"
    if pair_head:
        if config["profile"] != "A":
            raise ValueError("pair head is only defined for task A")
        pair_head_counts = pair_head_source_counts(train["y"], classes)
        if min(pair_head_counts.values()) >= PAIR_HEAD_MIN_TRAIN_PER_CLASS:
            model.meta["pair_head"] = fit_pair_head(train["x"], train["y"], classes)
            model.validate()
            pair_head_action = "fitted_from_current_train"
        else:
            pair_head_action = ("retained_insufficient_source" if "pair_head" in model.meta
                                else "skipped_insufficient_source")
    ethylene_counts = None
    ethylene_action = "retained_without_refit" if "ethylene_head" in model.meta else "not_requested"
    if ethylene_head:
        if config["profile"] != "A":
            raise ValueError("ethylene head is only defined for task A")
        ethylene_counts = {name: int(np.count_nonzero(train["y"] == classes.index(name)))
                           for name in ("Ethanol", "Ethylene")}
        if min(ethylene_counts.values()) >= 20:
            try:
                model.meta["ethylene_head"] = fit_ethylene_head(train["x"], train["y"], classes)
            except InsufficientEvidence:
                if head_only:
                    raise
                ethylene_action = ("retained_insufficient_evidence" if "ethylene_head" in model.meta
                                   else "skipped_insufficient_evidence")
            else:
                model.validate()
                ethylene_action = "fitted_from_current_train"
        else:
            if head_only:
                raise InsufficientEvidence("ethylene head needs at least 20 training rows per class")
            ethylene_action = ("retained_insufficient_source" if "ethylene_head" in model.meta
                               else "skipped_insufficient_source")
    within_counts = None
    within_action = "retained_without_refit" if "within_sensor_head" in model.meta else "not_requested"
    if within_sensor_head:
        if config["profile"] != "A" or "ethylene_head" not in model.meta:
            raise ValueError("within-sensor head requires A and a previous ethylene head")
        within_counts = {name: int(np.count_nonzero(train["y"] == classes.index(name)))
                         for name in ("Ethanol", "Ethylene")}
        try:
            model.meta["within_sensor_head"] = fit_within_sensor_head(train["x"], train["y"], classes)
        except WithinSensorInsufficientEvidence:
            if head_only:
                raise
            within_action = ("retained_insufficient_evidence" if "within_sensor_head" in model.meta
                             else "skipped_insufficient_evidence")
        else:
            model.validate()
            within_action = "fitted_from_current_train"
    if panel_head:
        model.meta["panel_head"] = fit_panel_head(train["x"], train["y"], classes)
        model.meta["panel_head"]["train_sha256"] = train["sha256"]
        model.validate()
    log_action = "retained_without_refit" if "log_mlp_head" in model.meta else "not_requested"
    if log_mlp_head:
        model.meta["log_mlp_head"] = fit_log_mlp_head(
            train["x"], train["y"], classes, model.meta["paths"], seed=model.meta["seed"])
        model.meta["log_mlp_head"]["train_sha256"] = train["sha256"]
        model.validate()
        log_action = "fitted_from_current_train"
    records = []
    if final_validation_only and count:
        # fit() keeps the same epoch-indexed shuffle and Adam steps when called once.
        losses = model.fit(train["x"], train["y"], count)
        steps_per_epoch = (model.meta["steps"] - initial_steps) // count
        for index, loss in enumerate(losses, 1):
            records.append({"epoch": initial_epochs + index,
                            "step": initial_steps + index * steps_per_epoch,
                            "loss": loss, "validation": None})
        records[-1]["validation"] = metrics(model, validation)
    else:
        for _ in range(count):
            loss = model.fit(train["x"], train["y"], 1)[0]
            records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                            "validation": metrics(model, validation)})
    duration = time.monotonic() - started
    validation_after = records[-1]["validation"] if records else metrics(model, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": validation_after,
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "head_only": head_only, "classes": model.meta["classes"],
                      "validation_schedule": "final_only" if final_validation_only else "every_epoch",
                      "sampling": model.meta.get("sampling", "uniform"),
                      "input_noise": model.meta.get("input_noise", 0.0),
                      "pair_head": {"enabled": "pair_head" in model.meta,
                                    "regularization": model.meta.get("pair_head", {}).get("regularization"),
                                    "requested": bool(pair_head), "action": pair_head_action,
                                    "source_counts": pair_head_counts,
                                    "minimum_per_class": PAIR_HEAD_MIN_TRAIN_PER_CLASS if config["profile"] == "A" else None},
                      "ethylene_head": {"enabled": "ethylene_head" in model.meta,
                                        "requested": bool(ethylene_head), "action": ethylene_action,
                                        "source_counts": ethylene_counts, "minimum_per_class": 20,
                                        "format": model.meta.get("ethylene_head", {}).get("format"),
                                        "gate_margin": model.meta.get("ethylene_head", {}).get("gate_margin"),
                                         "source_fold_accuracy": model.meta.get("ethylene_head", {}).get("source_fold_accuracy")},
                      "within_sensor_head": {"enabled": "within_sensor_head" in model.meta,
                                             "requested": bool(within_sensor_head), "action": within_action,
                                             "source_counts": within_counts, "minimum_per_class": 20,
                                             "format": model.meta.get("within_sensor_head", {}).get("format"),
                                             "gate_margin": model.meta.get("within_sensor_head", {}).get("gate_margin"),
                                             "source_fold_accuracy": model.meta.get("within_sensor_head", {}).get("source_fold_accuracy")}},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py", "pair_head.py", "ethylene_head.py", "within_sensor_head.py", "panel_head.py", "log_mlp_head.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if "panel_head" in model.meta:
            report["configuration"]["panel_head"] = {
                "requested": panel_head, "enabled": True,
                "action": "fitted_from_current_train" if panel_head else "retained_without_refit",
                "source_counts": model.meta["panel_head"]["counts"],
                "format": model.meta["panel_head"]["format"]}
        if "log_mlp_head" in model.meta:
            report["configuration"]["log_mlp_head"] = {
                "requested": bool(log_mlp_head), "enabled": True, "action": log_action,
                "source_counts": model.meta["log_mlp_head"]["source_counts"],
                "format": model.meta["log_mlp_head"]["format"],
                "epochs": model.meta["log_mlp_head"]["epochs"],
                "hidden": model.meta["log_mlp_head"]["hidden"],
                "thresholds": model.meta["log_mlp_head"]["thresholds"]}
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
    parser.add_argument("--sampling", choices=("uniform", "balanced"))
    parser.add_argument("--input-noise", type=float)
    parser.add_argument("--pair-head", action="store_true", help="fit A ethanol/acetaldehyde correction on training rows only")
    parser.add_argument("--ethylene-head", action="store_true", help="fit A ethanol/ethylene correction on training rows only")
    parser.add_argument("--within-sensor-head", action="store_true", help="fit A second ethanol/ethylene head from a checkpoint with an ethylene head")
    parser.add_argument("--head-only", action="store_true", help="fit one requested head without updating MLP/Adam")
    parser.add_argument("--panel-head", action="store_true", help="fit four panels for selective ethanol/ethylene correction")
    parser.add_argument("--log-mlp-head", action="store_true", help="fit a source-only signed-log MLP correction head")
    parser.add_argument("--final-validation-only", action="store_true",
                        help="keep epoch losses and run full validation only before and after fixed training")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    args = parser.parse_args()
    if args.epochs is not None and not 0 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance, sampling=args.sampling,
        input_noise=args.input_noise, pair_head=args.pair_head, ethylene_head=args.ethylene_head,
        within_sensor_head=args.within_sensor_head,
        head_only=args.head_only, panel_head=args.panel_head, log_mlp_head=args.log_mlp_head,
        final_validation_only=args.final_validation_only)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
