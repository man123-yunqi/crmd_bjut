"""log1p 目标变换 + L2 正则 + 最优 checkpoint 保存。

从 round-widen/checkpoint.npz（加宽96、原始 RUL 目标）迁移：
- 保留 w1/b1（特征提取，与目标无关）
- 重初始化 w2/b2（输出层，目标从 RUL 变为 log1p(RUL)）
- 重算 target_mean/target_scale = mean/std of log1p(train_y)
- meta 标记 target_transform=log1p

训练目标为 log1p(RUL)；评估用 expm1 还原成分钟再算 RMSE/MAE。
预测需配合修改后的 predict.py（对 target_transform=log1p 做 expm1）。
"""
import argparse, json, math, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset


def predict_minutes(model, x):
    return np.expm1(model.predict(x))


def rmse_minutes(model, data):
    err = predict_minutes(model, data["x"]) - data["y"]
    return float(np.sqrt(np.mean(err ** 2)))


def mae_minutes(model, data):
    err = predict_minutes(model, data["x"]) - data["y"]
    return float(np.mean(np.abs(err)))


def save_model(model, path):
    path = Path(path)
    if path.exists():
        path.unlink()
    model.save(path)


def train_one_epoch(model, x_norm, target, weight_decay):
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
    order = rng.permutation(len(x_norm))
    loss_sum = 0.0
    for start in range(0, len(order), model.meta["batch_size"]):
        indices = order[start:start + model.meta["batch_size"]]
        batch, expected = x_norm[indices], target[indices]
        hidden, logits = model.forward(batch)
        error = logits[:, 0] - expected
        loss_sum += float(np.sum(error ** 2))
        delta = (2 * error / len(indices))[:, None]
        gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
        hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
        gradients["w1"] = batch.T @ hidden_delta
        gradients["b1"] = hidden_delta.sum(axis=0)
        if weight_decay:
            gradients["w1"] = gradients["w1"] + weight_decay * model.params["w1"]
            gradients["w2"] = gradients["w2"] + weight_decay * model.params["w2"]
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError("nonfinite gradient")
        model.meta["steps"] += 1
        for name, gradient in gradients.items():
            gradient *= min(1.0, 5.0 / max(norm, 1e-12))
            model.first[name] = 0.9 * model.first[name] + 0.1 * gradient
            model.second[name] = 0.999 * model.second[name] + 0.001 * gradient ** 2
            first = model.first[name] / (1 - 0.9 ** model.meta["steps"])
            second = model.second[name] / (1 - 0.999 ** model.meta["steps"])
            model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
        if not all(np.all(np.isfinite(p)) for p in model.params.values()):
            raise ValueError("nonfinite model state")
    model.meta["epochs"] += 1
    return loss_sum / len(x_norm)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="round-widen/checkpoint.npz")
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stage-id", default="log1p")
    args = ap.parse_args()

    output = Path(args.output)
    if output.exists():
        raise ValueError("output directory must be new")

    model = Model.load(args.source)
    if model.meta["task"] != "regression":
        raise ValueError("only regression supported")
    train = read_dataset(args.train, "regression", [])
    val = read_dataset(args.validation, "regression", [], train["paths"])
    if model.meta["paths"] != train["paths"]:
        raise ValueError("feature schema mismatch")
    if set(train["ids"]) & set(val["ids"]):
        raise ValueError("id overlap")

    h = model.meta["hidden"]
    y_log = np.log1p(train["y"])

    rng = np.random.default_rng(model.meta["seed"])
    model.params["w2"] = rng.normal(0.0, math.sqrt(1.0 / h), (h, 1))
    model.params["b2"] = np.zeros((1,))
    for k in model.params:
        model.first[k] = np.zeros_like(model.params[k])
        model.second[k] = np.zeros_like(model.params[k])
    model.meta["epochs"] = 0
    model.meta["steps"] = 0
    model.meta["target_mean"] = float(y_log.mean())
    model.meta["target_scale"] = max(float(y_log.std()), 1.0)
    model.meta["target_transform"] = "log1p"
    model.meta["migrated_from"] = checkpoint_digest(args.source)
    model.meta["migration_note"] = "log1p target; w1/b1 copied, w2/b2 reinit, target stats on log1p(y)"
    model.validate()

    model.meta["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        model.meta["batch_size"] = args.batch_size

    x_norm = model.normalized(train["x"])
    target = (y_log - model.meta["target_mean"]) / model.meta["target_scale"]

    parent_sha = checkpoint_digest(args.source)
    val_before = {"mae": mae_minutes(model, val), "rmse": rmse_minutes(model, val)}

    output.mkdir(parents=True)
    best_dir = output / "best"
    best_dir.mkdir()
    best_rmse = val_before["rmse"]
    best_mae = val_before["mae"]
    best_epoch = 0
    save_model(model, best_dir / "checkpoint.npz")

    records = []
    started = time.monotonic()
    for _ in range(args.epochs):
        loss = train_one_epoch(model, x_norm, target, args.weight_decay)
        cur = {"mae": mae_minutes(model, val), "rmse": rmse_minutes(model, val)}
        records.append({"stage_id": args.stage_id, "seed": model.meta["seed"],
                        "epoch": model.meta["epochs"], "step": model.meta["steps"],
                        "loss": loss, "validation": cur})
        if cur["rmse"] < best_rmse:
            best_rmse = cur["rmse"]
            best_mae = cur["mae"]
            best_epoch = model.meta["epochs"]
            save_model(model, best_dir / "checkpoint.npz")
    duration = time.monotonic() - started

    save_model(model, output / "checkpoint.npz")
    val_after = records[-1]["validation"]

    report = {
        "format": "contest.cpu-train-log1p.v1",
        "profile": model.meta.get("profile"),
        "task": "regression",
        "target_transform": "log1p",
        "stage_id": args.stage_id,
        "parent_checkpoint_sha256": parent_sha,
        "best_checkpoint_sha256": checkpoint_digest(best_dir / "checkpoint.npz"),
        "hidden": model.meta["hidden"],
        "parameter_count": model.meta["parameter_count"],
        "final_epochs": model.meta["epochs"],
        "final_steps": model.meta["steps"],
        "learning_rate": model.meta["learning_rate"],
        "batch_size": model.meta["batch_size"],
        "weight_decay": args.weight_decay,
        "validation_before": val_before,
        "validation_after": val_after,
        "validation_best": {"epoch": best_epoch, "mae": best_mae, "rmse": best_rmse},
        "training_seconds": duration,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (output / "history.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
