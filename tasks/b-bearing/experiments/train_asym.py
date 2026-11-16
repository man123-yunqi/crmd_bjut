"""非对称损失训练：对高估（预测 RUL > 真值）施加更大惩罚 + L2 + 最优保存。

从 round-widen/checkpoint.npz（加宽96、身份目标）继续训练。
--asym: 高估样本的损失权重倍数，默认 1.0（对称 MSE），>1 表示高估罚更重。

评估额外输出 mean_overestimate / mean_underestimate / overestimate_ratio，
用于直接观察"高估"是否被压下来。
"""
import argparse, json, math, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset


def detailed_eval(model, data):
    pred = model.predict(data["x"])
    err = pred - data["y"]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    over = err > 0.0
    mean_over = float(err[over].mean()) if over.any() else 0.0
    mean_under = float((-err[~over]).mean()) if (~over).any() else 0.0
    over_ratio = float(over.mean())
    return {"rmse": rmse, "mae": mae, "mean_overestimate": mean_over,
            "mean_underestimate": mean_under, "overestimate_ratio": over_ratio}


def save_model(model, path):
    path = Path(path)
    if path.exists():
        path.unlink()
    model.save(path)


def train_one_epoch(model, x_norm, target, weight_decay, asym):
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
    order = rng.permutation(len(x_norm))
    loss_sum = 0.0
    for start in range(0, len(order), model.meta["batch_size"]):
        indices = order[start:start + model.meta["batch_size"]]
        batch, expected = x_norm[indices], target[indices]
        hidden, logits = model.forward(batch)
        error = logits[:, 0] - expected
        w = np.where(error > 0.0, asym, 1.0)  # 高估权重更高
        loss_sum += float(np.sum(w * error ** 2))
        delta = (2.0 * w * error / len(indices))[:, None]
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
    ap.add_argument("--source", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--asym", type=float, default=1.0, help="高估惩罚倍数，>1 表示高估罚更重")
    ap.add_argument("--output", required=True)
    ap.add_argument("--stage-id", default="asym")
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

    model.meta["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        model.meta["batch_size"] = args.batch_size

    x_norm = model.normalized(train["x"])
    target = (train["y"] - model.meta["target_mean"]) / model.meta["target_scale"]

    parent_sha = checkpoint_digest(args.source)
    val_before = detailed_eval(model, val)

    output.mkdir(parents=True)
    best_dir = output / "best"
    best_dir.mkdir()
    best_rmse = val_before["rmse"]
    best = dict(val_before)
    best_epoch = 0
    save_model(model, best_dir / "checkpoint.npz")

    records = []
    started = time.monotonic()
    for _ in range(args.epochs):
        loss = train_one_epoch(model, x_norm, target, args.weight_decay, args.asym)
        cur = detailed_eval(model, val)
        records.append({"stage_id": args.stage_id, "seed": model.meta["seed"],
                        "epoch": model.meta["epochs"], "step": model.meta["steps"],
                        "loss": loss, "validation": cur})
        if cur["rmse"] < best_rmse:
            best_rmse = cur["rmse"]
            best = dict(cur)
            best_epoch = model.meta["epochs"]
            save_model(model, best_dir / "checkpoint.npz")
    duration = time.monotonic() - started

    save_model(model, output / "checkpoint.npz")
    val_after = records[-1]["validation"]

    report = {
        "format": "contest.cpu-train-asym.v1",
        "task": "regression",
        "stage_id": args.stage_id,
        "parent_checkpoint_sha256": parent_sha,
        "hidden": model.meta["hidden"],
        "parameter_count": model.meta["parameter_count"],
        "learning_rate": model.meta["learning_rate"],
        "batch_size": model.meta["batch_size"],
        "weight_decay": args.weight_decay,
        "asym": args.asym,
        "validation_before": val_before,
        "validation_after": val_after,
        "validation_best": {"epoch": best_epoch, **best},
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
