"""Seed-variance and 4-core timing study for the two leading task C configs.

Trains on ``public/train`` and scores on ``public/validation``, starting from
the sealed seed-42 checkpoint, exactly like ``run_experiments.py``.  The only
difference is that ``model.meta["seed"]`` is overridden per run, so the RNG
stream (and therefore the batch order) changes while the arithmetic stays the
official one.

Run from the repository root (pin BLAS threads for determinism):

    BASELINE_CPU_THREADS=4 taskset -c 0-3 \\
      python3 tasks/c-engine/experiments/seed_variance.py --seeds 42,43,44

Writes ``analysis/seed-variance.json`` and ``analysis/seed-variance.md``.
Pass ``--repeat lr0.001_e100:42`` to train that (variant, seed) twice and
assert the two checkpoints are bit-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tasks" / "c-engine" / "baselines"))

from run_experiments import evaluate, fit, load_validation, read_split  # noqa: E402
from model import Model  # noqa: E402

# name -> (learning rate, epochs, batch size or None)
VARIANTS = {
    "lr0.001_e100": (0.001, 100, None),
    "lr0.001_e60_b64": (0.001, 60, 64),
}


def digest(model: Model) -> str:
    """SHA-256 over the parameter arrays in name order (determinism check)."""
    sha = hashlib.sha256()
    for name in sorted(model.params):
        array = np.ascontiguousarray(model.params[name])
        sha.update(name.encode())
        sha.update(str(array.shape).encode())
        sha.update(array.tobytes())
    return sha.hexdigest()


def train_once(package: Path, variant: str, seed: int, train_x, train_y):
    """Rebuild the model from the sealed checkpoint and train it once."""
    learning_rate, epochs, batch_size = VARIANTS[variant]
    model = Model.load(package / "checkpoint.npz")
    model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.meta["seed"] = int(seed)
    started = time.monotonic()
    losses = fit(model, train_x, train_y, epochs)
    elapsed = time.monotonic() - started
    return model, losses, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--package", default=str(REPO / "竞赛训练包" / "cpu-c-guide-20261110-v1"))
    parser.add_argument("--out", default=str(HERE.parent / "analysis"))
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument(
        "--repeat",
        default="",
        help="variant:seed to train twice for the determinism check, e.g. lr0.001_e100:42",
    )
    args = parser.parse_args()

    package, out = Path(args.package), Path(args.out)
    checkpoint = package / "checkpoint.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing sealed checkpoint: {checkpoint}")
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    unknown = [name for name in variants if name not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s): {', '.join(unknown)}")
    if not seeds:
        raise SystemExit("no seeds requested")
    out.mkdir(parents=True, exist_ok=True)

    threads = os.environ.get("BASELINE_CPU_THREADS", "(auto)")
    train_ids, train_x, train_y = read_split(package, "train")
    ids, x, y, metas = load_validation(package)
    runs: list[dict] = []

    def run(name: str, seed: int) -> dict:
        model, losses, elapsed = train_once(package, name, seed, train_x, train_y)
        result = evaluate(model, x, y, metas)
        metrics = result["metrics"]
        row = {
            "variant": name,
            "seed": int(seed),
            "epochs": int(model.meta["epochs"]),
            "steps": int(model.meta["steps"]),
            "learning_rate": float(model.meta["learning_rate"]),
            "batch_size": int(model.meta["batch_size"]),
            "rmse": float(metrics["rmse"]),
            "mae": float(metrics["mae"]),
            "nasa": float(metrics["nasa"]),
            "over_rate": float(metrics["over_rate"]),
            "elapsed_seconds": round(elapsed, 3),
            "param_sha256": digest(model),
            "final_train_loss": float(losses[-1]) if losses else None,
        }
        runs.append(row)
        print(
            f"{name:16s} seed={seed:<3d} rmse={row['rmse']:.4f} mae={row['mae']:.4f} "
            f"nasa={row['nasa']:.0f} over={row['over_rate']:.1%} {elapsed:.1f}s",
            flush=True,
        )
        return row

    for name in variants:
        for seed in seeds:
            run(name, seed)

    deterministic = None
    if args.repeat:
        repeat_name, repeat_seed = args.repeat.split(":", 1)
        if repeat_name not in VARIANTS:
            raise SystemExit(f"unknown variant in --repeat: {repeat_name}")
        first = [row for row in runs if row["variant"] == repeat_name and row["seed"] == int(repeat_seed)]
        again = run(repeat_name, int(repeat_seed))
        deterministic = bool(first and first[0]["param_sha256"] == again["param_sha256"])
        print(f"determinism {repeat_name} seed={repeat_seed}: {'identical' if deterministic else 'DIFFERS'}")

    summary = {}
    for name in variants:
        rows = [row for row in runs if row["variant"] == name]
        rmse = [row["rmse"] for row in rows]
        nasa = [row["nasa"] for row in rows]
        summary[name] = {
            "seeds": [row["seed"] for row in rows],
            "runs": len(rows),
            "rmse_mean": float(statistics.fmean(rmse)),
            "rmse_std": float(statistics.stdev(rmse)) if len(rmse) > 1 else 0.0,
            "nasa_mean": float(statistics.fmean(nasa)),
            "nasa_std": float(statistics.stdev(nasa)) if len(nasa) > 1 else 0.0,
            "mean_seconds": round(float(statistics.fmean([row["elapsed_seconds"] for row in rows])), 2),
        }

    payload = {
        "package": str(package),
        "package_name": package.name,
        "splits": {"train": "public/train.jsonl", "validation": "public/validation.jsonl"},
        "train_rows": int(len(train_y)),
        "validation_rows": int(len(y)),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "baseline_cpu_threads": threads,
        },
        "baseline_rmse": _baseline_rmse(checkpoint, x, y),
        "runs": runs,
        "summary": summary,
        "deterministic_repeat": deterministic,
    }
    (out / "seed-variance.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "## 种子方差与 4 核计时（2026-11-16）",
        "",
        "- 训练 `public/train`（"
        f"{payload['train_rows']:,} 行），评分 `public/validation`（{payload['validation_rows']:,} 行）",
        f"- 起点：密封 checkpoint（seed 42）；`BASELINE_CPU_THREADS={threads}`，"
        f"Python {payload['environment']['python']}，NumPy {np.__version__}",
        f"- 基线 RMSE：{payload['baseline_rmse']:.4f}",
        "",
        "| 配置 | seeds | RMSE 均值 | RMSE 标准差 | NASA 均值 | NASA 标准差 | 单次运行 RMSE |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in variants:
        row = summary[name]
        per_seed = " / ".join(f"{item['rmse']:.4f}" for item in runs if item["variant"] == name)
        lines.append(
            f"| {name} | {', '.join(str(s) for s in row['seeds'])} | {row['rmse_mean']:.4f} | "
            f"{row['rmse_std']:.4f} | {row['nasa_mean']:.0f} | {row['nasa_std']:.0f} | {per_seed} |"
        )
    lines += [
        "",
        "| 配置 | seed | RMSE | MAE | NASA | 耗时 (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in runs:
        lines.append(
            f"| {row['variant']} | {row['seed']} | {row['rmse']:.4f} | {row['mae']:.4f} | "
            f"{row['nasa']:.0f} | {row['elapsed_seconds']:.1f} |"
        )
    if deterministic is not None:
        lines += ["", f"- 重复运行（{args.repeat}）参数 SHA-256 一致：{'是' if deterministic else '否（不确定！）'}"]
    lines += [
        "",
        "说明：标准差为样本标准差（ddof=1）；种子只改 RNG 批次顺序，不改进特征/归一化。",
    ]
    (out / "seed-variance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {out / 'seed-variance.md'}")
    return 0


def _baseline_rmse(checkpoint: Path, x, y) -> float:
    model = Model.load(checkpoint)
    return float(np.sqrt(np.mean((model.predict(x) - np.asarray(y, dtype=np.float64)) ** 2)))


if __name__ == "__main__":
    raise SystemExit(main())
