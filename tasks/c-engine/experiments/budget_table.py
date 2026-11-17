"""Accuracy - time trade-off table for task C (issue #3, item 1).

Fixes everything that would confound the comparison: the same sealed parent
checkpoint (seed 42, 15 epochs / 6,630 steps), the same data (train on
``public/train``, score on ``public/validation``), the same seed, learning
rate and batch size (256), and a fresh ``Model.load`` per repetition.  Only the
epoch budget changes: 40 / 60 / 100 epochs, plus an optional 200-epoch row that
is kept as the high-risk reference.

Every configuration is trained ``--reps`` times; the parameter SHA-256 must
match across repetitions, which is the determinism check requested in the
same issue.  Timing is recorded per phase (checkpoint load, training,
validation predict) and reported as median / max over the repetitions.

Run it twice, once with four threads and once with a single BLAS thread, then
merge the two tags into one table:

    BASELINE_CPU_THREADS=4 taskset -c 0-3 \\
        python3 tasks/c-engine/experiments/budget_table.py --tag 4t --reps 3

    BASELINE_CPU_THREADS=1 taskset -c 0 \\
        python3 tasks/c-engine/experiments/budget_table.py --tag 1t --reps 3 --epochs 100

    python3 tasks/c-engine/experiments/budget_table.py --report

Timings from different thread settings are not comparable and the table says
so explicitly.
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
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tasks" / "c-engine" / "baselines"))

import nasa  # noqa: E402
from model import Model  # noqa: E402
from run_experiments import fit, load_validation, read_split  # noqa: E402

LEARNING_RATE = 0.001
SEED = 42
BATCH_SIZE = 256
DEFAULT_EPOCHS = "40,60,100"
TAIL_EPOCHS = 200


def digest(model: Model) -> str:
    """SHA-256 over the parameter arrays in name order (determinism check)."""
    sha = hashlib.sha256()
    for name in sorted(model.params):
        array = np.ascontiguousarray(model.params[name])
        sha.update(name.encode())
        sha.update(str(array.shape).encode())
        sha.update(array.tobytes())
    return sha.hexdigest()


def error_stats(predicted: np.ndarray, expected: np.ndarray) -> dict:
    """Over-estimation tail: error = prediction - true RUL, positive = too high.

    Quantiles are taken over the positive-error subset (the tail that the NASA
    score punishes), never over all rows, and the report states it.
    """
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    over = error[error > 0]
    under = -error[error < 0]
    return {
        "over_rate": float(over.size / max(error.size, 1)),
        "over_count": int(over.size),
        "positive_p95": float(np.quantile(over, 0.95)) if over.size else 0.0,
        "positive_p99": float(np.quantile(over, 0.99)) if over.size else 0.0,
        "positive_max": float(over.max()) if over.size else 0.0,
        "under_max": float(under.max()) if under.size else 0.0,
        "mean_signed_error": float(error.mean()),
    }


def bin_rows(predicted: np.ndarray, expected: np.ndarray) -> list[dict]:
    """Per true-RUL bucket: RMSE / MAE / over-rate / support."""
    rows: list[dict] = []
    for low, high in pairwise(nasa.RUL_BINS):
        mask = (expected >= low) & (expected < high)
        support = int(mask.sum())
        if support == 0:
            continue
        stats = error_stats(predicted[mask], expected[mask])
        error = predicted[mask] - expected[mask]
        rows.append(
            {
                "bin": f"{low}-{high if high < 10**9 else '+'}",
                "support": support,
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.mean(np.abs(error))),
                "over_rate": stats["over_rate"],
                "positive_p95": stats["positive_p95"],
                "positive_max": stats["positive_max"],
            }
        )
    return rows


def subset_rows(predicted: np.ndarray, expected: np.ndarray, metas: list[dict]) -> list[dict]:
    """Per source subset (FD001-FD004): offline analysis only, never a feature."""
    names = np.asarray([str(meta.get("source_subset")) for meta in metas])
    rows: list[dict] = []
    for name in sorted(set(names)):
        mask = names == name
        if not np.any(mask):
            continue
        stats = error_stats(predicted[mask], expected[mask])
        error = predicted[mask] - expected[mask]
        rows.append(
            {
                "subset": name,
                "support": int(mask.sum()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.mean(np.abs(error))),
                "over_rate": stats["over_rate"],
                "positive_max": stats["positive_max"],
            }
        )
    return rows


def train_row(package: Path, splits: dict, epochs: int) -> dict:
    """One repetition: load, time the training loop, time the validation pass."""
    train_x, train_y = splits["train_x"], splits["train_y"]
    validation_x, validation_y = splits["validation_x"], splits["validation_y"]
    validation_metas = splits["validation_metas"]
    checkpoint = package / "checkpoint.npz"
    started = time.monotonic()
    model = Model.load(checkpoint)
    load_seconds = time.monotonic() - started
    model.meta["learning_rate"] = LEARNING_RATE
    model.meta["batch_size"] = BATCH_SIZE
    model.meta["seed"] = SEED
    started = time.monotonic()
    losses = fit(model, train_x, train_y, epochs)
    train_seconds = time.monotonic() - started
    started = time.monotonic()
    predicted = model.predict(validation_x)
    predict_seconds = time.monotonic() - started
    expected = np.asarray(validation_y, dtype=np.float64)
    metrics = nasa.metrics(predicted, expected)
    return {
        "epochs": int(epochs),
        "batch_size": int(model.meta["batch_size"]),
        "learning_rate": float(model.meta["learning_rate"]),
        "seed": int(model.meta["seed"]),
        "cumulative_epochs": int(model.meta["epochs"]),
        "steps": int(model.meta["steps"]),
        "load_seconds": round(load_seconds, 4),
        "train_seconds": round(train_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "final_train_loss": float(losses[-1]) if losses else None,
        "param_sha256": digest(model),
        "metrics": metrics,
        "tail": error_stats(predicted, expected),
        "bins": bin_rows(predicted, expected),
        "subsets": subset_rows(predicted, expected, validation_metas),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--package", default=str(REPO / "竞赛训练包" / "cpu-c-guide-20261110-v1"))
    parser.add_argument("--out", default=str(HERE.parent / "analysis"))
    parser.add_argument("--epochs", default=DEFAULT_EPOCHS)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--tag", default="4t", help="thread tag: 4t or 1t")
    parser.add_argument("--cpu-limit", default="", help="recorded verbatim, e.g. taskset -c 0-3")
    parser.add_argument("--include-tail", action="store_true", help=f"add the {TAIL_EPOCHS}-epoch reference row")
    parser.add_argument("--report", action="store_true", help="merge existing budget-*.json files into budget-table.md")
    args = parser.parse_args()

    package, out = Path(args.package), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.report:
        return write_report(out)

    checkpoint = package / "checkpoint.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing sealed checkpoint: {checkpoint}")
    _, train_x, train_y = read_split(package, "train")
    _, validation_x, validation_y, validation_metas = load_validation(package)
    splits = {
        "train_x": train_x,
        "train_y": train_y,
        "validation_x": validation_x,
        "validation_y": validation_y,
        "validation_metas": validation_metas,
    }

    epochs_list = [int(item) for item in args.epochs.split(",") if item.strip()]
    if args.include_tail and TAIL_EPOCHS not in epochs_list:
        epochs_list.append(TAIL_EPOCHS)
    if args.reps < 1:
        raise SystemExit("--reps must be >= 1")

    payload = {
        "package": str(package),
        "package_name": package.name,
        "tag": args.tag,
        "splits": {"train": "public/train.jsonl", "validation": "public/validation.jsonl"},
        "train_rows": int(len(train_y)),
        "validation_rows": int(len(validation_y)),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "baseline_cpu_threads": os.environ.get("BASELINE_CPU_THREADS", "(auto)"),
            "cpu_limit": args.cpu_limit or "(none)",
        },
        "runs": {},
    }

    for epochs in epochs_list:
        reps = 1 if epochs == TAIL_EPOCHS else args.reps
        rows = [train_row(package, splits, epochs) for _ in range(reps)]
        digests = {row["param_sha256"] for row in rows}
        med_load = statistics.median(row["load_seconds"] for row in rows)
        med_train = statistics.median(row["train_seconds"] for row in rows)
        med_predict = statistics.median(row["predict_seconds"] for row in rows)
        payload["runs"][str(epochs)] = {
            "reps": reps,
            "deterministic": len(digests) == 1,
            "load_seconds_median": round(float(med_load), 4),
            "train_seconds_median": round(float(med_train), 2),
            "train_seconds_max": round(float(max(row["train_seconds"] for row in rows)), 2),
            "predict_seconds_median": round(float(med_predict), 3),
            "param_sha256": rows[0]["param_sha256"],
            "metrics": rows[0]["metrics"],
            "tail": rows[0]["tail"],
            "bins": rows[0]["bins"],
            "subsets": rows[0]["subsets"],
            "raw": rows,
        }
        row = payload["runs"][str(epochs)]
        print(
            f"epochs={epochs:<3d} rmse={row['metrics']['rmse']:.4f} mae={row['metrics']['mae']:.4f} "
            f"train={row['train_seconds_median']:.1f}s/{row['train_seconds_max']:.1f}s "
            f"deterministic={row['deterministic']}",
            flush=True,
        )

    path = out / f"budget-{args.tag}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path}")
    return 0


def write_report(out: Path) -> int:
    """Merge every budget-*.json tag into one accuracy - time table."""
    files = sorted(out.glob("budget-*.json"))
    if not files:
        raise SystemExit("no budget-*.json files found; run the benchmark first")
    tags = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    lines = [
        "## 精度—时间—高估风险对照表（2026-11-17，issue #3）",
        "",
        "- 同一父检查点（seed 42）、同一数据（train 113,089 / validation 23,049）、"
        "同一 seed、lr=0.001、batch=256，仅 epoch 预算变化",
        "- `4t` 与 `1t` 是**不同线程环境**，计时不可互相比较；正式镜像为单 BLAS 线程",
        "- 高估误差 = prediction - true_RUL；P95/P99 取自**正误差子集**，不是全样本",
        "- 200 epoch 行只作高估尾部对照，不上线",
        "",
        "| 线程 | CPU 限额 | epoch | batch | lr | 训练中位 (s) | 训练最大 (s) | 验证 predict (s) "
        "| RMSE | MAE | 高估率 | 正误差 P95 | 正误差 P99 | 正误差最大 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for payload in tags:
        env = payload["environment"]
        for epochs, row in payload["runs"].items():
            metrics = row["metrics"]
            tail = row["tail"]
            lines.append(
                f"| {payload['tag']} | {env['cpu_limit']} | {epochs} | "
                f"{row['raw'][0]['batch_size'] if row['raw'] else 256} | "
                f"{row['raw'][0]['learning_rate'] if row['raw'] else LEARNING_RATE:g} | "
                f"{row['train_seconds_median']:.1f} | {row['train_seconds_max']:.1f} | "
                f"{row['predict_seconds_median']:.2f} | {metrics['rmse']:.4f} | {metrics['mae']:.4f} | "
                f"{tail['over_rate']:.1%} | {tail['positive_p95']:.1f} | {tail['positive_p99']:.1f} | "
                f"{tail['positive_max']:.1f} |"
            )
    lines += ["", "### 按真实 RUL 区间（主推配置及以上各自），support 为验证集行数", ""]
    lines += ["| 线程 | epoch | 区间 | support | RMSE | MAE | 高估率 | 正误差 P95 | 正误差最大 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for payload in tags:
        for epochs, row in payload["runs"].items():
            for item in row["bins"]:
                lines.append(
                    f"| {payload['tag']} | {epochs} | {item['bin']} | {item['support']:,} | "
                    f"{item['rmse']:.2f} | {item['mae']:.2f} | {item['over_rate']:.1%} | "
                    f"{item['positive_p95']:.1f} | {item['positive_max']:.1f} |"
                )
    lines += ["", "### 按 FD 子集（离线分析，正式投影不保证 meta）", ""]
    lines += ["| 线程 | epoch | 子集 | support | RMSE | MAE | 高估率 | 正误差最大 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for payload in tags:
        for epochs, row in payload["runs"].items():
            for item in row["subsets"]:
                lines.append(
                    f"| {payload['tag']} | {epochs} | {item['subset']} | {item['support']:,} | "
                    f"{item['rmse']:.2f} | {item['mae']:.2f} | {item['over_rate']:.1%} | "
                    f"{item['positive_max']:.1f} |"
                )
    lines += [
        "",
        "说明：每行的参数 SHA-256 见 `budget-*.json`；同标签内重复运行的参数 SHA-256 一致才计入确定性结论。",
        "",
    ]
    (out / "budget-table.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {out / 'budget-table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
