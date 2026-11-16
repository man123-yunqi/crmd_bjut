"""Task C experiments: hyper-parameter sweeps, asymmetric loss and error diagnostics.

Everything runs from the sealed package checkpoint, trains on the public
train split, scores only on the public validation split, and respects the
platform contract: same architecture, same feature schema, checkpoint in the
official ZIP format.

Run from the repository root:

    python3 tasks/c-engine/experiments/run_experiments.py \
        --package 竞赛训练包/cpu-c-guide-20261110-v1 \
        --out tasks/c-engine/analysis

Use ``--only`` for a quick, bit-for-bit reproducibility check on a subset:

    python3 tasks/c-engine/experiments/run_experiments.py --only lr0.001_e100

The training loop below is a copy of ``baselines/model.py::Model.fit`` with one
hook: the squared-error target may be reshaped by per-sample weights
(``sample_weight``) or by an over-estimation penalty (``over_weight``). The
RNG stream, batch order, clipping and Adam arithmetic are unchanged on purpose,
so refactoring this file can never move a reported number.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tasks" / "c-engine" / "baselines"))

import nasa  # noqa: E402
from data import read_dataset  # noqa: E402
from model import Model  # noqa: E402

# (name, learning rate, epochs, batch size or None) - all resumed from the sealed checkpoint.
COMBOS = (
    ("lr0.001_e10", 0.001, 10, None),
    ("lr0.002_e10", 0.002, 10, None),
    ("lr0.004_e10", 0.004, 10, None),
    ("epochs_15", 0.002, 15, None),
    ("epochs_30", 0.002, 30, None),
    ("epochs_60", 0.002, 60, None),
    ("lr0.001_e30", 0.001, 30, None),
    ("lr0.001_e60", 0.001, 60, None),
    ("lr0.0005_e60", 0.0005, 60, None),
    ("lr0.001_e100", 0.001, 100, None),
    ("lr0.002_e100", 0.002, 100, None),
    ("lr0.001_e200", 0.001, 200, None),
    ("lr0.001_e60_b64", 0.001, 60, 64),
)
ASYMMETRIC = (0.5, 1.0)
HIGH_RUL_WEIGHTS = (("w_highrul1_e100", 1.0), ("w_highrul3_e100", 3.0))
GRADIENT_CLIP = 5.0


def read_split(package: Path, split: str):
    """Read one public split; the sealed package only ships train and validation."""
    path = package / "public" / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing {split} split: {path}")
    dataset = read_dataset(path, "regression")
    return dataset["ids"], dataset["x"], dataset["y"]


def load_validation(package: Path):
    path = package / "public" / "validation.jsonl"
    ids, x, y = read_split(package, "validation")
    return ids, x, y, nasa.read_metas(path)


def evaluate(model: Model, x, y, metas) -> dict:
    """Score one model once: metrics plus the subset/RUL-bucket report."""
    predicted = model.predict(x)
    expected = np.asarray(y, dtype=np.float64)
    return {
        "metrics": nasa.metrics(predicted, expected),
        "report": nasa.full_report(predicted, expected, metas),
    }


def fit(model: Model, x, y, epochs: int, *, sample_weight=None, over_weight=None) -> list[float]:
    """Official ``Model.fit``, optionally reshaping the squared-error objective.

    * ``sample_weight``: per-sample weights (length n), e.g. up-weight the RUL tail.
    * ``over_weight``: add ``over_weight`` to the loss of samples the model
      currently over-estimates (prediction > target), which is exactly the
      branch the NASA score punishes hardest.

    Weighted runs use the same gradient formula ``2 * w * error / n`` as the
    unweighted baseline, so with ``w == 1`` the arithmetic is identical.
    """
    if type(epochs) is not int or not 1 <= epochs <= 10000:
        raise ValueError("epochs must be between 1 and 10000")
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not len(y):
        raise ValueError("target must be a nonempty one-dimensional array")
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != y.shape:
            raise ValueError("sample_weight must align with the targets")
        if not np.all(np.isfinite(sample_weight)) or np.any(sample_weight <= 0):
            raise ValueError("sample_weight must be finite and positive")
    normalized = model.normalized(x)
    if len(normalized) != len(y):
        raise ValueError("feature/target length mismatch")
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    losses: list[float] = []
    for _ in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        order = rng.permutation(len(normalized))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start:start + model.meta["batch_size"]]
            batch, expected = normalized[indices], target[indices]
            hidden, logits = model.forward(batch)
            error = logits[:, 0] - expected
            if sample_weight is not None:
                weight = sample_weight[indices]
            elif over_weight is not None:
                weight = 1.0 + over_weight * (error > 0)
            else:
                weight = None
            if weight is None:
                loss_sum += float(np.sum(error**2))
                delta = (2 * error / len(indices))[:, None]
            else:
                loss_sum += float(np.sum(weight * error**2))
                delta = (2.0 * weight * error / len(indices))[:, None]
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden**2)
            gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("nonfinite gradient")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                gradient *= min(1.0, GRADIENT_CLIP / max(norm, 1e-12))
                # Literals (not 1 - beta) keep these updates bit-identical to
                # baselines/model.py: 1 - 0.9 rounds to 0.09999999999999998.
                model.first[name] = .9 * model.first[name] + .1 * gradient
                model.second[name] = .999 * model.second[name] + .001 * gradient**2
                first = model.first[name] / (1 - .9 ** model.meta["steps"])
                second = model.second[name] / (1 - .999 ** model.meta["steps"])
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
            if not all(np.all(np.isfinite(p)) for p in model.params.values()):
                raise ValueError("nonfinite model state")
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(normalized))
    model.validate()
    return losses


def fit_asymmetric(model: Model, x, y, epochs: int, alpha: float) -> list[float]:
    """Fit with the over-estimation penalty ``1 + alpha * 1[prediction > target]``."""
    return fit(model, x, y, epochs, over_weight=alpha)


def fit_weighted(model: Model, x, y, epochs: int, weights) -> list[float]:
    """Fit with externally supplied per-sample weights."""
    return fit(model, x, y, epochs, sample_weight=weights)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--package", default=str(REPO / "竞赛训练包" / "cpu-c-guide-20261110-v1"))
    parser.add_argument("--out", default=str(HERE.parent / "analysis"))
    parser.add_argument("--only", default="", help="comma separated variant names for a quick subset run")
    args = parser.parse_args()
    only = {name.strip() for name in args.only.split(",") if name.strip()}
    package, out = Path(args.package), Path(args.out)
    checkpoint = package / "checkpoint.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing sealed checkpoint: {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    train_ids, train_x, train_y = read_split(package, "train")
    train_metas = nasa.read_metas(package / "public" / "train.jsonl")
    train_yields = np.asarray([str(m.get("source_subset")) for m in train_metas])
    ids, x, y, metas = load_validation(package)
    runs: dict[str, dict] = {}
    models: dict[str, Model] = {}

    def wanted(name: str) -> bool:
        return not only or name in only

    def record(name: str, model: Model) -> dict:
        models[name] = model
        result = evaluate(model, x, y, metas)
        metrics = result["metrics"]
        runs[name] = {
            "epochs": model.meta["epochs"],
            "steps": model.meta["steps"],
            "learning_rate": model.meta["learning_rate"],
            "batch_size": model.meta["batch_size"],
            **metrics,
            "report": result["report"],
        }
        print(f"{name:20s} rmse={metrics['rmse']:.4f} mae={metrics['mae']:.4f} "
              f"nasa={metrics['nasa']:.0f} over={metrics['over_rate']:.1%}", flush=True)
        return runs[name]

    baseline = Model.load(checkpoint)
    record("baseline", baseline)

    for name, learning_rate, epochs, batch_size in COMBOS:
        if not wanted(name):
            continue
        model = Model.load(checkpoint)
        model.meta["learning_rate"] = learning_rate
        if batch_size is not None:
            model.meta["batch_size"] = batch_size
        model.fit(train_x, train_y, epochs)
        record(name, model)

    for alpha in ASYMMETRIC:
        name = f"asym_{alpha:g}_e15"
        if not wanted(name):
            continue
        model = Model.load(checkpoint)
        fit_asymmetric(model, train_x, train_y, 15, alpha)
        record(name, model)

    for name, beta in HIGH_RUL_WEIGHTS:
        if not wanted(name):
            continue
        model = Model.load(checkpoint)
        model.meta["learning_rate"] = 0.001
        fit_weighted(model, train_x, train_y, 100, 1.0 + beta * (train_y >= 200))
        record(name, model)
    if wanted("w_fd004x2_e100"):
        model = Model.load(checkpoint)
        model.meta["learning_rate"] = 0.001
        fit_weighted(model, train_x, train_y, 100, np.where(train_yields == "FD004", 2.0, 1.0))
        record("w_fd004x2_e100", model)

    candidates = {name: row for name, row in runs.items() if name != "baseline"}
    if not candidates:
        raise SystemExit("no variant selected; drop --only or name at least one variant")
    best = min(candidates, key=lambda name: (candidates[name]["rmse"], candidates[name]["nasa"]))
    summary = {
        "package": str(package),
        "package_name": package.name,
        "train_rows": int(len(train_y)),
        "validation_rows": int(len(y)),
        "splits": {"train": "public/train.jsonl", "validation": "public/validation.jsonl"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "baseline": runs["baseline"],
        "runs": runs,
        "best": best,
        "best_rmse_gain": runs["baseline"]["rmse"] - runs[best]["rmse"],
    }
    (out / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    header = ["| 实验 | 累计 epoch | lr | batch | RMSE | MAE | NASA 分数 | 高估率 | 相对基线 RMSE |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, row in runs.items():
        delta = row["rmse"] - runs["baseline"]["rmse"]
        header.append(
            f"| {name} | {row['epochs']} | {row['learning_rate']:g} | {row['batch_size']} | "
            f"{row['rmse']:.3f} | {row['mae']:.3f} | {row['nasa']:.0f} | "
            f"{row['over_rate']:.1%} | {delta:+.3f} |"
        )
    results_text = "\n".join(header) + "\n"
    seed_section = out / "seed-variance.md"
    if seed_section.is_file():
        results_text += "\n" + seed_section.read_text(encoding="utf-8")
    (out / "results.md").write_text(results_text, encoding="utf-8")

    expected_y = np.asarray(y, dtype=np.float64)
    diagnostics = [
        nasa.diagnose_markdown("baseline", ids, models["baseline"].predict(x), expected_y, metas),
        nasa.diagnose_markdown(best, ids, models[best].predict(x), expected_y, metas),
    ]
    (out / "diagnostics.md").write_text("\n".join(diagnostics), encoding="utf-8")
    elapsed = time.monotonic() - started
    print(f"BEST {best}: rmse={runs[best]['rmse']:.4f} (baseline {runs['baseline']['rmse']:.4f}); {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
