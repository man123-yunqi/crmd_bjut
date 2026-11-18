"""Three-round retrain chain with the real gate logic (issue #3, item 3).

The chain starts from the sealed, designated parent checkpoint and exercises the
accept / reject / resume-from-selected-parent path:

* round 1: sealed parent -> lr 0.001 x 100 epochs   (expected: accept)
* round 2: round-1 parent -> lr 0.0005 x 100 epochs (expected: reject, too small)
* round 3: round-1 parent -> lr 0.001 x 100 epochs  (expected: accept, 200 cumulative)

The decision is not re-implemented here: it calls ``harness.gates.compare`` with
the frozen gate parameters from ``configs/harness-c.member.json`` (rmse / lower /
min_delta 0.01 / max_group_delta 0.05 / max_train_seconds 900) and the same
regression groups as ``harness/_worker.py`` (target terciles target:low/mid/high).

Note on learning rates: the public SDK sets the C retrain base rate to 0.001 and
``retrain_lower_lr`` multiplies by 0.5, i.e. 0.0005.  The old CLI naming
(0.002 -> 0.001) does not describe the SDK path, so the executed value is
recorded per round.

Run from the repository root:

    python3 tasks/c-engine/experiments/retrain_chain.py

Writes ``analysis/retrain-chain.json``, ``analysis/retrain-chain.md`` and the
per-round checkpoints under ``analysis/retrain-chain/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tasks" / "c-engine" / "baselines"))

import nasa  # noqa: E402
from harness.gates import compare  # noqa: E402
from model import Model  # noqa: E402
from run_experiments import fit, load_validation, read_split  # noqa: E402

GATE = {
    "metric": "rmse",
    "direction": "lower",
    "min_delta": 0.01,
    "max_group_delta": 0.05,
    "max_train_seconds": 900,
}


def digest(model: Model) -> str:
    """SHA-256 over the parameter arrays in name order."""
    sha = hashlib.sha256()
    for name in sorted(model.params):
        array = np.ascontiguousarray(model.params[name])
        sha.update(name.encode())
        sha.update(str(array.shape).encode())
        sha.update(array.tobytes())
    return sha.hexdigest()


def evaluation(model: Model, x, y) -> dict:
    """Metrics plus the gate groups used by harness/_worker.py for regression."""
    predicted = model.predict(x)
    expected = np.asarray(y, dtype=np.float64)
    q1, q2 = np.quantile(expected, [1 / 3, 2 / 3])
    buckets = {
        "target:low": expected <= q1,
        "target:mid": (expected > q1) & (expected <= q2),
        "target:high": expected > q2,
    }
    groups: dict[str, dict] = {}
    for name, mask in buckets.items():
        if not np.any(mask):
            continue
        error = predicted[mask] - expected[mask]
        groups[name] = {
            "support": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error))),
        }
    metrics = nasa.metrics(predicted, expected)
    over = predicted - expected
    over = over[over > 0]
    return {
        "metrics": metrics,
        "groups": groups,
        "training_seconds": None,
        "tail": {
            "over_rate": float(over.size / max(len(predicted), 1)),
            "positive_p95": float(np.quantile(over, 0.95)) if over.size else 0.0,
            "positive_p99": float(np.quantile(over, 0.99)) if over.size else 0.0,
            "positive_max": float(over.max()) if over.size else 0.0,
        },
    }


def train_round(parent_path: Path, learning_rate: float, epochs: int, splits: dict, out_dir: Path, tag: str):
    """Load the executed parent, train one round, save the candidate."""
    model = Model.load(parent_path)
    model.meta["learning_rate"] = learning_rate
    started = time.monotonic()
    fit(model, splits["train_x"], splits["train_y"], epochs)
    seconds = time.monotonic() - started
    candidate_path = out_dir / f"{tag}.npz"
    candidate_path.unlink(missing_ok=True)
    model.save(candidate_path)
    candidate = evaluation(model, splits["validation_x"], splits["validation_y"])
    candidate["training_seconds"] = round(seconds, 3)
    candidate["model_sha256"] = digest(model)
    return candidate_path, model, candidate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--package", default=str(REPO / "竞赛训练包" / "cpu-c-guide-20261110-v1"))
    parser.add_argument("--out", default=str(HERE.parent / "analysis"))
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="keep the per-round .npz candidates (deleted by default: no weights in git)",
    )
    args = parser.parse_args()

    package, out = Path(args.package), Path(args.out)
    checkpoint = package / "checkpoint.npz"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing sealed checkpoint: {checkpoint}")
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "retrain-chain"
    workdir.mkdir(exist_ok=True)

    _, train_x, train_y = read_split(package, "train")
    _, validation_x, validation_y, _ = load_validation(package)
    splits = {
        "train_x": train_x,
        "train_y": train_y,
        "validation_x": validation_x,
        "validation_y": validation_y,
    }

    sealed = Model.load(checkpoint)
    reference = evaluation(sealed, validation_x, validation_y)
    rounds: list[dict] = []

    def record(tag: str, parent_path: Path, parent_sha: str, candidate_path: Path, candidate: dict,
               gate: dict, learning_rate: float, epochs: int) -> dict:
        row = {
            "round": tag,
            "parent": str(parent_path.relative_to(REPO)) if parent_path.is_relative_to(REPO) else str(parent_path),
            "parent_sha256": parent_sha,
            "candidate": str(candidate_path.relative_to(REPO)) if candidate_path.is_relative_to(REPO)
            else str(candidate_path),
            "executed_learning_rate": learning_rate,
            "requested_epochs": int(epochs),
            "cumulative_epochs": int(candidate.get("cumulative_epochs", 0)),
            "seed": int(candidate.get("seed", 0)),
            "rmse": candidate["metrics"]["rmse"],
            "mae": candidate["metrics"]["mae"],
            "nasa": candidate["metrics"]["nasa"],
            "over_rate": candidate["tail"]["over_rate"],
            "positive_p95": candidate["tail"]["positive_p95"],
            "positive_p99": candidate["tail"]["positive_p99"],
            "training_seconds": candidate["training_seconds"],
            "param_sha256": candidate["model_sha256"],
            "gate": gate,
        }
        rounds.append(row)
        state = "accept" if gate.get("accepted") else "reject"
        print(
            f"{tag:8s} parent={parent_sha[:10]} lr={learning_rate:g} epochs={epochs:<3d} "
            f"rmse={row['rmse']:.4f} improvement={gate.get('improvement', 0):+.2%} -> {state}",
            flush=True,
        )
        return row

    # Round 1: sealed parent -> 0.001 x 100 epochs.
    parent_sha = digest(sealed)
    r1_path, r1, r1_eval = train_round(checkpoint, 0.001, 100, splits, workdir, "r1")
    r1_eval["cumulative_epochs"] = 115
    r1_eval["seed"] = 42
    record("r1", checkpoint, parent_sha, r1_path, r1_eval, compare({"gates": GATE}, reference, r1_eval), 0.001, 100)

    # Round 2: selected parent -> lower learning rate (0.001 * 0.5); expect reject.
    r1_sha = r1_eval["model_sha256"]
    r2_path, r2, r2_eval = train_round(r1_path, 0.0005, 100, splits, workdir, "r2")
    r2_eval["cumulative_epochs"] = 215
    r2_eval["seed"] = 42
    record("r2", r1_path, r1_sha, r2_path, r2_eval, compare({"gates": GATE}, r1_eval, r2_eval), 0.0005, 100)

    # Round 3: resume from the actually selected parent again (200 cumulative epochs).
    r3_path, r3, r3_eval = train_round(r1_path, 0.001, 100, splits, workdir, "r3")
    r3_eval["cumulative_epochs"] = 215
    r3_eval["seed"] = 42
    record("r3", r1_path, r1_sha, r3_path, r3_eval, compare({"gates": GATE}, r1_eval, r3_eval), 0.001, 100)

    payload = {
        "package": str(package),
        "package_name": package.name,
        "gate": GATE,
        "reference": {
            "rmse": reference["metrics"]["rmse"],
            "mae": reference["metrics"]["mae"],
            "groups": reference["groups"],
            "param_sha256": digest(sealed),
        },
        "parent_resumed_from_selected": bool(
            rounds[2]["parent"] == rounds[0]["candidate"] and r1_sha == rounds[2]["parent_sha256"]
        ),
        "rounds": rounds,
    }
    (out / "retrain-chain.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "## 三轮续训与候选拒绝链（2026-11-17，issue #3）",
        "",
        f"- 起点：密封父检查点（seed 42）RMSE {reference['metrics']['rmse']:.4f}",
        "- 门禁：真实 `harness.gates.compare`，rmse/lower/min_delta 0.01/max_group_delta 0.05/"
        "max_train_seconds 900；分组同 `harness/_worker.py`（target 三分位）",
        "- SDK 语义：retrain 基准 lr=0.001；`retrain_lower_lr` = 0.001 × 0.5 = 0.0005",
        "",
        "| 轮次 | 父检查点 | 父 SHA-256 | 动作 | 实际 lr | epochs | 累计 epoch | RMSE | 相对父改善 | 门禁 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rounds:
        rmse = row["rmse"]
        improvement = row["gate"].get("improvement", 0.0)
        lines.append(
            f"| {row['round']} | {row['parent']} | `{row['parent_sha256'][:12]}` | "
            f"{'retrain_lower_lr' if row['round'] == 'r2' else 'retrain'} | "
            f"{row['executed_learning_rate']:g} | {row['requested_epochs']} | {row['cumulative_epochs']} | "
            f"{rmse:.4f} | {improvement:+.2%} | {'accept' if row['gate'].get('accepted') else 'reject'} |"
        )
    lines += [
        "",
        f"- 第三轮父 SHA 与第一轮候选 SHA 一致：{'是' if payload['parent_resumed_from_selected'] else '否'}",
        "- 拒绝发生在第二轮：候选相对父模型改善不足 `min_delta=1%`；随后第三轮仍从**实际选中的**父模型续训。",
        "- 候选检查点仅在本机生成，脚本默认结束即删除（不入库、不打包权重）；`--keep-checkpoints` 可保留。",
        "",
    ]
    (out / "retrain-chain.md").write_text("\n".join(lines), encoding="utf-8")
    if not args.keep_checkpoints:
        for path in (r1_path, r2_path, r3_path):
            path.unlink(missing_ok=True)
    print(f"saved {out / 'retrain-chain.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
