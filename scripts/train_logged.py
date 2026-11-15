#!/usr/bin/env python3
"""Run the official baseline training and log it to SwanLab.

Examples:
    python scripts/train_logged.py \
      --package-root tasks/a-gas --profile A \
      --train 竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
      --validation 竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
      --from-baseline 竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz \
      --epochs 5 --output tasks/a-gas/runs/p10-baseline \
      --experiment-name 20261115_member2_p10_gas-baseline_v1_none_s42 \
      --member member2 --stage p10 --hypothesis "复现官方基线"

The training result is kept even if SwanLab logging fails.
Use --mode disabled for a dry run without uploading.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package-root", required=True, help="baseline package or tasks/<task>")
    parser.add_argument("--profile", required=True, choices=["A", "B", "C"])
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True, help="new output directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume")
    group.add_argument("--from-baseline")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage", default="p10")
    parser.add_argument("--label-provenance")
    parser.add_argument("--experiment-name")
    parser.add_argument("--member", default=os.getenv("TEAM_MEMBER", "member"))
    parser.add_argument("--group", default="", help="optional group, e.g. A-gas or 2026-11-15")
    parser.add_argument("--project", default="industrial-self-evolution")
    parser.add_argument("--workspace", default="crmd_bjut")
    parser.add_argument("--mode", default="online", choices=["online", "offline", "local", "disabled"])
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--dataset-version", default="v1")
    args = parser.parse_args()

    package_root = Path(args.package_root).resolve()
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    from baselines.train import train_run  # noqa: E402

    report = train_run(
        args.profile,
        args.train,
        args.validation,
        args.output,
        resume=args.resume or args.from_baseline,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        stage_id=args.stage,
        label_provenance=args.label_provenance,
    )

    print(json.dumps({"validation_before": report["validation_before"],
                      "validation_after": report["validation_after"],
                      "output": args.output}, ensure_ascii=False))

    name = args.experiment_name or (
        f"{datetime.now().strftime('%Y%m%d')}_{args.member}_{args.stage}_"
        f"{args.profile}_{args.dataset_version}_none_s{report['seed']}"
    )
    config = {
        "hypothesis": args.hypothesis,
        "git_commit": git_commit(),
        "dataset_version": args.dataset_version,
        "dataset_sha256": {
            "train": report.get("train_sha256"),
            "validation": report.get("validation_sha256"),
        },
        "split": f"profile {args.profile}, official public train/validation",
        "model_name": f"cpu-mlp-{args.profile}",
        "model_revision": report.get("parent_checkpoint_sha256"),
        "hyperparameters": {
            "epochs": report.get("requested_epochs") or args.epochs,
            "learning_rate": report.get("learning_rate"),
            "batch_size": report.get("batch_size"),
        },
        "seed": report.get("seed"),
        "hardware": "CPU, local WSL2, no GPU",
        "environment": f"Python {platform.python_version()} / NumPy {report.get('numpy_version')} / Ubuntu 22.04",
        "compute_budget": "local CPU",
        "stage": args.stage,
        "output": str(args.output),
    }

    try:
        import swanlab  # type: ignore

        run = swanlab.init(
            project=args.project,
            workspace=args.workspace or None,
            name=name,
            description=f"{args.stage} {args.profile} {args.hypothesis}".strip(),
            group=args.group or None,
            job_type=args.stage,
            tags=[args.stage, args.profile, args.member],
            config=config,
            mode=args.mode,
            on_online_error="offline",
            public=True,
        )
        history_path = Path(args.output) / "history.jsonl"
        if history_path.is_file():
            for line in history_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                metrics = {"train/loss": record.get("loss")}
                for key, value in (record.get("validation") or {}).items():
                    metrics[f"validation/{key}"] = value
                if record.get("epoch") is not None:
                    swanlab.log(metrics, step=int(record["epoch"]))
        final = {f"final/{key}": value for key, value in report["validation_after"].items()}
        swanlab.log(final)
        swanlab.finish()
        try:
            url = run.url
        except Exception:  # noqa: BLE001 - offline/disabled runs have no URL
            url = None
        print(f"swanlab: logged run {name}" + (f" -> {url}" if url else ""))
    except Exception as exc:  # noqa: BLE001 - training result must survive logging errors
        print(f"swanlab logging failed, training result kept: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
