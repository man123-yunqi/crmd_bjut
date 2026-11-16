"""Upload verified A-task training histories to the team's SwanLab project.

Run this after ``swanlab login``. Existing CPU training artifacts are replayed as
historical records; this script does not claim to retrain models or alter them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parents[1]
PACK = REPO / "竞赛训练包/cpu-a-guide-20261110-v1"
RUNS = (
    ("p10", "reproduction", "复现官方基线：从相同配置和种子重新训练", "gas-baseline_v1_reproduction"),
    ("p30", "lr001", "降低学习率能改善跨批次 Macro-F1", "gas-mlp_v1_lr001"),
    ("p30", "balanced", "短程类别均衡采样能改善少数类", "gas-mlp_v1_balanced"),
    ("p30", "lr0003", "进一步降低学习率能改善跨批次 Macro-F1", "gas-mlp_v1_lr0003"),
    ("p30", "balanced_long", "类别均衡采样并延长训练能改善少数类", "gas-mlp_v1_balanced-long"),
    ("p30", "long", "从共同父模型长程续训能改善乙醛识别", "gas-mlp_v1_long"),
    ("p30", "fast", "提高学习率长程续训能改善乙醛识别", "gas-mlp_v1_fast"),
    ("p30", "noise01", "仅训练期特征加噪 0.1 能改善跨批次鲁棒性", "gas-mlp_v1_noise01"),
    ("p30", "noise03", "仅训练期特征加噪 0.3 能改善跨批次鲁棒性", "gas-mlp_v1_noise03"),
    ("p30", "noise06", "仅对训练特征加噪能提高跨批次鲁棒性", "gas-mlp_v1_noise06"),
    ("p30", "noise10", "仅训练期特征加噪 1.0 能改善跨批次鲁棒性", "gas-mlp_v1_noise10"),
    ("p30", "harness3", "Harness 命令从官方检查点续训三轮并拟合乙醛校正分支", "gas-pair-head_v2_harness3"),
)


def digest(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def artifacts(name: str) -> tuple[Path, dict, list[dict]]:
    later = {"long", "fast", "noise01", "noise03", "noise06", "noise10"}
    family = "acetaldehyde-v3" if name == "harness3" else "acetaldehyde-v2" if name in later else "member2-v1"
    folder = TASK / "runs" / family / name
    report = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if report["profile"] != "A" or not history:
        raise ValueError(f"invalid A history: {name}")
    for split in ("train", "validation"):
        if report[f"{split}_sha256"] != digest(PACK / "public" / f"{split}.jsonl"):
            raise ValueError(f"dataset changed: {split}")
    if report["checkpoint_sha256"] != digest(folder / "checkpoint.npz"):
        raise ValueError(f"checkpoint changed: {name}")
    if history[-1]["validation"] != report["validation_after"]:
        raise ValueError(f"final metrics mismatch: {name}")
    return folder, report, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="crmd_bjut")
    parser.add_argument("--project", default="industrial-self-evolution")
    parser.add_argument("--member", default="member2")
    parser.add_argument("--date", help="override experiment date, YYYYMMDD")
    parser.add_argument("--only", choices=[item[1] for item in RUNS])
    args = parser.parse_args()

    selected = [item for item in RUNS if args.only in (None, item[1])]
    prepared = [(item, *artifacts(item[1])) for item in selected]
    # The authenticated SDK is imported only after all local evidence is checked.
    import swanlab

    for (stage, short, hypothesis, suffix), folder, report, history in prepared:
        date = args.date or ("20261116" if short == "harness3" else "20261115")
        name = f"{date}_{args.member}_{stage}_{suffix}_s{report['seed']}"
        config = {
            "hypothesis": hypothesis,
            "record_kind": "retrospective upload of completed CPU run",
            "member": args.member,
            "stage": stage,
            "task": "A-gas",
            "dataset_source": "official A package, UCI Gas Sensor Array Drift",
            "dataset_sha256": {part: report[f"{part}_sha256"] for part in ("train", "validation")},
            "split": "batch 1 train / batch 2 public validation",
            "model_revision": report["parent_checkpoint_sha256"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "source_sha256": report["source_sha256"],
            "hyperparameters": report["configuration"],
            "seed": report["seed"],
            "environment": f"Python {report['python_version']}, NumPy {report['numpy_version']}, Linux {report['machine']}, CPU",
            "train_rows": report["train_rows"],
            "validation_rows": report["validation_rows"],
            "history_epochs": len(history),
            "validation_before": report["validation_before"],
        }
        run = swanlab.init(
            project=args.project,
            workspace=args.workspace,
            name=name,
            description=hypothesis,
            group="A-gas",
            job_type=stage,
            tags=[stage, "A", args.member],
            config=config,
            logdir=str(TASK / "runs" / "swanlab"),
            mode="online",
            on_online_error="raise",
            public=True,
        )
        for record in history:
            values = {"train/loss": record["loss"]}
            values.update({f"validation/{key}": value for key, value in record["validation"].items()})
            swanlab.log(values, step=record["epoch"])
        swanlab.log({f"final/{key}": value for key, value in report["validation_after"].items()}, step=history[-1]["epoch"] + 1)
        url_attr = getattr(run, "url", None)
        url = url_attr() if callable(url_attr) else url_attr
        if not url and hasattr(run, "get_url"):
            url = run.get_url()
        swanlab.finish()
        if not url:
            raise RuntimeError(f"SwanLab did not return a cloud URL for {name}")
        print(json.dumps({"name": name, "url": url, "folder": str(folder)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
