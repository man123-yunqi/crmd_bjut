"""Publish the source-fitted A pair-head experiment to SwanLab."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset
from experiments.run_experiments import details


def digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=TASK / "runs/acetaldehyde-v3/pair_head")
    parser.add_argument("--workspace", default="crmd_bjut")
    parser.add_argument("--project", default="industrial-self-evolution")
    args = parser.parse_args()
    folder = args.run.resolve()
    report = json.loads((folder / "training.json").read_text(encoding="utf-8"))
    checkpoint = folder / "checkpoint.npz"
    pack = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
    if report["checkpoint_sha256"] != checkpoint_digest(checkpoint):
        raise ValueError("checkpoint digest mismatch")
    for split in ("train", "validation"):
        if report[f"{split}_sha256"] != digest(pack / "public" / f"{split}.jsonl"):
            raise ValueError(f"{split} data digest mismatch")
    model = Model.load(checkpoint)
    validation = read_dataset(pack / "public/validation.jsonl", "classification",
                              model.meta["classes"], model.meta["paths"])
    if details(model, validation) != report["after"]:
        raise ValueError("reported metrics mismatch")

    import swanlab
    variant = folder.name
    if variant not in ("pair_head", "official_pair_head"):
        raise ValueError("unknown A pair-head experiment variant")
    name = ("20261116_member2_p30_gas-pair-head_v3_official-relative-ridge_s42"
            if variant == "official_pair_head" else
            "20261116_member2_p30_gas-pair-head_v2_relative-ridge_s42")
    files = ("adapter.py", "baselines/model.py", "baselines/pair_head.py",
             "baselines/train.py", "experiments/train_pair_head.py")
    config = {
        "hypothesis": "每样本相对传感器响应可稳定区分乙醇和乙醛",
        "task": "A-gas", "member": "member2", "stage": "p30",
        "record_kind": "retrospective upload of completed source-only calibration",
        "variant": variant,
        "parent_checkpoint_sha256": report["parent_checkpoint_sha256"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "dataset_sha256": {key: report[f"{key}_sha256"] for key in ("train", "validation")},
        "split": "batch 1 train / batch 2 public validation; target labels used only for scoring",
        "transform": report["head"]["transform"],
        "regularization": report["head"]["regularization"],
        "source_rows": report["head"]["source_rows"],
        "source_counts": report["head"]["source_counts"],
        "source_cross_validation": report["source_cross_validation"],
        "code_sha256": {path: digest(TASK / path) for path in files},
        "environment": f"Python {platform.python_version()}, CPU, Linux",
        "seed": 42,
    }
    run = swanlab.init(project=args.project, workspace=args.workspace, name=name,
                       description=config["hypothesis"], group="A-gas", job_type="p30",
                       tags=["p30", "A", "member2", "acetaldehyde"], config=config,
                       logdir=str(TASK / "runs/swanlab"), mode="online", on_online_error="raise", public=True)
    for step, key in ((0, "before"), (1, "after")):
        values = {f"validation/{metric}": value for metric, value in report[key]["metrics"].items()}
        values.update({f"class_f1/{label}": score for label, score in report[key]["class_f1"].items()})
        if step == 1:
            values["source_cv/acetaldehyde_f1"] = report["source_cross_validation"]["acetaldehyde_f1"]
        swanlab.log(values, step=step)
    url_attr = getattr(run, "url", None)
    url = url_attr() if callable(url_attr) else url_attr
    swanlab.finish()
    if not url:
        raise RuntimeError("SwanLab did not return a cloud URL")
    print(json.dumps({"name": name, "url": url}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
