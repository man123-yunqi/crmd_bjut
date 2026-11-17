"""Publish the verified issue-4 local A candidate history to the team project."""

import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
FOLDER = TASK / "runs/issue4-candidate"


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = json.loads((FOLDER / "training.json").read_text())
    history = [json.loads(line) for line in (FOLDER / "history.jsonl").read_text().splitlines() if line.strip()]
    for split in ("train", "validation"):
        if report[f"{split}_sha256"] != digest(PACK / "public" / f"{split}.jsonl"):
            raise ValueError(f"{split} data digest mismatch")
    if report["checkpoint_sha256"] != digest(FOLDER / "checkpoint.npz"):
        raise ValueError("candidate checkpoint digest mismatch")
    if report["parent_checkpoint_sha256"] != digest(TASK / "runs/acetaldehyde-v3/official_pair_head/checkpoint.npz"):
        raise ValueError("parent checkpoint digest mismatch")
    if history[-1]["validation"] != report["validation_after"]:
        raise ValueError("history and final metrics disagree")
    import swanlab
    run = swanlab.init(
        workspace="crmd_bjut", project="industrial-self-evolution",
        name="20261117_member2_A_ethylene-head_source-only_s42",
        description="A issue #4 exploratory candidate; official+acetaldehyde-head parent, not captain's 0.923898 parent",
        group="A-gas", job_type="experiment", tags=["A", "member2", "issue4", "exploratory"],
        config={"record_kind": "completed local CPU run", "task": "A-gas",
                "parent_checkpoint_sha256": report["parent_checkpoint_sha256"],
                "candidate_checkpoint_sha256": report["checkpoint_sha256"],
                "source_sha256": report["source_sha256"],
                "train_sha256": report["train_sha256"], "validation_sha256": report["validation_sha256"],
                "seed": report["seed"], "cpu_threads": report["cpu_threads_requested"],
                "training_seconds": report["training_seconds"],
                "fitting_rule": "source batch 1 only, relative-response ridge lambda=1, 90 Ethanol/98 Ethylene",
                "selection_bias": "public validation used for candidate assessment; not for head fitting",
                "parent_macro_f1": report["validation_before"]["macro_f1"],
                "candidate_macro_f1": report["validation_after"]["macro_f1"]},
        logdir=str(TASK / "runs/swanlab"), mode="online", on_online_error="raise", public=True)
    for item in history:
        swanlab.log({"train/loss": item["loss"],
                     "validation/macro_f1": item["validation"]["macro_f1"],
                     "validation/accuracy": item["validation"]["accuracy"]}, step=item["epoch"])
    swanlab.log({"final/macro_f1": report["validation_after"]["macro_f1"],
                 "final/accuracy": report["validation_after"]["accuracy"]}, step=history[-1]["epoch"] + 1)
    url_attr = getattr(run, "url", None)
    url = url_attr() if callable(url_attr) else url_attr
    if not url and hasattr(run, "get_url"):
        url = run.get_url()
    swanlab.finish()
    if not url:
        raise RuntimeError("SwanLab did not return a public run URL")
    print(json.dumps({"url": url, "checkpoint_sha256": report["checkpoint_sha256"]}))


if __name__ == "__main__":
    main()
