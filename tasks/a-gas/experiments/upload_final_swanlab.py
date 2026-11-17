"""Backfill the verified final A candidate after SwanLab connectivity is restored."""

import argparse
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
PARENT = TASK / "runs/issue5-captain-parent/checkpoint.npz"
FOLDER = TASK / "runs/issue5-captain-candidate"


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Git commit containing the exact trained source")
    args = parser.parse_args()
    report = json.loads((FOLDER / "training.json").read_text())
    analysis = json.loads((TASK / "runs/issue5-captain-analysis.json").read_text())
    if report["parent_checkpoint_sha256"] != digest(PARENT):
        raise ValueError("parent digest mismatch")
    if report["checkpoint_sha256"] != digest(FOLDER / "checkpoint.npz"):
        raise ValueError("candidate digest mismatch")
    for split in ("train", "validation"):
        if report[f"{split}_sha256"] != digest(PACK / "public" / f"{split}.jsonl"):
            raise ValueError(f"{split} digest mismatch")
    if analysis["candidate_sha256"] != report["checkpoint_sha256"] or analysis["parent_sha256"] != report["parent_checkpoint_sha256"]:
        raise ValueError("analysis and training report disagree")
    if (FOLDER / "history.jsonl").read_text().strip():
        raise ValueError("head-only run must not invent epoch history")
    import swanlab
    settings = swanlab.Settings(
        terminal=swanlab.Settings.Terminal(proxy_type="none"),
        probe=swanlab.Settings.Probe(
            hardware=False, runtime=False, requirements=False, conda=False,
            git=False, swanlab=False, monitor=False,
        ),
    )
    run = swanlab.init(workspace="crmd_bjut", project="industrial-self-evolution",
        name="20261117_member2_A_ethylene-conservative-head_s42_r01",
        description="Backfilled same-parent public validation of a head-only A candidate; SDK integration pending",
        group="A-gas", job_type="experiment", tags=["A", "member2", "local-public", "candidate"],
        config={"task": "A-gas", "member": "member2", "trained_at_utc": report["created_at"],
                "backfilled": True, "branch": "feat/a-gas", "commit": args.commit,
                "real_model_calls": 0, "parent_sha256": report["parent_checkpoint_sha256"],
                "candidate_sha256": report["checkpoint_sha256"],
                "train_sha256": report["train_sha256"], "validation_sha256": report["validation_sha256"],
                "source_sha256": report["source_sha256"], "configuration": report["configuration"],
                "cpu_threads": report["cpu_threads_requested"], "training_seconds": report["training_seconds"],
                "public_validation_selection_bias": "at least five local candidate paths assessed",
                "decision": "same-parent local metric gate passed; SDK integration pending"},
        logdir=str(TASK / "runs/swanlab"), mode="online", on_online_error="raise", public=True,
        settings=settings)
    candidate = analysis["results"]["candidate"]
    values = {"final/macro_f1": candidate["macro_f1"], "final/accuracy": candidate["accuracy"],
              "final/ethylene_to_ethanol_rate": candidate["ethylene_to_ethanol_rate"],
              "final/ethanol_to_ethylene_rate": candidate["ethanol_to_ethylene_rate"]}
    for item in candidate["classes"]:
        name = item["class"]
        for key in ("precision", "recall", "f1", "support"):
            values[f"class/{name}/{key}"] = item[key]
    swanlab.log(values, step=0)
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
