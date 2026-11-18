"""Backfill verified A experiments without uploading samples, weights or source."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TASK = Path(__file__).resolve().parents[1]
PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"
sys.path.insert(0, str(TASK))
from analyze_final import evaluate
from baselines.data import read_dataset
from baselines.model import Model

RUNS = {
    "candidate": ("issue5-captain-candidate", "issue5-captain-parent",
                  "训练侧拟合保守乙醇/乙烯校正头可减少跨类混淆", "candidate"),
    "plain": ("issue5-captain-ablation-plain", "issue5-captain-parent",
              "仅增加一个 MLP epoch 是否优于同父模型", "ablation"),
    "head_epoch": ("issue5-captain-ablation-head-epoch", "issue5-captain-parent",
                   "校正头与一个 MLP epoch 联合是否优于只拟合头", "ablation"),
    "within": ("within-sensor-20261118-r1", "issue5-captain-candidate",
               "每传感器内部相对响应是否补充已有乙烯校正头", "candidate"),
}


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(name, commit):
    folder_name, parent_name, hypothesis, kind = RUNS[name]
    folder = TASK / "runs" / folder_name
    parent = TASK / "runs" / parent_name / "checkpoint.npz"
    checkpoint = folder / "checkpoint.npz"
    report = json.loads((folder / "training.json").read_text())
    for key, path in (("parent_checkpoint_sha256", parent), ("checkpoint_sha256", checkpoint),
                      ("train_sha256", PACK / "public/train.jsonl"),
                      ("validation_sha256", PACK / "public/validation.jsonl")):
        if report[key] != digest(path):
            raise ValueError(f"{name}: {key} mismatch")
    models = {"parent": Model.load(parent), "candidate": Model.load(checkpoint)}
    data = read_dataset(PACK / "public/validation.jsonl", "classification",
                        models["parent"].meta["classes"], models["parent"].meta["paths"])
    results = {label: evaluate(model, data) for label, model in models.items()}
    for label, report_key in (("parent", "validation_before"), ("candidate", "validation_after")):
        for metric in ("accuracy", "macro_f1"):
            if abs(results[label][metric] - report[report_key][metric]) > 1e-12:
                raise ValueError(f"{name}: saved {label} {metric} disagrees with report")
    before, after = results["parent"], results["candidate"]
    delta = after["macro_f1"] - before["macro_f1"]
    groups_ok = all(new["f1"] - old["f1"] >= -0.03
                    for old, new in zip(before["classes"], after["classes"])
                    if old["support"] >= 20)
    accepted = delta >= 0.005 and groups_ok and report["training_seconds"] <= 600
    history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()
               if line.strip()]
    if report["configuration"]["head_only"] and history:
        raise ValueError("head-only run must not invent epoch history")
    identity = report["checkpoint_sha256"].split(":")[1][:12]
    day = datetime.fromisoformat(report["created_at"]).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    config = {
        "task": "A-gas", "member": "member2", "hypothesis": hypothesis,
        "method": folder_name, "backfilled": True, "trained_at": report["created_at"],
        "branch": "feat/a-gas", "reference_commit": commit,
        "code_provenance": "Historical source_sha256 in training report identifies executed code; reference commit includes later compatible changes",
        "source_sha256": report["source_sha256"], "real_model_calls": 0,
        "parent_sha256": report["parent_checkpoint_sha256"],
        "candidate_sha256": report["checkpoint_sha256"],
        "train_sha256": report["train_sha256"], "validation_sha256": report["validation_sha256"],
        "train_rows": report["train_rows"], "validation_rows": report["validation_rows"],
        "split": "batch 1 train; batch 2 public measurement; no validation fitting",
        "internal_selection": "stratified source-only five folds for head margins; parent exposed to source batch",
        "public_selection_bias": "At least five earlier candidate paths; within-sensor study assessed three variants; one public validation batch reused",
        "configuration": report["configuration"], "seed": report["seed"],
        "initial_epochs": report["initial_epochs"], "final_epochs": report["final_epochs"],
        "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
        "optimizer_reset": False, "saved_model_reloaded": True,
        "environment": f"Linux {report['machine']}; Python {report['python_version']}; NumPy {report['numpy_version']}",
        "cpu_threads_requested": report["cpu_threads_requested"],
        "training_seconds": report["training_seconds"],
        "timing_scope": "trainer-measured training only; excludes loading, evaluation and process startup",
        "measurement_scope": "same-parent local public validation",
        "history_epochs": len(history), "no_epoch_curve_reason": "head-only fit has no MLP epochs" if not history else "",
        "absolute_f1_delta": delta, "required_absolute_delta": 0.005,
        "supported_groups_ok": groups_ok, "local_metric_gate_passed": accepted,
        "decision": "eligible_local_candidate" if accepted else "retain_parent",
        "decision_scope": "local metric/resource checks only; SDK adoption requires captain verification",
        "parent_confusion": before["confusion"], "candidate_confusion": after["confusion"],
        "class_order": models["parent"].meta["classes"],
    }
    return folder, report, results, history, config, f"{day}_member2_p30_A_{name}_s42_{identity}", kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Reference source commit; actual source digests are retained")
    parser.add_argument("--only", choices=RUNS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in RUNS:
        if args.only and name != args.only:
            continue
        folder, report, results, history, config, title, kind = prepare(name, args.commit)
        receipt = folder / "swanlab-upload.json"
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous["checkpoint_sha256"] != report["checkpoint_sha256"]:
                raise ValueError("Existing upload receipt belongs to a different checkpoint")
            print(json.dumps({"run": name, "status": "already_uploaded", "url": previous["url"]}))
            continue
        if args.dry_run:
            print(json.dumps({"run": name, "status": "validated", "name": title,
                              "before": results["parent"]["macro_f1"], "after": results["candidate"]["macro_f1"],
                              "local_gate_passed": config["local_metric_gate_passed"]}))
            continue
        import swanlab
        settings = swanlab.Settings(
            terminal=swanlab.Settings.Terminal(proxy_type="none"),
            probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                        conda=False, git=False, swanlab=False, monitor=False))
        run = swanlab.init(
            workspace="crmd_bjut", project="industrial-self-evolution", name=title,
            description="补传已保存模型的真实 CPU 实验；本地门禁与平台采用独立记录",
            group="A-gas", job_type="experiment", tags=["A", "member2", "local-public", kind],
            config=config, logdir=str(TASK / "runs/swanlab"), mode="online",
            on_online_error="raise", public=True, settings=settings)
        for index, entry in enumerate(history):
            values = {"history/train_loss": entry["loss"]} if "loss" in entry else {}
            for key, value in entry.get("validation", {}).items():
                if isinstance(value, (int, float)):
                    values[f"history/public_{key}"] = value
            if values:
                swanlab.log(values, step=index)
        metrics = {}
        for label, result in results.items():
            for key in ("macro_f1", "accuracy", "ethanol_to_ethylene_rate", "ethylene_to_ethanol_rate"):
                metrics[f"{label}/{key}"] = result[key]
            for row in result["classes"]:
                for key in ("precision", "recall", "f1", "support"):
                    metrics[f"{label}/class/{row['class']}/{key}"] = row[key]
        swanlab.log(metrics, step=len(history))
        url = getattr(run, "url", None)
        url = url() if callable(url) else url
        if not url and hasattr(run, "get_url"):
            url = run.get_url()
        swanlab.finish()
        if not url:
            raise RuntimeError("Finished upload did not return a run URL")
        receipt.write_text(json.dumps({"url": url, "checkpoint_sha256": report["checkpoint_sha256"],
                                       "status": "finished_sdk_public_access_unverified"}, indent=2))
        print(json.dumps({"run": name, "status": "uploaded", "url": url}))


if __name__ == "__main__":
    main()
