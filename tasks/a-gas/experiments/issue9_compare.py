"""Fixed r8 round-two replay, same-parent three-way comparison for issue 9."""
import argparse
import json
import sys
from pathlib import Path

from analyze_final import evaluate
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapter
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.train import train_run


PARENT = "sha256:636defedd876ecac58c2e6881b4e29a2b2cebfa2587404904860dce5c4aab5a1"


def split_rows(path, y, output):
    rng = np.random.default_rng(42)
    mask = np.zeros(len(y), dtype=bool)
    for label in range(6):
        group = rng.permutation(np.flatnonzero(y == label))
        mask[group[:max(1, len(group) // 5)]] = True
    rows = [line for line in path.read_bytes().splitlines() if line.strip()]
    for name, selector in (("fit", ~mask), ("held", mask)):
        (output / (name + ".jsonl")).write_bytes(b"".join(rows[i] + b"\n" for i in np.flatnonzero(selector)))
    return mask


def sensor_drift(x, public):
    stats = []
    for i in range(x.shape[1]):
        edges = np.unique(np.quantile(x[:, i], np.arange(1, 10) / 10))
        bins = np.r_[-np.inf, edges, np.inf]
        p, q = (np.histogram(v[:, i], bins)[0] + 0.5 for v in (x, public))
        p, q = p / p.sum(), q / q.sum()
        stats.append(np.sum((p - q) * np.log(p / q)))
    return [dict(sensor=j+1, mean_psi=float(group.mean()), max_psi=float(group.max()),
                 above_point_two=int(np.sum(group > 0.2)))
            for j, group in enumerate(np.reshape(stats, (16, 8)))]


def fixed_views(source, public):
    # One common gain and offset direction per sensor, both polarities fixed before scoring.
    direction = np.repeat(np.random.default_rng(314159).choice([-1, 1], size=16), 8)
    iqr = np.ptp(np.quantile(source, [0.25, 0.75], axis=0), axis=0)
    result = {"public": public}
    for sign, name in ((1, "stress_plus"), (-1, "stress_minus")):
        result[name] = dict(public, x=public["x"] * (1 + sign * direction * .05)
                            + sign * direction * .05 * iqr)
    return result


def gates(parent, candidate, seconds):
    ref, new = parent["public"], candidate["public"]
    supported = [i for i, row in enumerate(ref["classes"]) if row["support"] >= 20]
    weakest = min(supported, key=lambda i: ref["classes"][i]["f1"])
    d = [a["f1"] - b["f1"] for a, b in zip(new["classes"], ref["classes"])]
    stress_keys = ["stress_plus", "stress_minus"]
    stress_gain = min(candidate[k]["macro_f1"] for k in stress_keys) - min(parent[k]["macro_f1"] for k in stress_keys)
    return {"macro_gain": new["macro_f1"] - ref["macro_f1"] >= .005,
            "accuracy": new["accuracy"] >= ref["accuracy"],
            "supported_classes": min(d[i] for i in supported) >= -.03,
            "robustness": d[weakest] > 0 or stress_gain > 0, "training_budget": seconds <= 600}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("parent", "data", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    if checkpoint_digest(args.parent) != PARENT:
        raise ValueError("r8 replay parent digest mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    parent = Model.load(args.parent)
    classes, paths = parent.meta["classes"], parent.meta["paths"]
    train_path, public_path = (args.data / s for s in ("train.jsonl", "validation.jsonl"))
    train, public = [read_dataset(p, "classification", classes, paths) for p in (train_path, public_path)]
    held = split_rows(train_path, train["y"], args.output)
    source_hold = dict(x=train["x"][held], y=train["y"][held])
    views = fixed_views(train["x"], public)
    report = {"r8_commit": "42dcd825779053f1ce61773afbbef5562f8328fa", "parent_sha256": PARENT,
              "classes": classes, "train_sha256": train["sha256"], "public_sha256": public["sha256"],
              "holdout_rows": int(held.sum()), "sensor_drift": sensor_drift(train["x"], public["x"]),
              "results": {}, "artifacts": {}, "gates": {}}
    sample = json.loads(public_path.read_bytes().splitlines()[0])["inputs"]
    for name in ("parent", "within_sensor_head", "six_class_head"):
        model = held_model = parent
        path = args.parent
        if name != "parent":
            for scope, train_file, val_file in [
                ("holdout", args.output / "fit.jsonl", args.output / "held.jsonl"),
                ("full", train_path, public_path)]:
                folder = args.output / (name + "-" + scope)
                run = train_run("A", train_file, val_file, folder, resume=args.parent,
                                head_only=True, stage_id=name + "-" + scope, **{name: True})
                path = folder / "checkpoint.npz"
                model = Model.load(path)
                report["artifacts"][name + "-" + scope] = {key: run[key] for key in
                    ("checkpoint_sha256", "training_seconds", "train_rows", "validation_rows", "train_sha256", "validation_sha256")}
                if scope == "holdout":
                    held_model = model
        scores = model.predict(public["x"][:1])[0]
        served = adapter.predict(str(path), sample)["outputs"]
        if ([v["label"] for v in served] != classes or
                not np.allclose([v["score"] for v in served], scores, atol=1e-12, rtol=0)):
            raise ValueError("single-row adapter contract failed")
        measured = {k: evaluate(model, data) for k, data in views.items()}
        measured["source_holdout"] = evaluate(held_model, source_hold)
        report["results"][name] = measured
        if name != "parent":
            seconds = report["artifacts"][name + "-full"]["training_seconds"]
            report["gates"][name] = gates(report["results"]["parent"], measured, seconds)
    assert checkpoint_digest(args.parent) == PARENT
    path = args.output / "comparison.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: {k: round(v["macro_f1"], 6) for k, v in views.items()}
                      for name, views in report["results"].items()}))
    print(json.dumps(report["gates"]))


if __name__ == "__main__":
    main()
