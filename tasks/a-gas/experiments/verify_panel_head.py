"""Fit from the supplied V6 parent, evaluate paired scenarios and exercise rollback."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from issue2_audit import CLASSES, SEEDS, diagnostic, perturb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapter
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.predict import predict


def evaluate_pair(parent, candidate, x, y):
    old = parent.predict(x).argmax(axis=1)
    new = candidate.predict(x).argmax(axis=1)
    return {
        "parent": diagnostic(y, old), "candidate": diagnostic(y, new),
        "corrected": int(np.sum((old != y) & (new == y))),
        "introduced": int(np.sum((old == y) & (new != y))),
        "changed": int(np.sum(old != new)),
    }


def views(x, train):
    yield "clean", x
    for name in ("group_gain", "group_offset", "saturation_attenuation"):
        for seed in SEEDS:
            yield f"{name}-{seed}", perturb(x, train, name, seed)
    # Additional historical signed gain + offset test from member A's issue 9.
    directions = np.random.default_rng(314159).choice((-1, 1), size=(16, 1))
    direction = np.broadcast_to(directions, (16, 8)).reshape(128)
    q1, q3 = np.quantile(train, [.25, .75], axis=0)
    for sign in (1, -1):
        yield f"signed-{sign:+d}", x * (1 + sign * .05 * direction) + sign * .05 * direction * (q3 - q1)


def run(parent_path, public, output):
    output.mkdir(parents=True, exist_ok=False)
    original_digest = checkpoint_digest(parent_path)
    parent = Model.load(parent_path)
    train, valid = [read_dataset(public / f"{split}.jsonl", "classification", CLASSES, parent.meta["paths"])
                    for split in ("train", "validation")]
    original = parent.predict(valid["x"])
    candidate_dir = output / "candidate"
    started = perf_counter()
    result = adapter.train(str(parent_path), {"train": public / "train.jsonl", "validation": public / "validation.jsonl"},
                           {"output_dir": candidate_dir, "head_only": True, "panel_head": True})
    train_seconds = perf_counter() - started
    candidate = Model.load(result["checkpoint"])
    comparison = {name: evaluate_pair(parent, candidate, x, valid["y"])
                  for name, x in views(valid["x"], train["x"])}
    scores = candidate.predict(valid["x"])
    lines = (public / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    for raw, expected in zip((line for line in lines if line.strip()), scores, strict=True):
        outputs = predict(candidate, json.loads(raw)["inputs"])["outputs"]
        assert [item["label"] for item in outputs] == CLASSES
        single = np.array([item["score"] for item in outputs])
        np.testing.assert_allclose(single, expected, atol=1e-12, rtol=0)
        assert single.argmax() == expected.argmax()
    restored_path = adapter.rollback(result["checkpoint"])
    assert Path(restored_path).resolve() == parent_path.resolve()
    assert checkpoint_digest(restored_path) == original_digest
    np.testing.assert_array_equal(original, Model.load(restored_path).predict(valid["x"]))
    for name in ("params", "first", "second"):
        for key, value in getattr(parent, name).items():
            np.testing.assert_array_equal(value, getattr(candidate, name)[key])
    for field in ("mean", "scale"):
        np.testing.assert_array_equal(getattr(parent, field), getattr(candidate, field))
    assert {k: v for k, v in candidate.meta.items() if k != "panel_head"} == parent.meta
    clean = comparison["clean"]
    gates = {
        "clean_gain_at_least_0.005": clean["candidate"]["macro_f1"] >= clean["parent"]["macro_f1"] + .005,
        "scenario_macro_no_drop": all(v["candidate"]["macro_f1"] >= v["parent"]["macro_f1"] for v in comparison.values()),
        "every_class_f1_no_drop": all(v["candidate"]["class_f1"][k] >= v["parent"]["class_f1"][k]
                                      for v in comparison.values() for k in CLASSES),
        "training_within_600s": train_seconds <= 600,
    }
    report = {"train_sha256": train["sha256"], "public_sha256": valid["sha256"],
              "parent_sha256": original_digest, "candidate_sha256": checkpoint_digest(result["checkpoint"]),
              "scenarios": comparison, "rollback_rows": len(original), "single_prediction_rows": len(scores),
              "adapter_train_seconds": train_seconds, "offline_gates": gates}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, view in comparison.items():
        print(f"{name:26} {view['parent']['macro_f1']:.6f} -> {view['candidate']['macro_f1']:.6f}"
              f"  corrections={view['corrected']}, errors introduced={view['introduced']}")
    if not all(gates.values()):
        raise SystemExit(f"Candidate rejected: {gates}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "public", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    run(args.parent, args.public, args.output)
