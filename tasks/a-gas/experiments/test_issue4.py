"""Local A candidate gate; public validation is never used to fit the head."""

import json
import os
from queue import Queue
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
import zipfile
from pathlib import Path

for key in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))
import adapter
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from baselines.pair_head import fit_pair_head
from baselines.ethylene_head import fit_ethylene_head, FORMAT_V1, InsufficientEvidence

PACK = TASK.parents[1] / "竞赛训练包/cpu-a-guide-20261110-v1"


def class_f1(model, data):
    predicted = model.predict(data["x"]).argmax(axis=1)
    truth = data["y"]
    return {name: float(2 * np.sum((predicted == i) & (truth == i)) /
                        max(1, np.sum(predicted == i) + np.sum(truth == i)))
            for i, name in enumerate(model.meta["classes"])}


class EthyleneHeadTests(unittest.TestCase):
    def test_source_support_and_checkpoint_roundtrip(self):
        model = Model.load(PACK / "checkpoint.npz")
        train = read_dataset(PACK / "public/train.jsonl", "classification", model.meta["classes"])
        ethanol, ethylene = (model.meta["classes"].index(name) for name in ("Ethanol", "Ethylene"))
        limited = np.flatnonzero(train["y"] == ethylene)[:19]
        other = np.flatnonzero(train["y"] != ethylene)
        indices = np.r_[other, limited]
        with self.assertRaises(ValueError):
            fit_ethylene_head(train["x"][indices], train["y"][indices], model.meta["classes"])
        scrambled = train["y"].copy()
        pair = np.flatnonzero((scrambled == ethanol) | (scrambled == ethylene))
        scrambled[pair] = np.random.default_rng(42).permutation(scrambled[pair])
        with self.assertRaises(InsufficientEvidence):
            fit_ethylene_head(train["x"], scrambled, model.meta["classes"])
        model.meta["pair_head"] = fit_pair_head(train["x"], train["y"], model.meta["classes"])
        model.meta["ethylene_head"] = fit_ethylene_head(train["x"], train["y"], model.meta["classes"])
        self.assertGreaterEqual(model.meta["ethylene_head"]["gate_margin"], 0)
        validation = read_dataset(PACK / "public/validation.jsonl", "classification",
                                  model.meta["classes"], train["paths"])
        prediction = model.predict(validation["x"])
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(np.all(np.sum(prediction == prediction.max(axis=1, keepdims=True), axis=1) == 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.npz"
            model.save(path)
            np.testing.assert_array_equal(prediction, Model.load(path).predict(validation["x"]))
            with self.assertRaises(ValueError):
                model.predict(np.full((1, 128), np.nan))
            with self.assertRaises(ValueError):
                model.predict(np.ones((1, 127)))
            old = dict(model.meta["ethylene_head"])
            old["format"] = FORMAT_V1
            for key in ("gate_margin", "gate_parent_top", "source_fold_accuracy"):
                old.pop(key)
            model.meta["ethylene_head"] = old
            old_path = Path(tmp) / "old-head.npz"
            model.save(old_path)
            self.assertEqual(Model.load(old_path).meta["ethylene_head"]["format"], FORMAT_V1)
            damaged = Path(tmp) / "damaged.npz"
            damaged.write_bytes(b"incomplete")
            with self.assertRaises((ValueError, OSError, zipfile.BadZipFile)):
                Model.load(damaged)

    def test_opt_in_candidate_improves_same_parent(self):
        model = Model.load(PACK / "checkpoint.npz")
        train = read_dataset(PACK / "public/train.jsonl", "classification", model.meta["classes"])
        model.meta["pair_head"] = fit_pair_head(train["x"], train["y"], model.meta["classes"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent.npz"
            model.save(parent)
            parent_sha = checkpoint_digest(parent)
            batch = {"train": str(PACK / "public/train.jsonl"),
                     "validation": str(PACK / "public/validation.jsonl")}
            result = adapter.train(str(parent), batch, {"output_dir": str(root / "candidate"),
                          "head_only": True, "ethylene_head": True})
            report = json.loads((root / "candidate/training.json").read_text())
            candidate = Model.load(result["checkpoint"])
            validation = read_dataset(batch["validation"], "classification", model.meta["classes"], train["paths"])
            before, after = class_f1(model, validation), class_f1(candidate, validation)
            macro_before, macro_after = np.mean(list(before.values())), np.mean(list(after.values()))
            self.assertEqual(report["parent_checkpoint_sha256"], parent_sha)
            self.assertEqual(checkpoint_digest(parent), parent_sha)
            self.assertEqual(report["configuration"]["ethylene_head"]["action"], "fitted_from_current_train")
            self.assertEqual(report["initial_steps"], report["final_steps"])
            self.assertEqual(report["initial_epochs"], report["final_epochs"])
            self.assertGreaterEqual(macro_after, macro_before + .005)
            for name in model.meta["classes"]:
                if int(np.sum(validation["y"] == model.meta["classes"].index(name))) >= 20:
                    self.assertGreaterEqual(after[name], before[name] - .03)
            self.assertLess(report["training_seconds"], 600)
            self.assertEqual(adapter.rollback(result["checkpoint"]), str(parent.resolve()))
            continued = adapter.train(result["checkpoint"], batch,
                {"output_dir": str(root / "next"), "epochs": 1})
            self.assertEqual(Model.load(continued["checkpoint"]).meta["ethylene_head"],
                             candidate.meta["ethylene_head"])
            self.assertEqual(adapter.rollback(continued["checkpoint"]), str(Path(result["checkpoint"]).resolve()))
            request = json.dumps({"task": "classification", "inputs": {"features": validation["x"][0].tolist()}})
            process = subprocess.Popen([sys.executable, "-u", "-m", "baselines.predict", "--checkpoint",
                result["checkpoint"]], cwd=TASK, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1)
            try:
                process.stdin.write(request + "\n")
                process.stdin.flush()
                line = Queue(maxsize=1)
                Thread(target=lambda: line.put(process.stdout.readline()), daemon=True).start()
                outputs = json.loads(line.get(timeout=5))["outputs"]
                self.assertEqual(len(outputs), 6)
                self.assertEqual(len({item["score"] for item in outputs if item["score"] == max(x["score"] for x in outputs)}), 1)
            finally:
                process.stdin.close()
                process.wait(timeout=5)
                process.stdout.close()
                process.stderr.close()


if __name__ == "__main__":
    unittest.main()
