"""Unit tests for the harness skeleton (no training, no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from harness import actions, drift, gates, simulator, state
from harness.config import REPO_ROOT, profile_config
from harness.dataset import read_jsonl

A_PACKAGE = REPO_ROOT / "竞赛训练包" / "cpu-a-guide-20261110-v1"
A_PACKAGE_AVAILABLE = A_PACKAGE.is_dir()
CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def synthetic_dataset(scale: float = 1.0, shift: float = 0.0, rows: int = 200) -> dict:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(rows, 4)) * scale + shift
    y = np.tile(np.arange(len(CLASSES)), rows // len(CLASSES))
    return {
        "x": x,
        "y": y.astype(float),
        "paths": ["f0", "f1", "f2", "f3"],
        "ids": [f"s{i}" for i in range(rows)],
        "meta": [{} for _ in range(rows)],
    }


class DriftTests(unittest.TestCase):
    def config(self) -> dict:
        return {"drift": {"psi_threshold": 0.2, "ks_threshold": 0.2, "label_shift_threshold": 0.1}}

    def test_identical_distribution_is_not_drifted(self) -> None:
        dataset = synthetic_dataset()
        stats = drift.reference_stats(dataset, "classification", CLASSES)
        report = drift.compare(stats, synthetic_dataset(), self.config(), CLASSES)
        self.assertFalse(report["drifted"])
        self.assertLess(report["max_psi"], 0.05)

    def test_shifted_distribution_is_drifted(self) -> None:
        dataset = synthetic_dataset()
        stats = drift.reference_stats(dataset, "classification", CLASSES)
        report = drift.compare(stats, synthetic_dataset(scale=2.0, shift=3.0), self.config(), CLASSES)
        self.assertTrue(report["drifted"])
        self.assertGreater(report["max_psi"], 0.2)
        self.assertTrue(report["top_features"])

    def test_constant_feature_does_not_fake_ks_drift(self) -> None:
        dataset = synthetic_dataset()
        dataset["x"][:, 0] = 1.0
        stats = drift.reference_stats(dataset, "classification", CLASSES)
        report = drift.compare(stats, synthetic_dataset() | {"x": dataset["x"].copy()}, self.config(), CLASSES)
        self.assertLess(report["max_ks"], 0.05)

    def test_schema_change_is_flagged(self) -> None:
        dataset = synthetic_dataset()
        stats = drift.reference_stats(dataset, "classification", CLASSES)
        changed = synthetic_dataset()
        changed["paths"] = ["g0", "g1", "g2", "g3"]
        report = drift.compare(stats, changed, self.config(), CLASSES)
        self.assertTrue(report["schema_changed"])
        self.assertTrue(report["drifted"])


class GateTests(unittest.TestCase):
    def config(self, direction: str, metric: str, min_delta: float) -> dict:
        return {
            "gates": {
                "metric": metric,
                "direction": direction,
                "min_delta": min_delta,
                "max_group_delta": 0.02,
                "max_train_seconds": 100,
            }
        }

    def evaluation(self, value: float, groups: dict | None = None, seconds: float = 10) -> dict:
        return {
            "metrics": {"macro_f1": value, "rmse": value},
            "groups": groups or {"class:x": {"macro_f1": value, "rmse": value}},
            "training_seconds": seconds,
        }

    def test_higher_metric_accepts_improvement(self) -> None:
        result = gates.compare(
            self.config("higher", "macro_f1", 0.01),
            self.evaluation(0.70),
            self.evaluation(0.75),
        )
        self.assertTrue(result["accepted"])

    def test_higher_metric_rejects_flat_candidate(self) -> None:
        result = gates.compare(
            self.config("higher", "macro_f1", 0.01),
            self.evaluation(0.70),
            self.evaluation(0.705),
        )
        self.assertFalse(result["accepted"])

    def test_lower_metric_accepts_improvement(self) -> None:
        result = gates.compare(
            self.config("lower", "rmse", 0.01),
            self.evaluation(100.0),
            self.evaluation(90.0),
        )
        self.assertTrue(result["accepted"])

    def test_small_groups_are_ignored(self) -> None:
        config = self.config("higher", "macro_f1", 0.01)
        config["gates"]["min_group_support"] = 20
        result = gates.compare(
            config,
            {
                "metrics": {"macro_f1": 0.70},
                "groups": {
                    "class:Toluene": {"support": 5, "macro_f1": 0.5},
                    "class:Ethanol": {"support": 100, "macro_f1": 0.7},
                },
            },
            {
                "metrics": {"macro_f1": 0.75},
                "groups": {
                    "class:Toluene": {"support": 5, "macro_f1": 0.0},
                    "class:Ethanol": {"support": 100, "macro_f1": 0.75},
                },
            },
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(len(result["skipped_groups"]), 1)

    def test_resource_budget_rejects(self) -> None:
        result = gates.compare(
            self.config("higher", "macro_f1", 0.01),
            self.evaluation(0.70),
            self.evaluation(0.80, seconds=1000),
        )
        self.assertFalse(result["accepted"])
        self.assertFalse(result["resource_ok"])


class ActionTests(unittest.TestCase):
    def config(self) -> dict:
        return {
            "package_root": str(A_PACKAGE),
            "profile": "A",
            "actions": {"retrain_epochs": 3, "more_epochs": 6, "lower_lr_factor": 0.5},
        }

    def test_whitelist(self) -> None:
        self.assertEqual(actions.canonical("retrain"), "retrain")
        self.assertEqual(actions.canonical("Retrain-Lower-LR"), "retrain_lower_lr")
        self.assertIsNone(actions.canonical("delete_everything"))

    @unittest.skipUnless(A_PACKAGE_AVAILABLE, "competition package not available")
    def test_lower_lr_action(self) -> None:
        config = self.config()
        action = actions.build(config, "retrain_lower_lr")
        base = profile_config(config)["learning_rate"]
        self.assertAlmostEqual(action["learning_rate"], base * 0.5)

    def test_pair_head_guard(self) -> None:
        config = self.config()
        config["actions"].update(
            {"pair_head_min_train": 20, "pair_head_min_support": 20, "pair_head_max_recall": 0.9}
        )
        dataset = {"y": np.asarray([0] * 30 + [3] * 30)}
        allowed, _ = actions.pair_head_allowed(
            config,
            {"groups": {"class:Acetaldehyde": {"support": 40, "recall": 0.0}}},
            dataset,
            CLASSES,
        )
        self.assertTrue(allowed)
        denied, _ = actions.pair_head_allowed(
            config,
            {"groups": {"class:Acetaldehyde": {"support": 40, "recall": 0.95}}},
            dataset,
            CLASSES,
        )
        self.assertFalse(denied)
        small, _ = actions.pair_head_allowed(
            config,
            {"groups": {"class:Acetaldehyde": {"support": 5, "recall": 0.0}}},
            dataset,
            CLASSES,
        )
        self.assertFalse(small)


class StateTests(unittest.TestCase):
    def test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = {"workdir": str(Path(directory) / "work")}
            payload = {"schema": state.SCHEMA, "task": "A", "cycle": 1}
            state.save(config, payload)
            loaded = state.load(config)
            self.assertEqual(loaded["task"], "A")
            state.append_decision(config, {"cycle": 1, "decision": "keep"})
            lines = state.decisions_path(config).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)


class DatasetTests(unittest.TestCase):
    @unittest.skipUnless(A_PACKAGE_AVAILABLE, "competition package not available")
    def test_public_dataset_reads(self) -> None:
        dataset = read_jsonl(A_PACKAGE / "public" / "validation.jsonl", "classification", CLASSES)
        self.assertEqual(dataset["x"].shape[1], 128)
        self.assertEqual(len(dataset["ids"]), len(dataset["y"]))


class SimulatorTests(unittest.TestCase):
    def _source(self, directory: str, groups: int = 6, rows: int = 10) -> Path:
        path = Path(directory) / "all.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for group in range(1, groups + 1):
                for index in range(1, rows + 1):
                    stream.write(
                        json.dumps(
                            {
                                "id": f"b{group}-{index}",
                                "inputs": {"features": [group, index]},
                                "answer": 1.0,
                                "meta": {"bearing": f"B{group}", "snapshot": index},
                            }
                        )
                        + "\n"
                    )
        return path

    def test_group_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = self._source(directory)
            manifest = simulator.make_batches(
                source,
                Path(directory) / "out",
                batches=3,
                group_by="meta.bearing",
                order_by="meta.snapshot",
            )
            self.assertEqual(len(manifest["batches"]), 3)
            for batch in manifest["batches"]:
                batch_dir = Path(directory) / "out" / batch["name"]
                train = {
                    json.loads(line)["meta"]["bearing"]
                    for line in (batch_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                }
                validation = {
                    json.loads(line)["meta"]["bearing"]
                    for line in (batch_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines()
                }
                self.assertFalse(train & validation)
                self.assertTrue(train and validation)

    def test_sequential_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = self._source(directory, groups=2, rows=10)
            manifest = simulator.make_batches(source, Path(directory) / "seq", batches=2)
            self.assertEqual(len(manifest["batches"]), 2)
            for batch in manifest["batches"]:
                self.assertGreater(batch["train_rows"], 0)
                self.assertGreater(batch["validation_rows"], 0)


if __name__ == "__main__":
    unittest.main()
