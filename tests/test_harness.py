"""Unit tests for the harness skeleton (no training, no network)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from harness import actions, drift, gates, llm, simulator, state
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

    def test_sdk_task_actions_do_not_expand_local_cli_whitelist(self) -> None:
        data = {"paths": [f"f{i}" for i in range(24)], "y": np.asarray([0] * 20 + [1] * 20)}
        expected = {"A": "fit_ethylene_head", "B": "short_finetune", "C": "condition_finetune"}
        for task, action in expected.items():
            with self.subTest(task=task):
                config = self.config()
                config.update(profile=task)
                config["actions"]["learning_rate"] = 0.001
                options = actions.sdk_options(config, {"hidden": 32}, data, CLASSES if task == "A" else [])
                self.assertEqual(set(options) - set(actions.ACTIONS), {action})
                self.assertIsNone(actions.canonical(action))
                payload = {"recommended_action": action}
                self.assertIsNone(llm._validate(payload))
                self.assertEqual(llm._validate(payload, options)["recommended_action"], action)
                self.assertIsNone(llm._validate({"recommended_action": "delete_everything"}, options))
                for other in set(expected.values()) - {action}:
                    self.assertIsNone(llm._validate({"recommended_action": other}, options))
                self.assertIn(action, llm.diagnosis_prompt(options))

    def test_sdk_ethylene_head_requires_both_training_classes(self) -> None:
        config = self.config()
        config["actions"]["learning_rate"] = 0.001
        for ethanol, ethylene, allowed in ((20, 20, True), (19, 20, False), (20, 19, False), (40, 0, False)):
            with self.subTest(ethanol=ethanol, ethylene=ethylene):
                data = {"paths": ["f0"], "y": np.asarray([0] * ethanol + [1] * ethylene)}
                options = actions.sdk_options(config, {}, data, CLASSES)
                self.assertEqual("fit_ethylene_head" in options, allowed)
                if allowed:
                    head = options["fit_ethylene_head"]
                    self.assertEqual(head["epochs"], 0)
                    self.assertEqual(head["extra_train_args"], ["--ethylene-head", "--head-only"])
                    self.assertTrue(all(options[name]["epochs"] > 0 for name in actions.TRAINING_ACTIONS))
        self.assertNotIn("fit_ethylene_head", actions.sdk_options(config, {}, {"y": []}, ["fault", "normal"]))
        data = {"paths": ["f0"], "y": np.asarray([0] * 20 + [1] * 20)}
        without = actions.sdk_options(config, {}, data, CLASSES)
        self.assertNotIn("fit_within_sensor_head", without)
        with_parent = actions.sdk_options(config, {"ethylene_head": {"format": "x"}}, data, CLASSES)
        second = with_parent["fit_within_sensor_head"]
        self.assertEqual(second["epochs"], 0)
        self.assertEqual(second["extra_train_args"], ["--within-sensor-head", "--head-only"])
        self.assertIsNone(llm._validate({"recommended_action": second["name"]}))

    def test_sdk_log_mlp_head_requires_full_sensor_layout_and_six_classes(self) -> None:
        config = self.config()
        config["actions"]["learning_rate"] = 0.001
        paths = [f'[["key","features"],["index",{index}]]' for index in range(128)]
        targets = np.repeat(np.arange(6), 20)
        data = {"paths": paths, "y": targets}
        head = actions.sdk_options(config, {}, data, CLASSES)["fit_log_mlp_head"]
        self.assertEqual(head["epochs"], 0)
        self.assertEqual(head["learning_rate"], 0.001)
        self.assertEqual(head["extra_train_args"], ["--log-mlp-head", "--head-only"])
        for bad in (
            ({"paths": paths[::-1], "y": targets}),
            ({"paths": paths, "y": targets[:-1]}),
            ({"paths": paths, "y": np.repeat(np.arange(5), 20)}),
        ):
            self.assertNotIn("fit_log_mlp_head", actions.sdk_options(config, {}, bad, CLASSES))

    def test_sdk_panel_head_requires_full_sensor_layout_and_both_parent_heads(self) -> None:
        config = self.config()
        config["actions"]["learning_rate"] = 0.001
        paths = [f'[["key","features"],["index",{index}]]' for index in range(128)]
        targets = np.repeat(np.arange(6), 20)
        data = {"paths": paths, "y": targets}
        parent = {"learning_rate": 0.003, "pair_head": {"format": "x"}, "ethylene_head": {"format": "x"}}
        head = actions.sdk_options(config, parent, data, CLASSES)["fit_panel_head"]
        self.assertEqual(head["epochs"], 0)
        self.assertEqual(head["learning_rate"], 0.001)
        self.assertEqual(head["extra_train_args"], ["--panel-head", "--head-only"])
        for bad in (
            ({"pair_head": {"format": "x"}}, data),
            ({"ethylene_head": {"format": "x"}}, data),
            (parent, {"paths": paths[::-1], "y": targets}),
            (parent, {"paths": paths, "y": targets[:-1]}),
            (parent, {"paths": paths, "y": np.repeat(np.arange(5), 20)}),
        ):
            self.assertNotIn("fit_panel_head", actions.sdk_options(config, bad[0], bad[1], CLASSES))

    def test_sdk_b_short_finetune_uses_sqrt_and_preserves_wider_parent(self) -> None:
        config = self.config()
        config.update(profile="B")
        config["actions"]["learning_rate"] = 0.001
        for hidden, expected in ((32, "96"), (128, "128")):
            with self.subTest(hidden=hidden):
                action = actions.sdk_options(config, {"hidden": hidden}, {}, [])["short_finetune"]
                self.assertEqual(action["epochs"], 5)
                self.assertEqual(action["learning_rate"], 0.001)
                self.assertEqual(action["extra_train_args"], ["--hidden", expected, "--sqrt",
                                                             "--weight-decay", "0.001", "--asym", "1"])
                self.assertNotIn("--log1p", action["extra_train_args"])
                self.assertNotIn("--save-best", action["extra_train_args"])
                self.assertNotIn("--selection", action["extra_train_args"])

    def test_sdk_b_overfit_sensitive_actions_are_not_offered(self) -> None:
        config = self.config()
        config.update(profile="B")
        config["actions"]["learning_rate"] = 0.001
        paths = [f"f{i}" for i in range(34)]
        targets = np.arange(60)
        options = actions.sdk_options(config, {}, {"paths": paths, "y": targets}, [])
        self.assertNotIn("weighted_short_finetune", options)
        self.assertNotIn("spectral_finetune", options)
        self.assertNotIn("weighted_short_finetune", actions.SDK_TRAINING_ACTIONS)
        self.assertNotIn("spectral_finetune", actions.SDK_TRAINING_ACTIONS)

    def test_sdk_c_condition_parameters_and_complex_parent_safety(self) -> None:
        config = self.config()
        config.update(profile="C")
        config["actions"]["learning_rate"] = 0.001
        data = {"paths": [f"f{i}" for i in range(24)]}
        action = actions.sdk_options(config, {}, data, [])["condition_finetune"]
        self.assertEqual((action["epochs"], action["learning_rate"], action["batch_size"]), (150, 0.001, 256))
        self.assertEqual(action["extra_train_args"], ["--condition-normalize", "kmeans6", "--condition-clusters", "6",
                                                     "--condition-columns", "settings", "--parent-blend-alpha", "0.8",
                                                     "--blend-confidence", "prediction", "--blend-taper-low", "200",
                                                     "--blend-taper-high", "340", "--blend-minimum-alpha", "0.35",
                                                     "--predict-cap", "250"])
        for meta in ({"condition_normalization": {"method": "kmeans6"}},
                     {"condition_normalization": {"method": "kmeans6"}, "parent_blend": {"alpha": 0.25}}):
            with self.subTest(parent=meta):
                continued = actions.sdk_options(config, meta, data, [])["condition_finetune"]
                self.assertEqual(continued["extra_train_args"], ["--predict-cap", "250"])
        for meta in ({"parent_blend": {"alpha": 0.25}}, {"target_calibration": {"slope": 1}},
                     {"target_transform": "log1p"}, {"predict_cap": 300.0}):
            with self.subTest(parent=meta):
                extra = actions.sdk_options(config, meta, data, [])["condition_finetune"]["extra_train_args"]
                self.assertIn("--condition-normalize", extra)
                self.assertNotIn("--parent-blend-alpha", extra)
                self.assertEqual(extra[-2:], ["--predict-cap", "250"])
        self.assertNotIn("condition_finetune", actions.sdk_options(config, {}, {"paths": ["f0"]}, []))

    def test_pair_head_guard(self) -> None:
        config = self.config()
        config["actions"].update(
            {"pair_head_min_train": 20, "pair_head_min_support": 20, "pair_head_min_confusion": 0.1}
        )
        dataset = {"y": np.asarray([0] * 30 + [3] * 30)}

        def before(to_ethanol=0, to_other=0, support=40):
            counts = dict.fromkeys(CLASSES, 0)
            counts.update(Ethanol=to_ethanol, Ethylene=to_other,
                          Acetaldehyde=support - to_ethanol - to_other)
            return {"groups": {"class:Acetaldehyde": {
                "support": support, "recall": counts["Acetaldehyde"] / support,
                "confusion": counts,
            }}}

        for count, expected in ((0, False), (3, False), (4, True), (40, True)):
            with self.subTest(to_ethanol=count):
                allowed, _ = actions.pair_head_allowed(config, before(count), dataset, CLASSES)
                self.assertEqual(allowed, expected)
        # 召回下降但错分到其他类，不能启用乙醇/乙醛头。
        allowed, _ = actions.pair_head_allowed(config, before(to_other=10), dataset, CLASSES)
        self.assertFalse(allowed)
        allowed, _ = actions.pair_head_allowed(config, before(1, support=5), dataset, CLASSES)
        self.assertFalse(allowed)
        allowed, _ = actions.pair_head_allowed(
            config, before(4), {"y": np.asarray([0] * 19 + [3] * 30)}, CLASSES,
        )
        self.assertFalse(allowed)
        for broken in ({"support": 40, "recall": 0.0},
                       {"support": True, "confusion": {}},
                       {"support": 40, "confusion": dict.fromkeys(CLASSES, 1)}):
            allowed, _ = actions.pair_head_allowed(
                config, {"groups": {"class:Acetaldehyde": broken}}, dataset, CLASSES,
            )
            self.assertFalse(allowed)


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
