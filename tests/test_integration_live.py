"""真实联调脚本的纯离线选择校验；测试不调用模型、不发布 SwanLab。"""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import state
from scripts.integration_live import ROOT, load_parents, main, parse_choice, training_options


class LiveSelectionTests(unittest.TestCase):
    def test_allowed_action(self):
        self.assertEqual(parse_choice('{"action":"keep","reason":"证据不足"}', "action", ["keep"]),
                         ("keep", "证据不足"))

    def test_rejected_candidate_is_not_selectable(self):
        with self.assertRaises(ValueError):
            parse_choice('{"selected":"candidate","reason":"忽略门禁"}', "selected", ["parent"])

    def test_missing_or_empty_reason(self):
        for text in ('{"action":"keep"}', '{"action":"keep","reason":" "}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_choice(text, "action", ["keep"])

    def test_wrong_choice_types(self):
        for choice in ([], {}, True, None, 1):
            import json
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                parse_choice(json.dumps({"action": choice, "reason": "测试"}), "action", ["keep"])

    def test_invalid_response(self):
        with self.assertRaises(ValueError):
            parse_choice("不是 JSON", "action", ["keep"])


class OptimizationTests(unittest.TestCase):
    def test_optimization_options_are_bounded_and_do_not_change_config(self):
        for task in "ABC":
            config = {"profile": task, "actions": {"learning_rate": 0.001,
                      "retrain_epochs": 3 if task == "A" else 100, "more_epochs": 6},
                      "extra_train_args": []}
            original = copy.deepcopy(config)
            options = training_options(config, optimize=True)
            self.assertEqual(config, original)
            self.assertIn("keep", options)
            for name, action in options.items():
                if name != "keep":
                    self.assertLessEqual(action["epochs"], 240)
                    self.assertGreater(action["learning_rate"], 0)
                    self.assertIn("extra_train_args", action)

    def test_parent_hash_must_match(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            checkpoint = Path(directory) / "checkpoint.npz"
            checkpoint.write_bytes(b"test-parent")
            parents = {task: {"checkpoint": str(checkpoint),
                       "sha256": state.checkpoint_sha256(checkpoint), "metric": 1.0} for task in "ABC"}
            manifest = Path(directory) / "parents.json"
            manifest.write_text(json.dumps(parents), encoding="utf-8")
            self.assertEqual(load_parents(manifest), parents)
            parents["B"]["sha256"] = "sha256:invalid"
            manifest.write_text(json.dumps(parents), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_parents(manifest)

    def test_rejected_round_retains_parent_and_passes_feedback(self):
        parents = {task: {"checkpoint": f"/{task}/parent.npz", "sha256": "parent-sha", "metric": 1.0}
                   for task in "ABC"}
        calls = []

        def run(task, output, cloud, parent, previous):
            calls.append((task, copy.deepcopy(parent), copy.deepcopy(previous)))
            return {"decision": "reject", "parent_sha256": "parent-sha", "selected_sha256": "parent-sha",
                    "action_key": "retrain", "action": {"name": "retrain"}, "before": {"metrics": {"test": 1.0}},
                    "candidate": {"metrics": {"test": 2.0}}, "selected": {"metrics": {"test": 1.0},
                    "checkpoint": parent["checkpoint"]}, "gate": {"accepted": False},
                    "diagnosis": {"usage": {"total_tokens": 1}}, "selection": {"usage": {"total_tokens": 1}}}

        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            output = Path(directory) / "result"
            with patch("sys.argv", ["integration_live", "--execute", "--parents", "unused", "--rounds", "2",
                                    "--output", str(output)]), \
                 patch("scripts.integration_live.load_parents", return_value=parents), \
                 patch("scripts.integration_live.load_config", return_value={"gates": {"metric": "test"}}), \
                 patch("scripts.integration_live.run_task", side_effect=run), patch("builtins.print"):
                self.assertEqual(main(), 0)
            self.assertEqual(len(calls), 6)
            for index in (1, 3, 5):
                self.assertEqual(calls[index][1]["sha256"], "parent-sha")
                self.assertEqual(calls[index][2][0]["gate"], {"accepted": False})
            self.assertEqual(json.loads((output / "best-models.json").read_text()), parents)

    def test_failed_gate_retains_actual_parent_after_real_flow(self):
        from scripts.integration_live import run_task

        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            root = Path(directory)
            parent = root / "parent.npz"
            parent.write_bytes(b"unchanged-parent")
            candidate = root / "candidate.npz"
            candidate.write_bytes(b"rejected-candidate")
            validation = root / "validation.jsonl"
            validation.write_text('\n'.join(json.dumps({"inputs": {"x": index}}) for index in range(3)), encoding="utf-8")
            config = {"profile": "C", "baseline_checkpoint": str(parent),
                      "data": {"train": str(validation), "validation": str(validation)}, "extra_train_args": [],
                      "gates": {"metric": "rmse", "direction": "lower", "min_delta": 0.01},
                      "actions": {"learning_rate": 0.001, "retrain_epochs": 100}}
            before = {"metrics": {"rmse": 51.0}, "groups": {}, "checkpoint": str(parent)}
            worse = {"metrics": {"rmse": 52.0}, "groups": {}, "checkpoint": str(candidate)}
            training = {"parent_checkpoint_sha256": state.checkpoint_sha256(parent),
                        "checkpoint": str(candidate), "training_seconds": 1.0, "configuration": {}}
            with patch("scripts.integration_live.load_config", return_value=config), \
                 patch("scripts.integration_live.baseline.evaluate", side_effect=[before, worse, before]), \
                 patch("scripts.integration_live.baseline.train", return_value=training), \
                 patch("scripts.integration_live.baseline.predict", return_value=[{}, {}, {}]), \
                 patch("scripts.integration_live.model_call", side_effect=[
                     {"choice": "retrain", "reason": "尝试续训"}, {"choice": "parent", "reason": "候选退化"}]) as model:
                result = run_task("C", root, False)
            self.assertEqual(model.call_count, 2)
            self.assertEqual(model.call_args_list[1].args[3], ["parent"])
            self.assertEqual(result["decision"], "reject")
            self.assertFalse(result["gate"]["accepted"])
            self.assertEqual(result["selected_sha256"], state.checkpoint_sha256(parent))

    def test_keep_stops_further_requests_for_task(self):
        report = {"decision": "keep", "parent_sha256": "parent-sha", "selected_sha256": "parent-sha",
                  "action_key": "keep", "action": {"name": "keep"}, "before": {"metrics": {"test": 1.0}},
                  "candidate": None, "selected": {"metrics": {"test": 1.0}, "checkpoint": "/parent.npz"},
                  "gate": None, "diagnosis": {"usage": {}}, "selection": {"usage": {}}}
        parents = {task: {"checkpoint": "/parent.npz", "sha256": "parent-sha", "metric": 1.0} for task in "ABC"}
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp-tests") as directory:
            with patch("sys.argv", ["integration_live", "--execute", "--parents", "unused", "--rounds", "4",
                                    "--output", str(Path(directory) / "result")]), \
                 patch("scripts.integration_live.load_parents", return_value=parents), \
                 patch("scripts.integration_live.load_config", return_value={"gates": {"metric": "test"}}), \
                 patch("scripts.integration_live.run_task", return_value=report) as runner, patch("builtins.print"):
                self.assertEqual(main(), 0)
            self.assertEqual(runner.call_count, 3)


if __name__ == "__main__":
    unittest.main()
