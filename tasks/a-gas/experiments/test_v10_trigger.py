"""Regression cases for the member A trigger and the actual v10 priority block."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from v10_trigger import assess, resolve_action

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from harness import actions

OPTIONS = {"keep": {"name": "keep"}, "retrain": {"name": "retrain", "epochs": 3},
           "fit_ethylene_head": {"name": "fit_ethylene_head", "epochs": 0}}


def scores(recall, support=45, overall=.91):
    return {"metrics": {"macro_f1": overall},
            "groups": {"class:Toluene": {"support": support, "recall": recall}}}


def original_priority_block():
    """Compile the unchanged A priority block in the repository for parity checks."""
    source = ROOT / "harness/sdk_runner.py"
    syntax = ast.parse(source.read_text(encoding="utf-8"))
    train = next(node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name == "train")
    start = next(i for i, node in enumerate(train.body) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "initial_error or not _optional_time_available(config)")
    stop = next(i for i, node in enumerate(train.body) if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "experiment_signature")
    return compile(ast.Module(body=train.body[start:stop], type_ignores=[]), str(source), "exec")


class TriggerTests(unittest.TestCase):
    def test_single_pass_matches_missing_class_and_false_positives(self):
        from v10_trigger_replay import common, evaluate_once, np

        class FixedModel:
            meta = {"classes": ["Ethanol", "Ethylene", "Toluene"], "task": "classification"}

            def __init__(self):
                self.calls = 0

            def predict(self, x):
                self.calls += 1
                return np.eye(3)[[0, 2, 1, 2]]

        model = FixedModel()
        validation = {"x": np.zeros((4, 1)), "y": np.array([0, 0, 1, 1])}
        expected = common.evaluate(model, validation)
        model.calls = 0
        self.assertEqual(evaluate_once(model, validation), expected)
        self.assertEqual(model.calls, 1)

    def resolve(self, recommendation, current, signal, *, enabled=True, budget=True, rejected=(), parent=None):
        return resolve_action(recommendation, OPTIONS, parent or {}, current, signal, enabled=enabled,
                              budget_available=budget, rejected_actions=set(rejected))

    def test_weak_class_bypasses_strong_parent_head_substitution(self):
        current = scores(5 / 45)
        signal = assess(current, scores(1.0, support=5), new_rows=736, input_drift=False)
        self.assertTrue(signal["triggered"])
        self.assertIsNone(signal["weak_classes"]["class:Toluene"]["same_parent_recall_drop"])
        self.assertEqual(self.resolve("retrain", current, signal, enabled=False)[0], "fit_ethylene_head")
        self.assertEqual(self.resolve("retrain", current, signal), ("retrain", "controlled_trigger"))
        self.assertEqual(self.resolve("keep", current, signal), ("retrain", "controlled_trigger"))

    def test_measure_supported_drop_on_same_parent(self):
        self.assertTrue(assess(scores(.73), scores(.90), new_rows=20)["triggered"])
        self.assertFalse(assess(scores(.73), scores(.90, support=5), new_rows=20)["triggered"])

    def test_drift_alone_low_support_and_duplicate_do_not_trigger(self):
        cases = ((scores(.95), scores(.98), 25),
                 (scores(.11, support=5), scores(.9), 40),
                 (scores(.11), scores(.9), 0),
                 (scores(.11), {}, None))
        for current, previous, added in cases:
            with self.subTest(added=added, current=current):
                signal = assess(current, previous, new_rows=added, input_drift=True)
                self.assertFalse(signal["triggered"])
                self.assertEqual(self.resolve("keep", current, signal)[0], "keep")

    def test_budget_and_completed_rejection_take_priority(self):
        current = scores(.11)
        signal = assess(current, {}, new_rows=25)
        self.assertEqual(self.resolve("keep", current, signal, budget=False), ("keep", "budget"))
        self.assertEqual(self.resolve("retrain", current, signal, rejected={"retrain"}),
                         ("keep", "already_rejected"))

    def test_baseline_matches_sdk_source(self):
        code = original_priority_block()
        for recommendation, current, meta, budget in (
            ("keep", scores(.11), {}, True), ("retrain", scores(.11), {}, True),
            ("retrain", scores(.11, overall=.78), {}, True), ("retrain", scores(.11), {}, False),
            ("retrain", scores(.11), {"ethylene_head": True}, True),
        ):
            with self.subTest(recommendation=recommendation, current=current, meta=meta, budget=budget):
                scope = dict(action=OPTIONS[recommendation], actions=actions, before=current,
                             config={"actions": {"learning_rate": .003}}, options=OPTIONS,
                             parent_meta=meta, initial_error=None,
                             fallbacks=[], rejected_actions={}, rnd=SimpleNamespace(dataset_key="A"),
                             _optional_time_available=lambda _: budget)
                exec(code, scope)
                signal = assess(current, {}, new_rows=25)
                action, _ = self.resolve(recommendation, current, signal, enabled=False, budget=budget, parent=meta)
                self.assertEqual(scope["action"]["name"], action)


if __name__ == "__main__":
    unittest.main()
