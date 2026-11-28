import unittest

from controlled_resume import unique_rows, trigger
import numpy as np


def score(recall, support=45, f1=None):
    return {"metrics": {"macro_f1": 0.91},
            "groups": {"class:Toluene": {"support": support, "recall": recall,
                                        "macro_f1": recall if f1 is None else f1}}}


class ControlledResumeTests(unittest.TestCase):
    def test_strong_parent_weak_group_takes_priority_over_ethylene_head(self):
        result = trigger(score(0.22), score(0.93), 736, True, "fit_ethylene_head")
        self.assertTrue(result["signal"])
        self.assertEqual(result["action"], "retrain")

    def test_good_parent_does_not_trigger_on_input_shift_alone(self):
        result = trigger(score(0.93), score(0.95), 736, True)
        self.assertFalse(result["signal"])
        self.assertEqual(result["action"], "keep")

    def test_low_validation_support_does_not_trigger(self):
        result = trigger(score(0.22, support=19), score(0.93), 736, True)
        self.assertFalse(result["signal"])

    def test_first_supported_weak_batch_and_budget_shortfall(self):
        previous = score(1.0, support=5)
        result = trigger(score(0.22), previous, 736, False)
        self.assertTrue(result["signal"])
        self.assertEqual((result["action"], result["reason"]), ("keep", "budget"))

    def test_f1_drop_can_trigger_above_low_recall_threshold(self):
        result = trigger(score(0.78, f1=0.63), score(0.90, f1=0.91), 25, True)
        self.assertTrue(result["signal"])

    def test_reordered_renamed_and_reencoded_rows_are_not_new(self):
        seen = set()
        training = {"x": np.array([[2.0, 0.0], [4.0, 5.0], [2.0, -0.0]]),
                    "ids": ["a", "b", "duplicate"], "y": np.array([0, 5, 0])}
        self.assertEqual(unique_rows(training, seen), ([0, 1], [0, 1]))
        recoded = {"x": np.array([[4, 5], [2, 0]]), "ids": ["renamed-b", "renamed-a"],
                   "y": np.array([5, 0])}
        self.assertEqual(unique_rows(recoded, seen), ([0, 1], []))
        result = trigger(score(0.22), score(0.93), 0, True)
        self.assertEqual((result["signal"], result["reason"]), (False, "insufficient_unique_new_rows"))


if __name__ == "__main__":
    unittest.main()
