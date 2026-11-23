import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.panel_head import apply_panel_head, fit_panel_head, validate_panel_head


class PanelHeadTests(unittest.TestCase):
    def setUp(self):
        self.classes = ["Ethanol", "Ethylene", "Acetaldehyde", "Acetone", "Toluene", "Ammonia"]
        self.paths = [f'[["key","features"],["index",{i}]]' for i in range(128)]
        self.y = np.repeat(np.arange(6), 20)
        self.x = np.random.default_rng(41).normal(size=(len(self.y), 128))
        self.head = fit_panel_head(self.x, self.y, self.classes)

    def test_only_unanimous_pair_vote_changes_prediction(self):
        for panel in self.head["panels"]:
            panel["weights"] = np.zeros((96, 6)).tolist()
            panel["bias"] = [0, 1, 0, 0, 0, 0]
        parent = np.array([[.6, .2, .1, .1, 0, 0], [.1, .1, .8, 0, 0, 0]])
        x = self.x[:2]
        result = apply_panel_head(self.head, self.classes, x, parent)
        np.testing.assert_array_equal(result[0], [.2, .6, .1, .1, 0, 0])
        np.testing.assert_array_equal(result[1], parent[1])
        for bias in ([2, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]):
            self.head["panels"][0]["bias"] = bias
            np.testing.assert_array_equal(apply_panel_head(self.head, self.classes, x, parent), parent)

    def test_support_schema_and_nonfinite_state(self):
        validate_panel_head(self.head, self.classes, self.paths)
        with self.assertRaises(ValueError):
            fit_panel_head(self.x[:-1], self.y[:-1], self.classes)
        with self.assertRaises(ValueError):
            validate_panel_head(self.head, self.classes, self.paths[::-1])
        self.head["panels"][2]["weights"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_panel_head(self.head, self.classes, self.paths)


if __name__ == "__main__":
    unittest.main()
