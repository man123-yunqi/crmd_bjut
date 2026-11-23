import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.log_mlp_head import apply_log_mlp_head, fit_log_mlp_head, validate_log_mlp_head


class LogMlpHeadTests(unittest.TestCase):
    def setUp(self):
        self.classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        self.paths = [f'[["key","features"],["index",{i}]]' for i in range(128)]
        self.y = np.repeat(np.arange(6), 20)
        self.x = np.random.default_rng(41).normal(size=(len(self.y), 128))
        self.head = fit_log_mlp_head(self.x, self.y, self.classes, self.paths)

    def test_override_only_when_parent_uncertain_and_head_confident(self):
        self.head["w1"] = np.zeros((128, 32)).tolist()
        self.head["b1"] = np.zeros(32).tolist()
        self.head["w2"] = np.zeros((32, 6)).tolist()
        self.head["b2"] = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        parent = np.array([
            [0.10, 0.60, 0.10, 0.10, 0.05, 0.05],
            [0.95, 0.01, 0.01, 0.01, 0.01, 0.01],
        ])
        result = apply_log_mlp_head(self.head, self.classes, self.x[:2], parent)
        self.assertEqual(int(result[0].argmax()), 0)
        np.testing.assert_array_equal(result[1], parent[1])

    def test_flat_head_does_not_override(self):
        self.head["w1"] = np.zeros((128, 32)).tolist()
        self.head["b1"] = np.zeros(32).tolist()
        self.head["w2"] = np.zeros((32, 6)).tolist()
        self.head["b2"] = [0.0] * 6
        parent = np.array([[0.10, 0.60, 0.10, 0.10, 0.05, 0.05]])
        np.testing.assert_array_equal(
            apply_log_mlp_head(self.head, self.classes, self.x[:1], parent), parent)

    def test_support_schema_and_nonfinite_state(self):
        validate_log_mlp_head(self.head, self.classes, self.paths)
        with self.assertRaises(ValueError):
            fit_log_mlp_head(self.x[:-1], self.y[:-1], self.classes, self.paths)
        with self.assertRaises(ValueError):
            validate_log_mlp_head(self.head, self.classes, self.paths[::-1])
        self.head["w1"][0][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_log_mlp_head(self.head, self.classes, self.paths)


if __name__ == "__main__":
    unittest.main()
