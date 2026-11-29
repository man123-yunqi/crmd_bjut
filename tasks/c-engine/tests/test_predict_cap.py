"""Tests for the training-only RUL prediction ceiling (issue #5 tail guard)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.model import Model

PATHS = [f"f{i}" for i in range(24)]


def synthetic(rows=120, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (rows, 24))
    y = np.linspace(0.0, 500.0, rows)
    return x, y


class PredictCapTest(unittest.TestCase):
    def test_cap_clips_predictions(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        model.set_predict_cap(250.0)
        prediction = model.predict(x)
        self.assertLessEqual(float(prediction.max()), 250.0)

    def test_cap_roundtrip_and_default_off(self):
        x, y = synthetic()
        plain = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        self.assertIsNone(plain.cap)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            plain.save(path)
            self.assertIsNone(Model.load(path).cap)

            capped = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
            capped.set_predict_cap(321.0)
            capped_path = Path(temporary) / "capped.npz"
            capped.save(capped_path)
            loaded = Model.load(capped_path)
            self.assertEqual(loaded.cap, 321.0)
            np.testing.assert_array_equal(loaded.predict(x), capped.predict(x))

    def test_invalid_cap_rejected(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        for bad in (0.0, -1.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                model.set_predict_cap(bad)


if __name__ == "__main__":
    unittest.main()
