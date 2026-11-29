"""Issue #11: reuse one preprocessing pass and skip mid-run validation without changing the fit."""
import inspect
import unittest

import numpy as np

from baselines import train as module
from baselines.model import Model

PATHS = ["feature_%02d" % i for i in range(24)]


def _toy(rows=64, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 24))
    y = np.abs(rng.normal(loc=120.0, scale=60.0, size=rows))
    return x, y


class PrepareReuseTest(unittest.TestCase):
    def _fresh(self, x, y):
        return Model("regression", PATHS, [], x, y, hidden=8, seed=42)

    def test_fit_prepared_matches_fit(self):
        x, y = _toy()
        left, right = self._fresh(x, y), self._fresh(x, y)
        left.fit(x, y, 3)
        right.fit_prepared(*right.prepare(x, y), 3)
        for name in ("w1", "b1", "w2", "b2"):
            self.assertTrue(np.array_equal(left.params[name], right.params[name]))

    def test_single_epoch_equivalence(self):
        x, y = _toy(rows=32, seed=11)
        left, right = self._fresh(x, y), self._fresh(x, y)
        self.assertEqual(left.fit(x, y, 1)[0], right.fit_prepared(*right.prepare(x, y), 1)[0])
        self.assertTrue(np.array_equal(left.params["w1"], right.params["w1"]))

    def test_prepare_rejects_bad_targets(self):
        x, y = _toy(rows=8)
        with self.assertRaises(ValueError):
            self._fresh(x, y).prepare(x, y[:-1])


class SpeedupDefaultsTest(unittest.TestCase):
    def test_flags_default_off(self):
        params = inspect.signature(module.train_run).parameters
        self.assertIs(params["preprocess_once"].default, False)
        self.assertEqual(params["validation_every"].default, 1)


if __name__ == "__main__":
    unittest.main()
