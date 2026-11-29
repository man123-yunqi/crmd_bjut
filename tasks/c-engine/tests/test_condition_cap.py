"""Condition-wise train-target prediction ceilings."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.model import Model
from baselines.train import _fit_condition_normalization
from test_condition import PATHS, synthetic


class ConditionCapTest(unittest.TestCase):
    def make_model(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=5)
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(x, clusters=2)
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x), columns="settings",
                                          settings_mean=settings_mean, settings_std=settings_std)
        return model, x

    def test_cap_roundtrip_uses_row_condition(self):
        model, x = self.make_model()
        model.set_condition_predict_cap(.95, [80.0, 110.0], len(x))
        raw = Model.load(self._save(model)).predict(x)  # first persisted state includes the cap
        labels = model.condition_labels(x)
        expected = np.minimum(raw, np.asarray([80.0, 110.0])[labels])
        # Compare against an uncapped clone rather than the already capped prediction.
        uncapped = Model.load(self._save(model))
        uncapped.meta["condition_predict_cap"] = None
        uncapped.condition_cap = None
        expected = np.minimum(uncapped.predict(x), np.asarray([80.0, 110.0])[labels])
        np.testing.assert_array_equal(model.predict(x), expected)
        loaded = Model.load(self._save(model))
        np.testing.assert_array_equal(loaded.predict(x), expected)
        self.assertEqual(loaded.meta["condition_predict_cap"]["quantile"], .95)

    def test_cap_modes_are_mutually_exclusive(self):
        model, _ = self.make_model()
        model.set_condition_predict_cap(.95, [80.0, 110.0], 400)
        model.set_predict_cap(250)
        self.assertIsNone(model.condition_cap)
        self.assertEqual(model.cap, 250)
        model.set_condition_predict_cap(.95, [80.0, 110.0], 400)
        self.assertIsNone(model.cap)
        self.assertIsNotNone(model.condition_cap)

    def test_invalid_or_mismatched_cap_is_rejected(self):
        model, _ = self.make_model()
        with self.assertRaises(ValueError):
            model.set_condition_predict_cap(0, [80.0, 110.0], 400)
        with self.assertRaises(ValueError):
            model.set_condition_predict_cap(.95, [80.0], 400)
        model.set_condition_predict_cap(.95, [80.0, 110.0], 400)
        model.condition_cap = None
        with self.assertRaises(ValueError):
            model.validate()

    @staticmethod
    def _save(model):
        temporary = tempfile.TemporaryDirectory()
        path = Path(temporary.name) / "checkpoint.npz"
        model.save(path)
        # Keep the temporary directory alive through the returned checkpoint's loader.
        model._test_temporary = temporary
        return path


if __name__ == "__main__":
    unittest.main()
