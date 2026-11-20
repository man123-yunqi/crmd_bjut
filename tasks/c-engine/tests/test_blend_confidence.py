"""Tests for the operating-condition confidence taper on the parent anchor (issue #9)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.model import Model
from baselines.train import _fit_condition_normalization, blend_confidence_from_train

PATHS = [f"f{i}" for i in range(24)]


def synthetic(rows=400, seed=11):
    rng = np.random.default_rng(seed)
    settings = np.repeat(np.array([[-0.0005, 0.0, 100.0], [0.0012, 0.25, 60.0]]), rows // 2, axis=0)
    sensors = rng.normal(0, 1, (rows, 21)) + np.repeat([[10.0] * 21, [-5.0] * 21], rows // 2, axis=0)
    x = np.c_[sensors, settings]
    y = 100.0 + 20.0 * np.sin(np.arange(rows) / 9.0)
    return x, y


def conditioned(seed):
    x, y = synthetic(seed=seed)
    model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
    centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(x, clusters=2)
    model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x), columns="settings",
                                      settings_mean=settings_mean, settings_std=settings_std)
    return x, y, model


class BlendConfidenceTest(unittest.TestCase):
    def test_weights_stay_within_bounds_and_taper_far_rows(self):
        x, y, model = conditioned(seed=11)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=2)
        confidence = blend_confidence_from_train(x, model, min_support=20)
        model.set_parent_blend(parent, 0.45, confidence=confidence)
        weights = model._blend_weights(x)
        self.assertTrue(np.all(weights >= 0))
        self.assertTrue(np.all(weights <= 0.45 + 1e-12))
        far = x[:1].copy()
        far[0, -1] = 60.0
        self.assertLessEqual(model._blend_weights(far)[0], 0.45)

    def test_confidence_roundtrip_preserves_predictions(self):
        x, y, model = conditioned(seed=12)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=3)
        model.set_parent_blend(parent, 0.4, confidence=blend_confidence_from_train(x, model))
        before = model.predict(x)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            model.save(path)
            loaded = Model.load(path)
        np.testing.assert_allclose(before, loaded.predict(x), rtol=0, atol=1e-12)
        self.assertIsNotNone(loaded.blend["confidence"])
        self.assertEqual(loaded.blend["confidence"]["method"], "distance_taper")

    def test_invalid_confidence_rejected(self):
        x, y, model = conditioned(seed=13)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=4)
        model.set_parent_blend(parent, 0.4, confidence=blend_confidence_from_train(x, model))
        model.meta["parent_blend"]["confidence"]["q_high"] = model.meta["parent_blend"]["confidence"]["q_low"]
        with self.assertRaises(ValueError):
            Model.load(self._saved(model))

    def test_fixed_anchor_without_confidence(self):
        x, y, model = conditioned(seed=14)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=5)
        model.set_parent_blend(parent, 0.5)
        weights = model._blend_weights(x)
        np.testing.assert_allclose(weights, np.full(len(x), 0.5))

    def test_prediction_taper_falls_back_at_high_rul(self):
        x, y, model = conditioned(seed=15)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=6)
        model.set_parent_blend(parent, 0.9, confidence={"method": "prediction_taper", "t_low": 180.0, "t_high": 320.0})
        low = np.full(5, 100.0)
        high = np.full(5, 320.0)
        self.assertTrue(np.allclose(model._blend_weights(x[:5], low), 0.9))
        self.assertTrue(np.allclose(model._blend_weights(x[:5], high), 0.0))
        mid = np.full(5, 250.0)
        expected = 0.9 * (320.0 - 250.0) / (320.0 - 180.0)
        self.assertTrue(np.allclose(model._blend_weights(x[:5], mid), expected))
        with self.assertRaises(ValueError):
            model.set_parent_blend(parent, 0.9, confidence={"method": "prediction_taper", "t_low": 320.0, "t_high": 180.0})

    def test_prediction_taper_floor_survives_reload(self):
        x, y, model = conditioned(seed=15)
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=6)
        confidence = {"method": "prediction_taper", "t_low": 80., "t_high": 220.,
                      "minimum_alpha": 0.45}
        model.set_parent_blend(parent, 0.9, confidence=confidence)
        loaded = Model.load(self._saved(model))
        np.testing.assert_allclose(loaded._blend_weights(x[:4], np.array([50., 120., 200., 250.])),
                                   [.9, .9 * 100 / 140, .45, .45])
        with self.assertRaises(ValueError):
            model.set_parent_blend(parent, 0.9, confidence={**confidence, "minimum_alpha": 0.95})
        np.testing.assert_array_equal(model.predict(x), loaded.predict(x))

    def _saved(self, model):
        temporary = tempfile.mkdtemp()
        path = Path(temporary) / "checkpoint.npz"
        model.save(path)
        return path


if __name__ == "__main__":
    unittest.main()
