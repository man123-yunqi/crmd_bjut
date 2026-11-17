"""Tests for operating-condition sensor normalization (issue #5 P1 mechanism)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.model import Model
from baselines.train import _fit_condition_normalization

PATHS = [f"f{i}" for i in range(24)]


def synthetic(rows=400, seed=7):
    """C feature layout: 21 sensor columns followed by 3 settings columns."""
    rng = np.random.default_rng(seed)
    settings = np.repeat(np.array([[-0.0005, 0.0, 100.0], [0.0012, 0.25, 60.0]]), rows // 2, axis=0)
    sensors = rng.normal(0, 1, (rows, 21)) + np.repeat([[10.0] * 21, [-5.0] * 21], rows // 2, axis=0)
    x = np.c_[sensors, settings]
    y = 100.0 + 20.0 * np.sin(np.arange(rows) / 9.0)
    return x, y


class ConditionNormalizationTest(unittest.TestCase):
    def test_kmeans_is_deterministic(self):
        x, _ = synthetic()
        first = _fit_condition_normalization(x, clusters=2)
        second = _fit_condition_normalization(x, clusters=2)
        for left, right in zip(first, second, strict=True):
            if left is None or right is None:
                self.assertIsNone(left)
                self.assertIsNone(right)
                continue
            np.testing.assert_array_equal(left, right)

    def test_settings_roundtrip_preserves_predictions(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(x, clusters=2)
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x), columns="settings",
                                          settings_mean=settings_mean, settings_std=settings_std)
        before = model.predict(x)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            model.save(path)
            loaded = Model.load(path)
        np.testing.assert_allclose(before, loaded.predict(x), rtol=0, atol=1e-12)
        stored = loaded.meta["condition_normalization"]
        self.assertEqual(stored["method"], "kmeans6")
        self.assertEqual(stored["columns"], "settings")
        self.assertIsNotNone(loaded.condition)
        self.assertEqual(np.asarray(stored["settings_mean"]).shape, (3,))

    def test_prefix3_legacy_roundtrip(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(
            x, clusters=2, columns="prefix3")
        self.assertIsNone(settings_mean)
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x))
        before = model.predict(x)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            model.save(path)
            loaded = Model.load(path)
        np.testing.assert_allclose(before, loaded.predict(x), rtol=0, atol=1e-12)
        self.assertEqual(loaded.meta["condition_normalization"]["columns"], "prefix3")

    def test_old_checkpoint_still_loads(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        before = model.predict(x)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            model.save(path)
            loaded = Model.load(path)
        self.assertIsNone(loaded.condition)
        np.testing.assert_allclose(before, loaded.predict(x), rtol=0, atol=1e-12)

    def test_normalized_differs_from_plain_for_shifted_settings(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(x, clusters=2)
        plain = model.normalized(x)
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x), columns="settings",
                                          settings_mean=settings_mean, settings_std=settings_std)
        conditioned = model.normalized(x)
        self.assertFalse(np.allclose(plain, conditioned))

    def test_mismatched_state_is_rejected(self):
        x, y = synthetic()
        model = Model("regression", PATHS, [], x, y, hidden=8, seed=1)
        centers, sensor_mean, sensor_std, settings_mean, settings_std = _fit_condition_normalization(x, clusters=2)
        model.set_condition_normalization(centers, sensor_mean, sensor_std, len(x), columns="settings",
                                          settings_mean=settings_mean, settings_std=settings_std)
        model.condition = None
        with self.assertRaises(ValueError):
            model.validate()


class ParentBlendTest(unittest.TestCase):
    def test_blend_roundtrip_and_alpha_extremes(self):
        x, y = synthetic()
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=2)
        child = Model("regression", PATHS, [], x, y * 0.5 + 10.0, hidden=8, seed=3)
        standalone = child.predict(x)
        parent_value = parent.predict(x)
        child.set_parent_blend(parent, 0.75)
        blended = child.predict(x)
        np.testing.assert_allclose(blended, 0.75 * standalone + 0.25 * parent_value, rtol=0, atol=1e-10)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.npz"
            child.save(path)
            loaded = Model.load(path)
        np.testing.assert_allclose(blended, loaded.predict(x), rtol=0, atol=1e-12)
        self.assertIsNotNone(loaded.blend)

    def test_alpha_one_matches_new_model(self):
        x, y = synthetic()
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=2)
        child = Model("regression", PATHS, [], x, y * 0.5 + 10.0, hidden=8, seed=3)
        before = child.predict(x)
        child.set_parent_blend(parent, 1.0)
        np.testing.assert_allclose(before, child.predict(x), rtol=0, atol=1e-10)

    def test_invalid_alpha_and_schema_are_rejected(self):
        x, y = synthetic()
        parent = Model("regression", PATHS, [], x, y, hidden=8, seed=2)
        child = Model("regression", PATHS, [], x, y, hidden=8, seed=3)
        with self.assertRaises(ValueError):
            child.set_parent_blend(parent, 0)
        other = Model("regression", [f"g{i}" for i in range(24)], [], x, y, hidden=8, seed=4)
        with self.assertRaises(ValueError):
            child.set_parent_blend(other, 0.5)
        child.set_parent_blend(parent, 0.5)
        child.blend = None
        with self.assertRaises(ValueError):
            child.validate()


if __name__ == "__main__":
    unittest.main()
