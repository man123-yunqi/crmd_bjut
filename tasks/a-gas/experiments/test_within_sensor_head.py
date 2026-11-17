"""Checkpoint and compatibility checks for the optional second A head."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.ethylene_head import fit_ethylene_head
from baselines.model import Model
from baselines.within_sensor_head import fit_within_sensor_head


class WithinSensorHeadTests(unittest.TestCase):
    def test_saved_second_head_preserves_old_checkpoint_and_prediction_contract(self):
        rng = np.random.default_rng(4)
        labels = np.repeat(np.arange(2), 40)
        x = rng.normal(np.where(labels[:, None] == 0, -2.0, 2.0), .1, (80, 128))
        classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        model = Model("classification", [f"feature-{i}" for i in range(128)], classes, x, labels)
        model.meta["ethylene_head"] = fit_ethylene_head(x, labels, classes)
        with tempfile.TemporaryDirectory() as temp:
            old = Path(temp) / "old.npz"
            new = Path(temp) / "new.npz"
            model.save(old)
            old_bytes = old.read_bytes()
            model.meta["within_sensor_head"] = fit_within_sensor_head(x, labels, classes)
            model.save(new)
            loaded = Model.load(new)
            self.assertEqual(old.read_bytes(), old_bytes)
            self.assertEqual(loaded.meta["epochs"], Model.load(old).meta["epochs"])
            self.assertEqual(loaded.meta["steps"], Model.load(old).meta["steps"])
            scores = loaded.predict(x[:1])
            self.assertEqual(scores.shape, (1, 6))
            self.assertTrue(np.all(np.isfinite(scores)))
            self.assertAlmostEqual(float(scores.sum()), 1)
            self.assertEqual(int((scores[0] == scores[0].max()).sum()), 1)
            del loaded.meta["ethylene_head"]
            with self.assertRaises(ValueError):
                loaded.validate()


if __name__ == "__main__":
    unittest.main()
