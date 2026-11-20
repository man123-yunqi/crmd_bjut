"""Regression checks for the optional six-class A path."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.model import Model
from baselines.six_class_head import fit_six_class_head
import numpy as np


class SixClassTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.labels = np.repeat(np.arange(6), 22)
        self.x = rng.normal(size=(6, 128))[self.labels] + rng.normal(0, .03, (132, 128))
        self.classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        self.paths = [json.dumps([["key", "features"], ["index", i]]) for i in range(128)]

    def test_roundtrip_and_batch_independence(self):
        model = Model("classification", self.paths, self.classes, self.x, self.labels)
        with tempfile.TemporaryDirectory() as temp:
            old, new = (Path(temp) / x for x in ("old.npz", "new.npz"))
            model.save(old)
            baseline = model.predict(self.x)
            model.meta["six_class_head"] = fit_six_class_head(self.x, self.labels, self.classes, self.paths)
            model.save(new)
            loaded = Model.load(new)
            scores = loaded.predict(self.x)
            np.testing.assert_allclose(loaded.predict(self.x[[19]]), scores[[19]], atol=1e-12)
            np.testing.assert_allclose(scores, model.predict(self.x), atol=1e-12)
            np.testing.assert_allclose(scores.sum(axis=1), 1)
            self.assertTrue(np.all(scores >= 0))
            np.testing.assert_array_equal(Model.load(old).predict(self.x), baseline)
            loaded.meta["six_class_head"]["scale"][5] = 0
            with self.assertRaises(ValueError):
                loaded.validate()

    def test_small_group_and_wrong_feature_order(self):
        with self.assertRaises(ValueError):
            fit_six_class_head(self.x[3:], self.labels[3:], self.classes, self.paths)
        with self.assertRaises(ValueError):
            fit_six_class_head(self.x, self.labels, self.classes, self.paths[::-1])
