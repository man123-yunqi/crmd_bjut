import unittest

from toluene_guard import TolueneGuard, np


class FixedModel:
    meta = {"classes": ["Ethanol", "Ethylene", "Toluene"], "paths": ["sensor"]}

    def __init__(self, predictions):
        self.probabilities = np.eye(3)[predictions]

    def predict(self, x):
        return self.probabilities[x[:, 0].astype(int)]


class TolueneGuardTests(unittest.TestCase):
    def test_protects_new_false_positives_and_lost_true_positives(self):
        incumbent = FixedModel([2, 0, 0, 2, 1])
        candidate = FixedModel([1, 2, 1, 2, 0])
        x = np.arange(5)[:, None]
        result = TolueneGuard(candidate, incumbent).predict(x)
        np.testing.assert_array_equal(result.argmax(axis=1), [2, 0, 1, 2, 0])
        np.testing.assert_array_equal(result.argmax(axis=1) == 2, incumbent.predict(x).argmax(axis=1) == 2)
        self.assertEqual(TolueneGuard(candidate, incumbent).predict(x[:0]).shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
