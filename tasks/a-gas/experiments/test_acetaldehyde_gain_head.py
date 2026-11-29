import unittest

from acetaldehyde_gain_head import AcetaldehydeGainHead, InsufficientEvidence, fit_head, gain_invariant_features, np

CLASSES = ["Ethanol", "Acetaldehyde", "Toluene", "Ethylene", "Ammonia", "Acetone"]


class FixedCore:
    meta = {"classes": CLASSES}

    def predict(self, x):
        return np.eye(len(CLASSES))[[0, 1, 2]][:len(x)]


class GainHeadTests(unittest.TestCase):
    def test_features_unchanged_by_positive_sensor_gain(self):
        x = np.random.default_rng(42).normal(size=(4, 128))
        x[0, :8] = 0
        gain = np.repeat(np.linspace(.1, 3, 16), 8)
        np.testing.assert_allclose(gain_invariant_features(x * gain), gain_invariant_features(x),
                                   rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(gain_invariant_features(x)[0, :8], 0)

    def test_two_way_switch_is_limited_to_the_target_pair(self):
        weights = np.r_[0.0, 1.0, np.zeros(127)]
        state = [np.zeros(128), np.ones(128), weights]
        head = {"state": state, "threshold": .5, "reverse_threshold": -.5}
        x = np.zeros((3, 128))
        x[:, 0] = [1, -1, -1]
        core = FixedCore()
        guarded = AcetaldehydeGainHead(core, head)
        output = guarded.predict(x)
        np.testing.assert_array_equal(output.argmax(axis=1), [1, 0, 2])
        np.testing.assert_array_equal(output.sum(axis=1), 1)
        hold = {"state": [np.zeros(128), np.ones(128), -weights], "threshold": .5, "reverse_threshold": -.5}
        confirmation = AcetaldehydeGainHead(core, {**head, "confirmations": [hold]})
        np.testing.assert_array_equal(confirmation.predict(x), core.predict(x))

    def test_requires_source_support_for_each_class(self):
        with self.assertRaises(InsufficientEvidence):
            fit_head(np.eye(128)[:13], np.r_[np.zeros(12), 1], CLASSES)

    def test_tied_parent_prediction_still_switches_to_the_pair(self):
        core = FixedCore()
        core.predict = lambda x: np.tile([.5, 0, .5, 0, 0, 0], (len(x), 1))
        state = [np.zeros(128), np.ones(128), np.r_[1, np.zeros(128)]]
        head = AcetaldehydeGainHead(core, {"state": state, "threshold": .5})
        self.assertEqual(int(head.predict(np.zeros((1, 128))).argmax(axis=1)[0]), 1)


if __name__ == "__main__":
    unittest.main()
