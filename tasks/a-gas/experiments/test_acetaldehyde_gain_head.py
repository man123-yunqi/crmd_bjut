import unittest

from acetaldehyde_gain_head import (
    AcetaldehydeGainHead, InsufficientEvidence, finite_sample_limit, fit_head, gain_invariant_features, np,
)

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

    def test_shared_scaling_matches_old_projection_with_masked_columns(self):
        core = FixedCore()
        full_state = [np.ones(128), np.full(128, 2.0), np.r_[0.0, 1.0, np.zeros(127)]]
        panel_mean = np.r_[1.0, np.zeros(127)]
        panel_scale = np.r_[2.0, np.ones(127)]
        main = {"state": full_state, "threshold": .5, "reverse_threshold": -.5}
        panel = {**main, "state": [panel_mean, panel_scale, full_state[2]]}
        head = {**main, "confirmations": [panel]}
        x = np.zeros((3, 128))
        x[:, 0] = [1, -1, -1]
        shared = AcetaldehydeGainHead(core, head)
        repeated = AcetaldehydeGainHead(core, head, shared_projection=False)
        self.assertTrue(shared.shared_projection)
        np.testing.assert_array_equal(shared.predict(x), repeated.predict(x))

    def test_envelope_allows_a_second_source_shape_and_rejects_unseen_shape(self):
        core = FixedCore()
        x = np.zeros((3, 128))
        x[0, 0] = 1
        x[1, :8] = -1
        known = gain_invariant_features(x)
        state = [np.zeros(128), np.ones(128), np.r_[0, 1, np.zeros(127)]]
        main = {"state": state, "threshold": .5, "reverse_threshold": -.5}
        centers = np.zeros((2, 2, 128))
        centers[1, 1] = known[0]
        envelope = {"centers": centers, "scales": np.ones((2, 128)), "limits": [0, 0]}
        model = AcetaldehydeGainHead(core, {**main, "support_envelope": envelope})
        np.testing.assert_array_equal(model.predict(x).argmax(axis=1), [1, 1, 2])

    def test_extended_support_needs_pair_dominance_and_peak_evidence(self):
        core = FixedCore()
        core.predict = lambda x: np.array([
            [1, 0, 0, 0, 0, 0], [.6, 0, .4, 0, 0, 0],
            [1, 0, 0, 0, 0, 0], [.6, 0, .4, 0, 0, 0],
        ])[:len(x)]
        x = np.eye(128)[[0, 0, 1, 2]]
        centers = np.zeros((2, 2, 128))
        centers[1, 1] = gain_invariant_features(x)[3]
        scales = np.ones((2, 128))
        scales[1, 1] = .5
        envelope = {"centers": centers, "scales": scales, "limits": [0, 0],
                    "extended_limits": [1, 1], "peak_limits": [4, 4]}
        state = [np.zeros(128), np.ones(128), np.r_[1, np.zeros(128)]]
        model = AcetaldehydeGainHead(core, {"state": state, "threshold": .5, "support_envelope": envelope})
        np.testing.assert_array_equal(model.predict(x).argmax(axis=1), [1, 0, 0, 1])

    def test_finite_sample_limit_uses_a_held_out_order_statistic(self):
        self.assertEqual(finite_sample_limit(np.arange(15)), 14)
        self.assertEqual(finite_sample_limit(np.arange(30)), 27)

    def test_apply_preserves_cached_core_probabilities(self):
        core = FixedCore()
        x = np.zeros((3, 128))
        x[:, 0] = [1, -1, -1]
        state = [np.zeros(128), np.ones(128), np.r_[0, 1, np.zeros(127)]]
        model = AcetaldehydeGainHead(core, {"state": state, "threshold": .5, "reverse_threshold": -.5})
        cached = core.predict(x)
        cached.flags.writeable = False
        np.testing.assert_array_equal(model.apply(x, cached), model.predict(x))
        np.testing.assert_array_equal(cached.argmax(axis=1), [0, 1, 2])

    def test_rival_is_used_only_for_extended_forward_corrections(self):
        core = FixedCore()
        core.predict = lambda x: np.eye(len(CLASSES))[[0, 0, 1, 2]][:len(x)]
        x = np.eye(128)[:4]
        centers = np.zeros((2, 2, 128))
        centers[1, 0] = gain_invariant_features(x)[1]
        envelope = {"centers": centers, "scales": np.ones((2, 128)), "limits": [0, 0],
                    "extended_limits": [1, 1], "peak_limits": [4, 4]}
        state = [np.zeros(128), np.ones(128), np.r_[0, 1, 1, -1, np.zeros(125)]]
        coefficients = np.zeros((129, len(CLASSES)))
        acetone = CLASSES.index("Acetone")
        coefficients[0, acetone] = 1
        model = AcetaldehydeGainHead(core, {
            "state": state, "threshold": .5, "reverse_threshold": -.5, "support_envelope": envelope,
            "rival_head": [np.zeros(128), np.ones(128), coefficients],
        })
        np.testing.assert_array_equal(model.predict(x).argmax(axis=1), [acetone, 1, 0, 2])


if __name__ == "__main__":
    unittest.main()
