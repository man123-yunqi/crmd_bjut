import unittest

from contest_scoring import compare_replays, efficiency_rank, recovery, score, stability, stage_gain
from v10_trigger import retention_losses


class ScoreTests(unittest.TestCase):
    def test_stage_formula_and_clip_after_averaging(self):
        self.assertEqual(stage_gain("C", 90, 100, 80), .5)
        inputs = {
            "A": {"a1": dict(measured=.9, baseline=.4, reference=.65),
                  "a2": dict(measured=.25, baseline=.5, reference=.75)},
            "B": {"b1": dict(measured=90, baseline=100, reference=80)},
            "C": {"c1": dict(measured=140, baseline=100, reference=80)},
        }
        result = score(inputs)
        self.assertEqual(result["drift_points"], 5)
        self.assertAlmostEqual(result["team_mean_gain"], -1 / 3)
        self.assertEqual(result["resource_points"], 0)

    def test_actual_cost_and_missing_cohort(self):
        inputs = {
            "A": {"a": dict(measured=.75, baseline=.5, reference=1)},
            "B": {"b": dict(measured=90, baseline=100, reference=80)},
            "C": {"c": dict(measured=90, baseline=100, reference=80)},
        }
        resources = dict(cpu_core_seconds=3600, gpu_seconds=0, settled_tokens=500_000, released_labels=250)
        result = score(inputs, resources)
        self.assertEqual(result["cost"], 1.75)
        self.assertAlmostEqual(result["efficiency"], .5 / 1.75)
        self.assertIsNone(result["resource_points"])
        self.assertEqual(score(inputs, resources, [])["resource_points"], 5)

    def test_ties_and_ten_team_boundaries(self):
        self.assertEqual(efficiency_rank(.5, [.8, .5, .2]), {"rank": 2.5, "teams": 4, "points": 3})
        self.assertEqual([efficiency_rank(10, [11] * i + [9] * (9 - i))["points"]
                          for i in range(10)], [5, 5, 4, 4, 3, 3, 2, 2, 1, 1])

    def test_zero_tolerance_and_invalid_reference(self):
        inputs = {task: {"s": dict(measured=.5, baseline=.5,
                                   reference=1 if task == "A" else 0)}
                  for task in ("A", "B", "C")}
        inputs["A"]["s"]["measured"] += 1e-13
        self.assertEqual(score(inputs)["team_mean_gain"], 0)
        self.assertEqual(score(inputs)["resource_points"], 0)
        with self.assertRaises(ValueError):
            stage_gain("A", .8, .7, .7)

    def test_retention_guard_and_comparison(self):
        def diagnostics(f1, recall):
            return {"metrics": {"accuracy": .8, "macro_f1": f1},
                    "groups": {"class:Ethanol": {"support": 20, "macro_f1": .8, "recall": recall}}}

        old, new = diagnostics(.70, .90), diagnostics(.75, .85)
        self.assertEqual(retention_losses(old, new), ["class:Ethanol.recall"])
        frame = dict(round=1, stage="s", train_sha256="train", validation_sha256="valid")
        report = {"original": {"rounds": [{**frame, "selected": old}], "summary": {"cpu_s": 1}},
                  "protected": {"rounds": [{**frame, "selected": new}], "summary": {"cpu_s": 2}}}
        pair = compare_replays(report)["protected"]
        self.assertTrue(pair["stage_end_f1_non_decreasing"])
        self.assertEqual(pair["round_regressions"][1]["groups"], ["class:Ethanol"])
        report["protected"]["rounds"][0]["validation_sha256"] = "different"
        with self.assertRaises(ValueError):
            compare_replays(report)

    def test_recovery_resets_at_the_next_drift_boundary(self):
        result = recovery("A", {"a": .8, "b": .6, "c": .7, "d": .62, "e": .65}, ["b", "d"])
        self.assertIsNone(result["events"]["b"]["stages_until_recovery"])
        self.assertEqual(result["events"]["d"]["stages_until_recovery"], 2)
        self.assertEqual(result["points"], 1.25)
        self.assertEqual(recovery("B", {"pre": 90, "post": 100}, ["post"])["points"], 5)
        self.assertEqual(recovery("A", {"s": .4}, [])["points"], 5)

    def test_stability_uses_inverted_rmse_ratio_and_zero_denominator(self):
        result = stability("C", {"old": {"at_stage": 9, "final": 10},
                                  "zero": {"at_stage": 4, "final": 0}})
        self.assertAlmostEqual(result["batches"]["old"]["retention"], .9)
        self.assertAlmostEqual(result["batches"]["zero"]["retention"], 1)
        self.assertAlmostEqual(result["points"], (5 * .9 / .95 + 5) / 2)

    def test_all_five_parts_and_partial_inputs(self):
        stages = {"A": {"s": dict(measured=1, baseline=0, reference=1)}}
        stages.update({task: {"s": dict(measured=1, baseline=2, reference=1)} for task in ("B", "C")})
        costs = dict(cpu_core_seconds=3600, gpu_seconds=0, settled_tokens=0, released_labels=0)
        self.assertIsNone(score(stages, costs, [])["total_points"])
        result = score(stages, costs, [], drift_starts={task: [] for task in stages},
                       historical={task: {"old": {"at_stage": 1, "final": 1}} for task in stages})
        self.assertEqual(result["worst_stage_points"], 5)
        self.assertEqual(result["total_points"], 35)

    def test_exact_recovery_boundary_and_positive_resource_cost(self):
        self.assertEqual(recovery("A", {"pre": .8, "post": .72}, ["post"])["points"], 5)
        self.assertEqual(recovery("A", {"pre": .8, "post": .71999999999}, ["post"])["points"], 0)
        self.assertEqual(recovery("B", {"pre": 81, "post": 90}, ["post"])["points"], 5)
        stages = {"A": {"s": dict(measured=0, baseline=0, reference=1)}}
        stages.update({task: {"s": dict(measured=2, baseline=2, reference=1)} for task in ("B", "C")})
        with self.assertRaisesRegex(ValueError, "cost must be positive"):
            score(stages, {"cpu_core_seconds": 0, "gpu_seconds": 0, "settled_tokens": 0, "released_labels": 0})


if __name__ == "__main__":
    unittest.main()
