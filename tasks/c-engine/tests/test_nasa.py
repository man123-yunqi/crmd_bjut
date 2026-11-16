"""Unit tests for the NASA score, reports and diagnostics (task C).

Run from the repository root:

    python3 -m unittest discover -s tasks/c-engine/tests -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))

import nasa  # noqa: E402


class ScoreTest(unittest.TestCase):
    def test_zero_error_scores_zero(self):
        self.assertEqual(nasa.nasa_score([100.0], [100.0]), 0.0)

    def test_over_estimation_uses_exp_d_over_ten(self):
        self.assertAlmostEqual(nasa.nasa_score([110.0], [100.0]), math.e - 1, places=12)

    def test_under_estimation_uses_exp_minus_d_over_thirteen(self):
        self.assertAlmostEqual(nasa.nasa_score([87.0], [100.0]), math.e - 1, places=12)

    def test_score_is_mean_of_terms(self):
        predicted = np.array([90.0, 110.0])
        expected = np.array([100.0, 100.0])
        reference = (math.exp(10 / 13) - 1 + math.exp(10 / 10) - 1) / 2
        self.assertAlmostEqual(nasa.nasa_score(predicted, expected), reference, places=12)

    def test_terms_reject_overflow(self):
        with self.assertRaises(ValueError):
            nasa.score_terms([1e5], [0.0])


class MetricsTest(unittest.TestCase):
    def test_regression_metrics(self):
        result = nasa.metrics([0.0, 0.0], [10.0, 20.0])
        self.assertAlmostEqual(result["rmse"], math.sqrt(250), places=12)
        self.assertAlmostEqual(result["mae"], 15.0, places=12)
        self.assertAlmostEqual(result["mean_signed_error"], -15.0, places=12)
        self.assertEqual(result["over_rate"], 0.0)
        self.assertEqual(result["n"], 2)

    def test_validation_errors(self):
        for predicted, expected in (
            ([1.0, 2.0], [1.0]),
            ([], []),
            ([float("nan")], [1.0]),
            ([[1.0]], [[1.0]]),
        ):
            with self.assertRaises(ValueError):
                nasa.metrics(predicted, expected)


class ReportTest(unittest.TestCase):
    def test_rul_bins_use_true_rul_and_skip_empty(self):
        predicted = np.array([20.0, 50.0, 100.0, 180.0])
        expected = np.array([10.0, 60.0, 130.0, 210.0])
        report = nasa.report_by_rul_bin(predicted, expected)
        self.assertEqual(list(report), ["0-50", "50-100", "100-150", "200+"])
        self.assertEqual(report["0-50"]["n"], 1)
        self.assertEqual(report["200+"]["n"], 1)

    def test_bin_edges_must_increase(self):
        with self.assertRaises(ValueError):
            nasa.report_by_rul_bin([1.0], [1.0], edges=(10, 5))

    def test_report_by_meta_field(self):
        predicted = np.array([1.0, 2.0, 3.0])
        expected = np.array([1.0, 4.0, 5.0])
        metas = [{"source_subset": "FD001"}, {"source_subset": "FD004"}, {"source_subset": "FD004"}]
        report = nasa.report_by(predicted, expected, metas, "source_subset")
        self.assertEqual(list(report), ["FD001", "FD004"])
        self.assertEqual(report["FD004"]["n"], 2)
        self.assertAlmostEqual(report["FD001"]["rmse"], 0.0, places=12)

    def test_report_by_requires_aligned_metas(self):
        with self.assertRaises(ValueError):
            nasa.report_by([1.0, 2.0], [1.0, 2.0], [{}], "source_subset")

    def test_full_report_shape(self):
        predicted = np.array([20.0, 50.0, 100.0])
        expected = np.array([10.0, 60.0, 130.0])
        metas = [{"source_subset": "FD001"}] * 3
        report = nasa.full_report(predicted, expected, metas)
        self.assertEqual(set(report), {"overall", "by_subset", "by_rul_bin"})
        self.assertEqual(report["overall"]["n"], 3)


class DiagnosticsTest(unittest.TestCase):
    def test_top_contributions_are_descending(self):
        predicted = np.array([150.0, 120.0, 100.0])
        expected = np.array([100.0, 100.0, 100.0])
        order = nasa.top_contributions(predicted, expected, k=2)
        self.assertEqual(list(order), [0, 1])

    def test_top_k_is_bounded(self):
        with self.assertRaises(ValueError):
            nasa.top_contributions([1.0], [1.0], k=0)

    def test_diagnose_markdown_contains_overall_and_worst_rows(self):
        ids = ["row-a", "row-b"]
        predicted = np.array([100.0, 300.0])
        expected = np.array([100.0, 100.0])
        metas = [{"source_subset": "FD001", "unit": 1, "cycle": 1},
                 {"source_subset": "FD004", "unit": 2, "cycle": 3}]
        text = nasa.diagnose_markdown("demo", ids, predicted, expected, metas, k=1)
        self.assertIn("## demo", text)
        self.assertIn("整体：RMSE", text)
        self.assertIn("row-b", text)
        self.assertIn("| 真实 RUL 区间 |", text)

    def test_read_metas_roundtrip(self):
        rows = [{"id": "a", "meta": {"source_subset": "FD001"}}, {"id": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            metas = nasa.read_metas(path)
        self.assertEqual(metas, [{"source_subset": "FD001"}, {}])


if __name__ == "__main__":
    unittest.main()
