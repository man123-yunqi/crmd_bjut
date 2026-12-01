"""Task A stop-loss state must not suppress retries after data or failure changes."""
import unittest
from harness.sdk_runner import _gas_head_stop


class AStopTests(unittest.TestCase):
    def row(self, **changes):
        row = dict(decision="reject", error=None,
                   action={"name": "fit_ethylene_head"},
                   experiment_signature={"train_sha256": "batch"},
                   local_safety_gate={"metric_ok": False})
        row.update(changes)
        return row

    def test_two_measured_rejections(self):
        self.assertFalse(_gas_head_stop([self.row()], "batch"))
        self.assertTrue(_gas_head_stop([self.row(), self.row()], "batch"))
        self.assertFalse(_gas_head_stop([self.row(), self.row()], "new-batch"))

    def test_error_success_keep_and_other_gate_reset(self):
        for change in ({"error": "timeout"}, {"decision": "accept"},
                       {"decision": "keep"}, {"local_safety_gate": {"metric_ok": True}},
                       {"action": {"name": "retrain"}}):
            self.assertFalse(_gas_head_stop([self.row(), self.row(**change)], "batch"))

    def test_alternating_heads_still_stops(self):
        self.assertTrue(_gas_head_stop([self.row(), self.row(
            action={"name": "fit_within_sensor_head"})], "batch"))
