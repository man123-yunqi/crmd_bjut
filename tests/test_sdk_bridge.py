"""SDK 桥接安全回归；模型、宿主与小数据明确为测试替身。"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from contest_harness.errors import HarnessError
from contest_harness.round import ModelReceipt, Round

from harness import baseline, gates, sdk_runner, state
from harness.config import DEFAULTS, REPO_ROOT
from harness.sdk_predict import load_backend
from scripts.sdk_smoke import OfflineHost, digest, validate_training_progress


class FakeRound:
    """测试用假宿主，不连接网络，不伪装成平台成绩。"""
    def __init__(self, root):
        self.root = root
        self.dataset_key = "A"
        self.round_index = 1
        self.task = {"task": "classification", "metric": "macro_f1", "metric_direction": "higher"}
        self.data = SimpleNamespace(train_path=root / "train.jsonl", validation_path=root / "validation.jsonl")
        for filename in (self.data.train_path, self.data.validation_path):
            filename.write_text('\n'.join(json.dumps({"id": f"{filename.stem}-{i}", "inputs": {"x": i},
                "answer": "normal" if i % 2 else "fault"}) for i in range(40)), encoding="utf-8")
        self.parent = SimpleNamespace(artifact_id="parent", checkpoint_sha256="sha256:parent")
        self.frame = {"current_validation": {"macro_f1": 0.70}}
        self.limits = {}
        self.wall_seconds = 120
        self.model_name = "offline:fake"
        self.max_output_tokens = 128
        self.call_ids = []
        self.artifacts = []
        self.action = "retrain"
        self.selection = "candidate"
        self.malformed = False
        self.host_score = 0.80
        self.final = None
        self.saved = None
        self.restored = []
        self.model_failure = False
        self.model_inputs = []
        self.model_prompts = []

    def state_workspace(self, path):
        path.mkdir()
        return path

    def history(self):
        return [{"id": "previous-round", "round_index": 0}]

    def model(self, messages, **options):
        if self.model_failure:
            raise HarnessError("MODEL_RECEIPT_INVALID")
        identity = f"offline-{len(self.call_ids)}"
        self.call_ids.append(identity)
        body = json.loads(messages[-1]["content"])
        self.model_inputs.append(body)
        self.model_prompts.append(messages[0]["content"])
        if "allowed_artifact_ids" in body:
            value = {"selected_artifact_id": self.selection, "reason": "测试选择"}
        else:
            value = {"recommended_action": self.action, "cause": "测试假设", "severity": "medium"}
        return ModelReceipt(identity, {"choices": [{"message": {"content": "bad-json" if self.malformed else json.dumps(value)}}]})

    def submit_candidate(self, directory, **kwargs):
        self.submitted = kwargs
        return {"artifact_id": "candidate", "summary": {"metrics": {self.task["metric"]: self.host_score}}}

    def restore_artifact(self, identity, path):
        self.restored.append(identity)
        path.mkdir()
        return path

    def save_state(self, directory):
        self.saved = json.loads((directory / "sdk-state.json").read_text(encoding="utf-8"))
        self.decision = json.loads((directory / "last-decision.json").read_text(encoding="utf-8"))
        self.archived = {path.name: json.loads(path.read_text(encoding="utf-8"))
                         for path in (directory / "round-records").glob("*.json")}

    def finish(self, **kwargs):
        self.final = kwargs
        return {"type": "round_ack", "accepted": True}


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rnd = FakeRound(self.root)
        self.config = deepcopy(DEFAULTS)
        self.config.update(profile="A", package_root=str(self.root), python="python")
        self.config["extra_train_args"] = []
        self.config["gates"].update(metric="macro_f1", direction="higher", min_delta=0.005)
        self.config["actions"]["learning_rate"] = 0.003
        self.profile = {"task": "classification", "profile": "A", "classes": ["fault", "normal"]}

    def tearDown(self):
        self.tmp.cleanup()

    def training(self, config, train, validation, parent, output, epochs, lr, stage, batch_size=None):
        self.training_call = {"config": deepcopy(config), "epochs": epochs,
                              "learning_rate": lr, "batch_size": batch_size}
        output = Path(output)
        output.mkdir()
        (output / "checkpoint.npz").write_bytes(b"synthetic-test-only")
        (output / "training.json").write_text("{}")
        (output / "history.jsonl").write_text("{}\n")
        return {"checkpoint": str(output / "checkpoint.npz"), "training_seconds": 0.0001}

    def run_bridge(self, *, after=0.80, saved=None, evaluation_error=None,
                   before_metrics=None, after_metrics=None, before_groups=None, parent_meta=None,
                   archived=None, training_error=None, root_evaluation_error=None):
        before = {"metrics": before_metrics if before_metrics is not None else {"macro_f1": 0.70},
                  "groups": before_groups or {}}
        evaluated = {"metrics": after_metrics if after_metrics is not None else {"macro_f1": after}, "groups": {}}
        if evaluation_error is not None:
            before = evaluation_error
        def setup(rnd, work):
            (work / "project" / "baselines" / "configs").mkdir(parents=True)
            (work / "project" / "baselines" / "__init__.py").write_text("")
            (work / "project" / "baselines" / "configs" / f"{self.profile['profile']}.json").write_text(json.dumps(self.profile))
            return deepcopy(self.config), self.profile, self.root / "parent.npz", {"seed": 42, **(parent_meta or {})}
        original = self.rnd.state_workspace
        def state_workspace(path):
            result = original(path)
            if saved:
                (path / "sdk-state.json").write_text(json.dumps(saved), encoding="utf-8")
            if archived:
                (path / "round-records").mkdir()
                for name, record in archived.items():
                    (path / "round-records" / name).write_text(json.dumps(record), encoding="utf-8")
            return result
        with patch.dict("os.environ", {"CONTEST_WORK": str(self.root / "work")}), \
             patch.object(sdk_runner, "_setup", side_effect=setup), \
             patch.object(self.rnd, "state_workspace", side_effect=state_workspace), \
             patch.object(baseline, "train", side_effect=training_error or self.training), \
             patch.object(baseline, "evaluate", side_effect=(
                 [before, root_evaluation_error, evaluated] if root_evaluation_error is not None
                 else [before, evaluated])) as evaluate_mock:
            self.evaluate_mock = evaluate_mock
            sdk_runner.train(self.rnd)

    def configure_c(self, action="condition_finetune"):
        self.rnd.dataset_key = "C"
        self.rnd.task = {"task": "regression", "metric": "rmse", "metric_direction": "lower", "target_unit": "cycles"}
        self.rnd.frame = {"current_validation": {"rmse": 100.0}}
        self.rnd.host_score = 90.0
        self.rnd.action = action
        self.config.update(profile="C")
        self.config["gates"].update(metric="rmse", direction="lower", min_delta=0.01)
        self.profile = {"task": "regression", "profile": "C", "classes": []}
        for path in (self.rnd.data.train_path, self.rnd.data.validation_path):
            path.write_text('\n'.join(json.dumps({"id": f"{path.stem}-{i}",
                "inputs": {"features": list(range(24))}, "answer": float(100 + i)})
                for i in range(40)), encoding="utf-8")

    def configure_b(self, action="retrain"):
        self.rnd.dataset_key = "B"
        self.rnd.task = {"task": "regression", "metric": "rmse", "metric_direction": "lower", "target_unit": "minutes"}
        self.rnd.frame = {"current_validation": {"rmse": 700.0}}
        self.rnd.host_score = 650.0
        self.rnd.action = action
        self.config.update(profile="B")
        self.config["gates"].update(metric="rmse", direction="lower", min_delta=0.01)
        self.profile = {"task": "regression", "profile": "B", "classes": []}
        for path in (self.rnd.data.train_path, self.rnd.data.validation_path):
            path.write_text('\n'.join(json.dumps({"id": f"{path.stem}-{i}",
                "inputs": {"features": list(range(34))}, "answer": float(100 + i * 20)})
                for i in range(60)), encoding="utf-8")

    def configure_a_head(self, macro_f1=0.92):
        classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        self.rnd.dataset_key = "A"
        self.rnd.frame = {"current_validation": {"macro_f1": macro_f1, "accuracy": 0.97}}
        self.rnd.action = "retrain"
        self.profile = {"task": "classification", "profile": "A", "classes": classes}
        rows = [{"id": f"{name}-{index}", "inputs": {"x": column * 100 + index}, "answer": name}
                for column, name in enumerate(classes) for index in range(20)]
        payload = "\n".join(json.dumps(row) for row in rows)
        for path in (self.rnd.data.train_path, self.rnd.data.validation_path):
            path.write_text(payload, encoding="utf-8")

    def test_condition_risk_rejects_better_rmse_despite_model_selection(self):
        self.configure_c()
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 1001.0, "max_overestimate": 9.0})
        self.assertTrue(self.rnd.decision["local_safety_gate"]["accepted"])
        self.assertTrue(self.rnd.decision["platform_gate"]["accepted"])
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(self.rnd.model_inputs[-1]["allowed_artifact_ids"], ["parent"])
        self.assertEqual(self.rnd.model_inputs[-1]["local_candidate_metrics"]["rmse"], 90.0)
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 1)
        self.assertNotIn("local_diagnostics", self.rnd.model_inputs[-1])
        self.assertNotIn("history", self.rnd.model_inputs[-1])
        self.assertEqual(self.rnd.model_inputs[-1]["condition_risk_gate"], self.rnd.decision["condition_risk_gate"])

    def test_both_model_calls_explain_scope_direction_and_support_of_regression_evidence(self):
        self.configure_b(action="keep")
        self.config["gates"]["min_group_support"] = 24
        groups = {"target:high": {"support": 25, "mean_signed_error": 3.0, "overestimate_fraction": 0.7},
                  "target:low": {"support": 10, "rmse": 90.0}}
        self.run_bridge(before_metrics={"rmse": 100.0, "mean_signed_error": -10.0}, before_groups=groups)
        for index, field in enumerate(("local_diagnostics", "local_parent_diagnostics")):
            payload = self.rnd.model_inputs[index]
            self.assertEqual(payload["min_group_support"], 24)
            self.assertEqual(payload[field]["metrics"]["mean_signed_error"], -10.0)
            self.assertEqual(payload[field]["groups"], groups)
            prompt = self.rnd.model_prompts[index]
            self.assertIn("mean_signed_error = 预测 − 真值", prompt)
            self.assertIn("缺少对应字段或低于 min_group_support 时标为证据不足", prompt)
            self.assertIn("整体偏差和其他组的值都不能推出某组的偏差方向", prompt)

    def test_condition_risk_accepts_only_after_all_three_gates_and_passes_batch_size(self):
        self.configure_c()
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 900.0, "max_overestimate": 9.0})
        self.assertEqual(self.rnd.final["selected_artifact_id"], "candidate")
        self.assertTrue(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.training_call["batch_size"], 256)
        self.assertEqual(self.training_call["epochs"], 60)
        self.assertEqual(self.training_call["learning_rate"], 0.001)
        self.assertIn("--condition-cap-quantile", self.training_call["config"]["extra_train_args"])
        self.assertIn("--preprocess-once", self.training_call["config"]["extra_train_args"])
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 1)
        self.assertNotIn("--parent-blend-alpha", self.training_call["config"]["extra_train_args"])

    def test_conditioned_parent_cannot_bypass_risk_with_ordinary_retrain(self):
        self.configure_c(action="retrain")
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 900.0, "max_overestimate": 10.1},
                        parent_meta={"condition_normalization": {"method": "kmeans6"}})
        self.assertTrue(self.rnd.decision["local_safety_gate"]["accepted"])
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(self.training_call["batch_size"], 256)

    def test_blended_parent_cannot_bypass_risk_with_ordinary_retrain(self):
        self.configure_c(action="retrain")
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 1100.0, "max_overestimate": 9.0},
                        parent_meta={"parent_blend": {"alpha": 0.25}})
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_condition_risk_missing_metrics_cannot_promote(self):
        self.configure_c()
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "max_overestimate": 9.0})
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_task_specific_action_outside_current_allowlist_falls_back(self):
        self.rnd.action = "condition_finetune"
        self.run_bridge()
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertFalse(hasattr(self.rnd, "submitted"))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)

    def test_full_round_archive_preserves_previous_records_and_real_evidence(self):
        self.rnd.round_index = 2
        previous = {"round_index": 1, "decision": "keep", "reason": "真实上一轮记录"}
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A", "decisions": [previous]}
        self.run_bridge(saved=saved, archived={"round-01.json": previous})
        self.assertEqual(self.rnd.archived["round-01.json"], previous)
        current = self.rnd.archived["round-02.json"]
        self.assertEqual(current, self.rnd.decision)
        self.assertEqual(current["history_ids"], ["previous-round"])
        self.assertEqual(current["local_candidate_diagnostics"]["metrics"], {"macro_f1": 0.80})
        self.assertEqual(current["parent_checkpoint_sha256"], "sha256:parent")
        self.assertEqual(current["model_calls"][0]["call_id"], "offline-0")
        self.assertEqual(self.rnd.model_inputs[0]["recent_local_decisions"], [previous])
        self.assertEqual(self.rnd.saved["decisions"][-1]["local_safety_gate"], current["local_safety_gate"])
        self.assertEqual(self.rnd.saved["decisions"][-1]["action"], current["action"])

    def test_actual_training_wall_time_enforces_budget_not_reported_inner_time(self):
        self.config["gates"]["max_train_seconds"] = 0.5
        with patch.object(sdk_runner.time, "monotonic", side_effect=iter(range(100))):
            self.run_bridge()
        report = self.rnd.decision["training_report"]
        self.assertEqual(report["training_seconds"], 0.0001)
        self.assertEqual(report["wall_seconds_measured_by_harness"], 1.0)
        self.assertEqual(self.rnd.decision["local_candidate_diagnostics"]["training_seconds"], 1.0)
        self.assertFalse(self.rnd.decision["local_safety_gate"]["resource_ok"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_legacy_nested_parent_metrics_are_still_supported(self):
        self.rnd.frame = {"current_validation": {"metrics": {"macro_f1": 0.70}}}
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "candidate")
        contract = self.rnd.final["configuration"]["host_metric_contract"]
        self.assertEqual(contract["parent_metric_path"], "current_validation.metrics.macro_f1")

    def test_live_flat_parent_metrics_use_host_values_not_local_scores(self):
        self.rnd.frame = {"current_validation": {"macro_f1": 0.90}}
        self.run_bridge()
        self.assertTrue(self.rnd.decision["local_safety_gate"]["accepted"])
        self.assertFalse(self.rnd.decision["platform_gate"]["accepted"])
        self.assertEqual(self.rnd.decision["platform_gate"]["before"], 0.90)
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_accept_requires_local_and_host_gates_and_real_receipts(self):
        self.run_bridge()
        contract = self.rnd.final["configuration"]["host_metric_contract"]
        self.assertEqual(contract["parent_metric_path"], "current_validation.macro_f1")
        self.assertEqual(contract["candidate_metric_path"], "summary.metrics.macro_f1")
        self.assertEqual(self.rnd.final["selected_artifact_id"], "candidate")
        self.assertEqual(self.rnd.final["model_call_ids"], ["offline-0", "offline-1"])
        self.assertEqual(self.rnd.final["history_ids"], ["previous-round"])
        self.assertEqual(self.rnd.saved["previous_artifact_id"], "parent")
        self.assertEqual(self.rnd.decision["decision"], "accept")

    def test_host_degradation_cannot_be_overridden_by_model(self):
        self.rnd.host_score = 0.60
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertFalse(self.rnd.decision["platform_gate"]["accepted"])

    def test_local_group_or_primary_gate_cannot_be_overridden(self):
        self.run_bridge(after=0.69)
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_unknown_host_summary_keeps_parent(self):
        self.rnd.frame["current_validation"] = {"unexpected": 0.70}
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertIn("宿主", self.rnd.decision["platform_gate"]["reasons"][0])

    def test_missing_host_metrics_diagnostics_only_expose_shape(self):
        self.rnd.frame["current_validation"] = {"unknown_metrics": {"score": 0.70}, "token": "test-secret"}
        self.run_bridge()
        contract = self.rnd.final["configuration"]["host_metric_contract"]
        self.assertFalse(contract["parent_metric_readable"])
        self.assertTrue(contract["candidate_metric_readable"])
        self.assertEqual(contract["frame_shape"]["current_validation"]["token"], "str")
        self.assertNotIn("test-secret", json.dumps(contract))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_no_drift_does_not_override_real_training_choice(self):
        self.run_bridge()
        self.assertFalse(self.rnd.decision["diagnosis"]["drift_detected"])
        self.assertTrue(hasattr(self.rnd, "submitted"))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "candidate")

    def test_invalid_model_text_may_fallback_but_not_invent_receipts(self):
        self.rnd.malformed = True
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)

    def test_model_rpc_failure_does_not_finish(self):
        self.rnd.model_failure = True
        with self.assertRaises(HarnessError):
            self.run_bridge()
        self.assertIsNone(self.rnd.final)
        self.assertIsNone(self.rnd.saved)

    def test_unknown_selection_keeps_parent(self):
        self.rnd.selection = "not-authorized"
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_failed_training_keeps_parent_with_real_model_calls(self):
        def fail(*args):
            raise baseline.BaselineError("测试超时")
        self.training = fail
        self.run_bridge()
        self.assertEqual(self.rnd.decision["decision"], "error_keep")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)

    def test_candidate_budget_exhausted_keeps_parent_without_submission(self):
        self.rnd.limits = {"candidate_upload_bytes_per_round": 1}
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertFalse(hasattr(self.rnd, "submitted"))
        self.assertEqual(self.rnd.decision["decision"], "error_keep")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)
        self.assertEqual(self.rnd.final["configuration"]["local_fallbacks"][0]["step"], "candidate_upload")

    def test_state_budget_exhausted_still_finishes_with_valid_receipts(self):
        self.rnd.limits = {"state_upload_bytes_per_round": 0}
        self.run_bridge()
        self.assertIsNone(self.rnd.saved)
        self.assertEqual(self.rnd.final["selected_artifact_id"], "candidate")
        self.assertFalse(self.rnd.final["configuration"]["state_saved"])
        self.assertEqual(self.rnd.final["configuration"]["local_fallbacks"][-1]["step"], "state_upload")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)

    def test_invalid_budget_contract_is_not_silently_swallowed(self):
        self.rnd.limits = {"candidate_upload_bytes_per_round": True}
        with self.assertRaisesRegex(ValueError, "无效的宿主上传预算"):
            self.run_bridge()
        self.assertIsNone(self.rnd.final)

    def test_parent_evaluation_failure_keeps_parent_without_training(self):
        self.run_bridge(evaluation_error=baseline.BaselineError("本地评估截止"))
        self.assertFalse(hasattr(self.rnd, "submitted"))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(self.rnd.decision["local_parent_diagnostics"]["metrics"], {})
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 2)

    def test_deadline_skips_optional_steps_but_keeps_real_diagnostic_receipt(self):
        self.rnd.wall_seconds = None
        self.config["_deadline_monotonic"] = time.monotonic() - 1
        self.run_bridge()
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertFalse(hasattr(self.rnd, "submitted"))
        self.assertIsNone(self.rnd.saved)
        self.assertEqual(self.rnd.final["model_call_ids"], ["offline-0"])
        self.assertFalse(self.rnd.final["configuration"]["state_saved"])

    def test_budget_used_after_candidate_cannot_auto_promote_without_selection(self):
        with patch.object(sdk_runner, "_optional_time_available", side_effect=[True, True, False, False]):
            self.run_bridge()
        self.assertTrue(hasattr(self.rnd, "submitted"))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(self.rnd.final["model_call_ids"], ["offline-0"])
        self.assertFalse(self.rnd.final["configuration"]["state_saved"])

    def test_candidate_rpc_failure_still_propagates(self):
        with patch.object(self.rnd, "submit_candidate", side_effect=HarnessError("RPC_MISMATCH")):
            with self.assertRaises(HarnessError):
                self.run_bridge()
        self.assertIsNone(self.rnd.final)

    def test_state_rpc_failure_still_propagates(self):
        with patch.object(self.rnd, "save_state", side_effect=HarnessError("RPC_MISMATCH")):
            with self.assertRaises(HarnessError):
                self.run_bridge()
        self.assertIsNone(self.rnd.final)

    def test_cross_dataset_native_state_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "状态"):
            self.run_bridge(saved={"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "B"})
        self.assertIsNone(self.rnd.final)

    def test_rollback_restores_only_allowed_artifact_and_uses_current_validation(self):
        self.rnd.action = "rollback"
        self.rnd.selection = "previous"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        self.run_bridge(saved={"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A", "previous_artifact_id": "previous"})
        self.assertEqual(self.rnd.restored, ["previous"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertEqual(self.rnd.decision["decision"], "rollback")

    def test_stale_absolute_paths_cannot_override_current_parent(self):
        self.run_bridge(saved={"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A",
                               "active": {"checkpoint": "/obsolete/model.npz"},
                               "previous_artifact_id": "unknown-artifact"})
        self.assertEqual(self.rnd.final["configuration"]["parent_checkpoint_sha256"], "sha256:parent")
        self.assertEqual(self.rnd.restored, [])

    def _signature(self, **action):
        base = {"name": "retrain", "epochs": 3, "learning_rate": 0.003, "extra_train_args": []}
        base.update(action)
        return {"parent_checkpoint_sha256": "sha256:parent",
                "train_sha256": state.checkpoint_sha256(self.rnd.data.train_path),
                "validation_sha256": state.checkpoint_sha256(self.rnd.data.validation_path),
                "action": base}

    def test_identical_failed_experiment_is_not_retrained(self):
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A",
                 "decisions": [{"round_index": 1, "decision": "reject", "error": None,
                                "experiment_signature": self._signature()}]}
        self.run_bridge(saved=saved)
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.rnd.model_inputs[0]["rejected_training_actions"], {"retrain": 1})
        self.assertEqual(self.rnd.decision["repeat_of_round"], 1)
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(self.rnd.final["configuration"]["repeat_of_round"], 1)
        self.assertTrue(any(item["step"] == "repeat_experiment"
                            for item in self.rnd.final["configuration"]["local_fallbacks"]))

    def test_changed_training_data_allows_the_same_experiment(self):
        signature = self._signature()
        signature["train_sha256"] = "sha256:previous-batch"
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A",
                 "decisions": [{"round_index": 1, "decision": "reject", "error": None,
                                "experiment_signature": signature}]}
        self.run_bridge(saved=saved)
        self.assertTrue(hasattr(self, "training_call"))
        self.assertEqual(self.rnd.model_inputs[0]["rejected_training_actions"], {})
        self.assertIsNone(self.rnd.decision["repeat_of_round"])

    def test_filtered_pair_head_does_not_change_executed_experiment_identity(self):
        self.config["extra_train_args"] = ["--pair-head"]
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A",
                 "decisions": [{"round_index": 1, "decision": "reject",
                                "experiment_signature": self._signature()}]}
        self.run_bridge(saved=saved)
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.rnd.decision["repeat_of_round"], 1)

    def test_changed_batch_size_allows_training_and_exact_batch_size_blocks_repeats(self):
        self.configure_c()
        signature = self._signature(name="condition_finetune", epochs=150, learning_rate=0.001, batch_size=128)
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "C",
                 "decisions": [{"round_index": 1, "decision": "reject", "experiment_signature": signature}]}
        before = {"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0}
        after = {"rmse": 101.0, "nasa_score": 1000.0, "max_overestimate": 10.0}
        parent_meta = {"condition_normalization": {"method": "kmeans6"}}
        self.rnd.round_index = 2
        self.run_bridge(saved=saved, before_metrics=before, after_metrics=after, parent_meta=parent_meta)
        self.assertEqual(self.training_call["batch_size"], 256)
        self.assertEqual(self.rnd.decision["experiment_signature"]["action"]["batch_size"], 256)
        self.assertEqual(self.rnd.decision["decision"], "reject")
        self.assertEqual(self.rnd.decision["diagnosis"]["controller"], "c_stage_once_v1")
        saved = self.rnd.saved

        del self.training_call
        self.rnd.round_index = 3
        self.run_bridge(saved=saved, before_metrics=before, parent_meta=parent_meta)
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertEqual(len(self.rnd.saved["c_stage_attempts"]), 1)

    def test_errored_experiment_may_be_retried(self):
        saved = {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "A",
                 "decisions": [{"round_index": 1, "decision": "error_keep", "error": "测试超时",
                                "experiment_signature": self._signature()}]}
        self.run_bridge(saved=saved)
        self.assertTrue(hasattr(self, "training_call"))

    def test_c_ordinary_retrain_with_condition_args_cannot_bypass_risk(self):
        self.configure_c(action="retrain")
        self.config["extra_train_args"] = ["--condition-normalize", "kmeans6"]
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 2000.0, "max_overestimate": 9.0})
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_c_plain_parent_switches_retrain_to_condition_finetune(self):
        self.configure_c(action="retrain")
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 900.0, "max_overestimate": 9.0})
        self.assertEqual(self.rnd.decision["action"]["name"], "condition_finetune")
        self.assertEqual(self.rnd.decision["diagnosis"]["controller"], "c_stage_once_v1")
        self.assertFalse(any(item["step"] == "action_substitution"
                             for item in self.rnd.decision["local_fallbacks"]))

    def test_b_plain_retrain_uses_supported_substitution(self):
        self.configure_b(action="retrain")
        self.run_bridge(before_metrics={"rmse": 700.0}, after_metrics={"rmse": 650.0})
        self.assertEqual(self.rnd.decision["action"]["name"], "spectral_finetune")
        self.assertIn("--log1p", self.rnd.decision["action"]["extra_train_args"])
        self.assertIn("--spectral-residual", self.rnd.decision["action"]["extra_train_args"])
        self.assertTrue(any(item["step"] == "action_substitution"
                            for item in self.rnd.decision["local_fallbacks"]))

    def test_a_strong_parent_switches_retrain_to_ethylene_head(self):
        self.configure_a_head(0.92)
        self.run_bridge(before_metrics={"macro_f1": 0.92}, after_metrics={"macro_f1": 0.925})
        self.assertEqual(self.rnd.decision["action"]["name"], "fit_ethylene_head")
        self.assertTrue(any(item["step"] == "action_substitution"
                            for item in self.rnd.decision["local_fallbacks"]))

    def test_round_records_data_schedule_summary(self):
        self.configure_a_head(0.92)
        self.run_bridge(before_metrics={"macro_f1": 0.92}, after_metrics={"macro_f1": 0.925})
        summary = self.rnd.decision["data_summary"]
        self.assertEqual(summary["train_rows"], 120)
        self.assertEqual(summary["validation_rows"], 120)
        self.assertEqual(summary["feature_count"], 1)
        self.assertEqual(summary["train_class_counts"], [20] * 6)
        self.assertEqual(summary["validation_class_counts"], [20] * 6)
        self.assertEqual(len(summary["train_sha256"]), len("sha256:") + 64)
        self.assertIn("data=", self.rnd.submitted["change_summary"])

    def test_a_weak_parent_keeps_full_retrain(self):
        self.configure_a_head(0.72)
        self.run_bridge(before_metrics={"macro_f1": 0.72}, after_metrics={"macro_f1": 0.90})
        self.assertEqual(self.rnd.decision["action"]["name"], "retrain")
        self.assertFalse(any(item["step"] == "action_substitution"
                             for item in self.rnd.decision["local_fallbacks"]))

    def matched_c_state(self, previous_rmse=90.0):
        train_sha = state.checkpoint_sha256(self.rnd.data.train_path)
        validation_sha = state.checkpoint_sha256(self.rnd.data.validation_path)
        stage_key = "|".join(("unknown", train_sha, validation_sha))
        return {"schema": sdk_runner.STATE_SCHEMA, "dataset_key": "C",
                "previous_artifact_id": "previous",
                "c_metric_history": [{"artifact_id": "previous", "stage_key": stage_key,
                                      "validation_sha256": validation_sha,
                                      "metrics": {"rmse": previous_rmse}, "groups": {}}]}

    def test_c_rollback_must_pass_condition_risk_gate(self):
        self.configure_c(action="rollback")
        self.rnd.selection = "previous"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        self.run_bridge(saved=self.matched_c_state(),
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 2000.0, "max_overestimate": 20.0})
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.model_inputs[-1]["allowed_artifact_ids"], ["parent"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_c_rollback_passes_when_risk_not_worse(self):
        self.configure_c(action="rollback")
        self.rnd.selection = "previous"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        self.run_bridge(saved=self.matched_c_state(),
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 900.0, "max_overestimate": 9.0})
        self.assertTrue(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertEqual(self.rnd.decision["decision"], "rollback")

    def test_c_sub_one_percent_matched_recovery_is_allowed_but_cross_stage_is_not(self):
        self.configure_c(action="keep")
        self.rnd.selection = "previous"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 99.5, "nasa_score": 900.0, "max_overestimate": 9.0})
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertTrue(self.rnd.decision["local_safety_gate"]["accepted"])

        other = deepcopy(saved)
        other["c_metric_history"][0]["stage_key"] = "another-stage|other|data"
        diagnosis = sdk_runner._c_rule_action(
            {"keep": {}, "rollback": {}, "condition_finetune": {}}, other,
            {"stage_id": "unknown"}, {"train_sha256": "train", "validation_sha256": "validation"},
            {"metrics": {"rmse": 100.0}}, "previous")
        self.assertEqual(diagnosis["recommended_action"], "condition_finetune")
        self.assertIsNone(diagnosis["matched_rollback"])

    def test_c_persistent_baseline_guard_recovers_sub_percent_same_stage_regression(self):
        self.configure_c(action="keep")
        self.rnd.selection = "previous"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        saved["c_baseline_artifact_id"] = "previous"
        # 即使没有 previous 的同阶段历史，也不能丢掉官方根父防护。
        saved["c_metric_history"] = []
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 99.5, "nasa_score": 1100.0, "max_overestimate": 11.0})
        self.assertEqual(self.rnd.decision["action"]["name"], "rollback")
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertTrue(self.rnd.decision["baseline_guard"]["accepted"])
        self.assertFalse(self.rnd.decision["condition_risk_gate"]["accepted"])
        self.assertEqual(self.rnd.decision["baseline_guard"]["stage_key"],
                         self.rnd.decision["data_summary"].get("stage_id", "unknown") + "|" +
                         self.rnd.decision["data_summary"]["train_sha256"] + "|" +
                         self.rnd.decision["data_summary"]["validation_sha256"])
        self.assertEqual(self.rnd.saved["c_baseline_artifact_id"], "previous")
        self.assertEqual(len(self.rnd.saved["c_baseline_guards"]), 1)

    def test_c_parent_advantage_controller_skips_marginal_training(self):
        options = {"keep": {}, "rollback": {}, "condition_finetune": {}}
        common = ({"stage_id": "s"}, {"train_sha256": "t", "validation_sha256": "v"})
        diagnosis = sdk_runner._c_rule_action(
            options, {}, *common, {"metrics": {"rmse": 46.0104098854}}, None,
            baseline_guard={"accepted": False, "metrics": {"rmse": 51.0736408672}})
        self.assertEqual(diagnosis["recommended_action"], "keep")
        self.assertGreater(diagnosis["parent_advantage"], 0.09)
        self.assertIsNone(diagnosis["matched_rollback"])

        diagnosis = sdk_runner._c_rule_action(
            options, {}, *common, {"metrics": {"rmse": 49.0}}, None,
            baseline_guard={"accepted": False, "metrics": {"rmse": 51.0736408672}})
        self.assertEqual(diagnosis["recommended_action"], "condition_finetune")

    def test_c_parent_advantage_keeps_stable_parent_without_training(self):
        self.configure_c(action="keep")
        self.rnd.selection = "parent"
        self.rnd.artifacts = [{"artifact_id": "previous",
                               "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        saved["c_baseline_artifact_id"] = "previous"
        saved["c_metric_history"] = []
        self.run_bridge(
            saved=saved,
            before_metrics={"rmse": 46.0104098854, "nasa_score": 1000.0, "max_overestimate": 10.0},
            after_metrics={"rmse": 51.0736408672, "nasa_score": 1200.0, "max_overestimate": 12.0})
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertEqual(self.rnd.decision["diagnosis"]["parent_advantage"],
                         round((51.0736408672 - 46.0104098854) / 51.0736408672, 6))
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")

    def test_root_recovery_requires_strict_rmse_improvement(self):
        self.assertFalse(sdk_runner._strict_rmse_recovery(
            {"metrics": {"rmse": 100.0}}, {"metrics": {"rmse": 100.0}}))
        self.assertTrue(sdk_runner._strict_rmse_recovery(
            {"metrics": {"rmse": 100.0}}, {"metrics": {"rmse": 99.999}}))
        self.assertFalse(sdk_runner._strict_rmse_recovery(
            {"metrics": {}}, {"metrics": {"rmse": 99.0}}))

    def test_root_recovery_cannot_be_vetoed_by_model_selection(self):
        self.configure_c(action="keep")
        self.rnd.selection = "parent"
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        saved["c_baseline_artifact_id"] = "previous"
        saved["c_metric_history"] = []
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 99.5, "nasa_score": 1100.0, "max_overestimate": 11.0})
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertTrue(self.rnd.decision["root_recovery_forced"])
        self.assertEqual(self.rnd.decision["decision"], "rollback")
        self.assertEqual(len(self.rnd.final["model_call_ids"]), 1)
        self.assertTrue(any(item["step"] == "root_recovery_selection"
                            for item in self.rnd.decision["local_fallbacks"]))

    def test_matched_recovery_cannot_be_vetoed_by_model_selection(self):
        self.configure_c(action="keep")
        self.rnd.selection = "parent"
        self.rnd.artifacts = [{"artifact_id": "previous",
                               "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0,
                                        "max_overestimate": 10.0},
                        after_metrics={"rmse": 99.5, "nasa_score": 900.0,
                                       "max_overestimate": 9.0})
        self.assertEqual(self.rnd.final["selected_artifact_id"], "previous")
        self.assertEqual(self.rnd.decision["decision"], "rollback")
        self.assertTrue(self.rnd.decision["matched_recovery_forced"])
        self.assertTrue(any(item["step"] == "matched_recovery_selection"
                            for item in self.rnd.decision["local_fallbacks"]))

    def test_failed_root_guard_is_cached_and_not_reevaluated(self):
        self.configure_c(action="keep")
        self.rnd.artifacts = [{"artifact_id": "previous", "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        saved = self.matched_c_state(previous_rmse=99.5)
        saved["c_baseline_artifact_id"] = "previous"
        saved["c_metric_history"] = []
        self.run_bridge(saved=saved, root_evaluation_error=baseline.BaselineError("root evaluation failed"),
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 99.5, "nasa_score": 1100.0, "max_overestimate": 11.0})
        self.assertFalse(self.rnd.saved["c_baseline_guards"][0]["accepted"])
        self.assertEqual(self.rnd.saved["c_baseline_guards"][0]["policy"],
                         sdk_runner.ROOT_GUARD_POLICY)
        self.assertEqual(len(self.rnd.saved["c_stage_attempts"]), 1)

        saved = self.rnd.saved
        self.rnd.round_index = 2
        self.rnd.selection = "parent"
        self.rnd.restored.clear()
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0})
        self.assertEqual(self.evaluate_mock.call_count, 0)
        self.assertEqual(self.rnd.restored, [])
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")

    def test_failed_c_training_is_recorded_and_not_retried(self):
        self.configure_c()
        self.run_bridge(training_error=baseline.BaselineError("deterministic config failure"),
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0})
        self.assertEqual(self.rnd.final["selected_artifact_id"], "parent")
        self.assertEqual(len(self.rnd.saved["c_stage_attempts"]), 1)
        self.assertEqual(self.rnd.saved["c_stage_attempts"][0]["error"],
                         "deterministic config failure")
        self.assertIsNone(self.rnd.decision["training_report"])

        saved = self.rnd.saved
        self.rnd.round_index = 2
        self.rnd.selection = "parent"
        self.evaluate_mock.reset_mock()
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0})
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.evaluate_mock.call_count, 0)
        self.assertEqual(len(self.rnd.saved["c_stage_attempts"]), 1)

    def test_c_one_call_compact_prompt_and_parent_cache(self):
        self.configure_c()
        self.run_bridge(before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0},
                        after_metrics={"rmse": 90.0, "nasa_score": 900.0, "max_overestimate": 9.0})
        self.assertEqual(len(self.rnd.decision["model_calls"]), 1)
        self.assertLess(self.rnd.decision["model_prompt_chars"], 5000)
        self.assertEqual(len(self.rnd.saved["parent_evaluations"]), 1)
        self.assertEqual(len(self.rnd.saved["c_stage_attempts"]), 1)
        saved = self.rnd.saved
        self.evaluate_mock.reset_mock()
        del self.training_call
        self.rnd.round_index = 2
        self.rnd.selection = "parent"
        self.run_bridge(saved=saved,
                        before_metrics={"rmse": 100.0, "nasa_score": 1000.0, "max_overestimate": 10.0})
        self.assertFalse(hasattr(self, "training_call"))
        self.assertEqual(self.evaluate_mock.call_count, 0)
        self.assertTrue(self.rnd.decision["parent_evaluation_cached"])
        self.assertEqual(self.rnd.decision["action"]["name"], "keep")
        self.assertEqual(len(self.rnd.decision["model_calls"]), 1)


class ContractTests(unittest.TestCase):
    def test_b_classification_contract_is_not_silently_converted(self):
        rnd = SimpleNamespace(dataset_key="B", task={"task": "classification", "metric": "macro_f1", "metric_direction": "higher"})
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "冻结任务合同"):
            sdk_runner._setup(rnd, Path(tmp))

    def test_regression_target_units_must_match(self):
        rnd = SimpleNamespace(dataset_key="B", task={"task": "regression", "metric": "rmse", "metric_direction": "lower", "target_unit": "cycles"})
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "目标单位"):
            sdk_runner._setup(rnd, Path(tmp))

    def test_c_cycles_unit_is_accepted_even_without_unit_in_legacy_profile(self):
        rnd = SimpleNamespace(dataset_key="C", task={"task": "regression", "metric": "rmse", "metric_direction": "lower", "target_unit": "cycles"},
                              parent=SimpleNamespace(descriptor={"checkpoint_paths": []}))
        # 正确单位通过合同校验，随后因测试替身没有 NPZ 而拒绝父模型。
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "NPZ"):
            sdk_runner._setup(rnd, Path(tmp))

    def test_metric_direction_cannot_be_guessed(self):
        rnd = SimpleNamespace(dataset_key="C", task={"task": "regression", "metric": "rmse", "metric_direction": "higher"})
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "冻结任务合同"):
            sdk_runner._setup(rnd, Path(tmp))


class HostMetricContractTests(unittest.TestCase):
    """使用 v5 证实的父平铺/候选嵌套结构，不访问网络。"""

    def test_flat_metrics_are_only_enabled_for_parent(self):
        for metric in ("macro_f1", "rmse"):
            with self.subTest(metric=metric):
                value = {metric: 0.7}
                self.assertIsNone(sdk_runner.public_metrics(value, metric))
                self.assertEqual(sdk_runner.public_metrics(value, metric, allow_flat=True), value)

    def test_invalid_flat_primary_is_rejected_without_local_or_nested_fallback(self):
        for value in (True, False, None, "0.7", float("nan"), float("inf"), float("-inf"), {}):
            with self.subTest(value=value):
                self.assertIsNone(sdk_runner.public_metrics({"macro_f1": value}, "macro_f1", allow_flat=True))
                self.assertIsNone(sdk_runner.public_metrics(
                    {"macro_f1": value, "metrics": {"macro_f1": 0.7}}, "macro_f1", allow_flat=True))

    def test_conflicting_metric_locations_are_rejected(self):
        for value in (0.8, True, None, "0.7", float("nan")):
            with self.subTest(value=value):
                self.assertIsNone(sdk_runner.public_metrics(
                    {"macro_f1": 0.7, "metrics": {"macro_f1": value}}, "macro_f1", allow_flat=True))
        self.assertEqual(sdk_runner.public_metrics(
            {"macro_f1": 0.7, "metrics": {"macro_f1": 0.7}}, "macro_f1", allow_flat=True)["macro_f1"], 0.7)

    def test_unknown_paths_aliases_and_text_are_not_searched(self):
        for value in (None, [], {"validation_metrics": {"macro_f1": 0.7}},
                      {"f1_macro": 0.7}, {"primary_value": 0.7},
                      {"reason": "macro_f1=0.7"}, {"summary": {"metrics": {"macro_f1": 0.7}}}):
            with self.subTest(value=value):
                self.assertIsNone(sdk_runner.public_metrics(value, "macro_f1", allow_flat=True))

    def test_v5_reported_first_round_host_comparisons(self):
        cases = (
            ("A", "macro_f1", "higher", 0.005, 0.7140297220788708, 0.9188396190477225),
            ("B", "rmse", "lower", 0.01, 681.1598326043112, 640.2308895233326),
            ("C", "rmse", "lower", 0.01, 52.86857256611151, 50.13728841731379),
        )
        for task, metric, direction, min_delta, parent, candidate in cases:
            with self.subTest(task=task):
                rnd = SimpleNamespace(frame={"current_validation": {metric: parent}})
                result = sdk_runner._host_gate(rnd, {"metrics": {metric: candidate}},
                                              {"gates": {"metric": metric, "direction": direction,
                                                         "min_delta": min_delta}})
                self.assertTrue(result["accepted"])
                self.assertEqual(result["before"], parent)
                self.assertEqual(result["candidate"], candidate)
                self.assertTrue(result["diagnostics"]["parent_metric_readable"])

    def test_flat_parent_does_not_make_flat_candidate_eligible(self):
        rnd = SimpleNamespace(frame={"current_validation": {"macro_f1": 0.70}})
        result = sdk_runner._host_gate(rnd, {"macro_f1": 0.9},
                                      {"gates": {"metric": "macro_f1", "direction": "higher", "min_delta": 0.005}})
        self.assertFalse(result["accepted"])
        self.assertTrue(result["diagnostics"]["parent_metric_readable"])
        self.assertFalse(result["diagnostics"]["candidate_metric_readable"])


class LimitsTests(unittest.TestCase):
    def test_upload_bytes_and_file_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "file").write_bytes(b"1234")
            rnd = SimpleNamespace(limits={"candidate_upload_bytes_per_round": 3})
            with self.assertRaises(ValueError):
                sdk_runner._check_upload(root, rnd, "candidate")
            rnd.limits = {}
            for i in range(64):
                (root / str(i)).write_bytes(b"")
            with self.assertRaises(ValueError):
                sdk_runner._check_upload(root, rnd, "candidate")

    def test_shared_deadline(self):
        config = {"_deadline_monotonic": time.monotonic() - 1}
        with self.assertRaises(baseline.BaselineError):
            baseline._timeout(config, 900)

    def test_nonfinite_metric_is_rejected(self):
        for value in (float("nan"), float("inf"), True):
            self.assertIsNone(sdk_runner.public_metrics({"metrics": {"rmse": value}}, "rmse"))
            self.assertIsNone(gates._primary({"rmse": value}, "rmse"))

    def test_sdk_refuses_finish_without_model_call(self):
        rnd = object.__new__(Round)
        rnd._finished = False
        rnd.history_ids = []
        rnd.call_ids = []
        with self.assertRaisesRegex(HarnessError, "MODEL_CALL_REQUIRED"):
            rnd.finish(selected_artifact_id="parent", hypothesis="测试", change_summary="测试", reason="测试",
                       configuration={}, seed=42)


class TrainingProgressTests(unittest.TestCase):
    """离线宿主只对已证实的训练侧头拟合接受零 MLP 步数。"""

    def checkpoint(self, root, name, meta, w1):
        path = root / name
        np.savez(path, metadata=np.array(json.dumps(meta, sort_keys=True)),
                 w1=np.asarray(w1, dtype=np.float64))
        return path

    def report(self, parent, candidate, meta, *, head_only=True, requested_epochs=0,
               head_action="fitted_from_current_train", head="ethylene_head"):
        return {
            "parent_checkpoint_sha256": digest(parent.read_bytes()),
            "checkpoint_sha256": digest(candidate.read_bytes()),
            "initial_steps": meta["steps"], "final_steps": meta["steps"],
            "initial_epochs": meta["epochs"], "final_epochs": meta["epochs"],
            "configuration": {"head_only": head_only, "requested_epochs": requested_epochs,
                              head: {"enabled": True, "requested": True, "action": head_action}},
        }

    def test_head_only_with_unchanged_mlp_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"steps": 80, "epochs": 20, "learning_rate": 0.001, "hidden": 32}
            parent = self.checkpoint(root, "parent.npz", meta, [1.0, 2.0])
            child_meta = {**meta, "ethylene_head": {"format": "logistic"}}
            candidate = self.checkpoint(root, "candidate.npz", child_meta, [1.0, 2.0])
            validate_training_progress("A", self.report(parent, candidate, meta), parent, candidate)
            second_meta = {**child_meta, "within_sensor_head": {"format": "logistic"}}
            second = self.checkpoint(root, "second.npz", second_meta, [1.0, 2.0])
            validate_training_progress(
                "A", self.report(candidate, second, meta, head="within_sensor_head"), candidate, second)
            orphan = self.checkpoint(root, "orphan.npz",
                                     {**meta, "within_sensor_head": {"format": "logistic"}}, [1.0, 2.0])
            with self.assertRaisesRegex(RuntimeError, "原乙烯头"):
                validate_training_progress(
                    "A", self.report(parent, orphan, meta, head="within_sensor_head"), parent, orphan)

    def test_ordinary_zero_step_training_is_still_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"steps": 80, "epochs": 20}
            parent = self.checkpoint(root, "parent.npz", meta, [1.0])
            candidate = self.checkpoint(root, "candidate.npz", meta, [1.0])
            report = self.report(parent, candidate, meta, head_only=False)
            with self.assertRaisesRegex(RuntimeError, "步数没有增加"):
                validate_training_progress("A", report, parent, candidate)

    def test_fake_head_or_untrained_head_cannot_claim_zero_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"steps": 80, "epochs": 20}
            parent = self.checkpoint(root, "parent.npz", meta, [1.0])
            child = self.checkpoint(root, "candidate.npz", {**meta, "ethylene_head": {}}, [1.0])
            for kwargs in ({"head_action": "retained_without_refit"}, {"requested_epochs": 1}):
                with self.subTest(**kwargs), self.assertRaises(RuntimeError):
                    validate_training_progress("A", self.report(parent, child, meta, **kwargs), parent, child)
            with self.assertRaises(RuntimeError):
                validate_training_progress("B", self.report(parent, child, meta), parent, child)

    def test_changed_mlp_adam_or_step_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"steps": 80, "epochs": 20}
            parent = self.checkpoint(root, "parent.npz", meta, [1.0])
            changed = self.checkpoint(root, "changed.npz", {**meta, "ethylene_head": {}}, [2.0])
            with self.assertRaisesRegex(RuntimeError, "数值数组"):
                validate_training_progress("A", self.report(parent, changed, meta), parent, changed)
            stepped = self.checkpoint(root, "stepped.npz",
                                      {**meta, "steps": 81, "ethylene_head": {"format": "logistic"}}, [1.0])
            with self.assertRaisesRegex(RuntimeError, "训练状态"):
                validate_training_progress("A", self.report(parent, stepped, meta), parent, stepped)
            tampered = self.checkpoint(root, "tampered.npz", {**meta, "ethylene_head": {}}, [1.0])
            report = self.report(parent, tampered, meta)
            report["parent_checkpoint_sha256"] = "sha256:" + "00" * 32
            with self.assertRaisesRegex(RuntimeError, "摘要"):
                validate_training_progress("A", report, parent, tampered)


class WorkerDiagnosticsTests(unittest.TestCase):
    def test_regression_reports_signed_errors_per_group_in_original_units(self):
        targets = [1, 2, 3, 6, 10, 11, 30, 40, 50]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "validation.jsonl"
            rows = [json.dumps({"id": str(i), "inputs": {"x": i}, "answer": target})
                    for i, target in enumerate(targets)]
            path.write_text("\n".join(rows), encoding="utf-8")
            for profile, task, unit in (("B", "b-bearing", "minutes"), ("C", "c-engine", "cycles")):
                with self.subTest(profile=profile):
                    package = REPO_ROOT / "tasks" / task
                    model_module, _ = load_backend(package / "baselines")
                    x = np.arange(len(targets), dtype=float).reshape(-1, 1)
                    model = model_module.Model("regression", ['[["key","x"]]'], [], x, np.full(len(x), 10.0))
                    model.params["w2"].fill(0)
                    checkpoint = root / f"{profile}.npz"
                    model.save(checkpoint)
                    config = {"python": sys.executable, "profile": profile, "package_root": str(package),
                              "gates": {"max_train_seconds": 10}}
                    result = baseline.evaluate(config, str(checkpoint), str(path))
                    metrics, groups = result["metrics"], result["groups"]
                    self.assertEqual(result["target_unit"], unit)
                    self.assertEqual(result["rows"], 9)
                    self.assertEqual(metrics["mean_signed_error"], -7.0)
                    self.assertAlmostEqual(metrics["overestimate_fraction"], 4 / 9)
                    self.assertEqual(metrics["max_overestimate"], 9.0)
                    self.assertEqual([group["support"] for group in groups.values()], [3, 3, 3])
                    self.assertEqual(groups["target:low"]["mean_signed_error"], 8.0)
                    self.assertEqual(groups["target:low"]["overestimate_fraction"], 1.0)
                    self.assertAlmostEqual(groups["target:low"]["rmse"], np.sqrt((81 + 64 + 49) / 3))
                    self.assertAlmostEqual(groups["target:mid"]["overestimate_fraction"], 1 / 3)
                    self.assertEqual(groups["target:high"]["mean_signed_error"], -30.0)
                    self.assertEqual(groups["target:high"]["overestimate_fraction"], 0.0)
                    self.assertEqual("nasa_score" in metrics, profile == "C")


@unittest.skipUnless((REPO_ROOT / "竞赛训练包" / "cpu-a-guide-20261110-v1").is_dir(), "本地公开训练包不存在")
class RealTrainingTests(unittest.TestCase):
    def test_small_upload_budgets_finish_via_real_sdk_transport(self):
        for kind, limit in (("candidate", 1), ("state", 0)):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                host = OfflineHost(Path(tmp), "A", limits={kind + "_upload_bytes_per_round": limit})
                record = host.run_round(1)
                self.assertEqual(len(record["model_call_ids"]), 2)
                self.assertEqual(len(host.records), 1)
                if kind == "candidate":
                    self.assertEqual(host.candidates, [])
                    self.assertEqual(host.selected, "offline-baseline")
                else:
                    self.assertIsNone(host.saved_state)
                    self.assertFalse(record["configuration"]["state_saved"])
                self.assertEqual(len(host.predict_before_eof()), 3)

    def test_two_rounds_and_streaming_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = OfflineHost(Path(tmp), "A")
            host.run_round(1)
            host.run_round(2)
            self.assertEqual(host.records[1]["history_ids"], ["offline-round-1"])
            self.assertEqual(len(host.calls), 4)
            self.assertEqual(len(host.predict_before_eof()), 3)
            self.assertEqual(len(host.predict_before_eof(host.candidates[0]["artifact_id"])), 3)
            saved = json.loads((host.saved_state / "sdk-state.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["decisions"]), 2)

    def test_head_only_action_finishes_with_zero_mlp_steps_on_full_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = OfflineHost(Path(tmp), "A", rows=0, action="fit_ethylene_head")
            record = host.run_round(1)
            self.assertEqual(record["selected_artifact_id"], host.candidates[0]["artifact_id"])
            training = json.loads((Path(tmp) / host.candidates[0]["artifact_id"] / "training.json").read_text(encoding="utf-8"))
            self.assertTrue(training["configuration"]["head_only"])
            self.assertEqual(training["initial_steps"], training["final_steps"])
            self.assertEqual(training["initial_epochs"], training["final_epochs"])
            self.assertEqual(len(host.predict_before_eof(host.candidates[0]["artifact_id"])), 3)


if __name__ == "__main__":
    unittest.main()
