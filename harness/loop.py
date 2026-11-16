"""The five-step closed loop: detect, diagnose, act, evaluate, gate."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import actions, baseline, drift, gates, llm, recorder, state
from .config import load_config, profile_config
from .dataset import read_jsonl

EPS = 1e-9
DIRECTIONS = {"macro_f1": "higher", "accuracy": "higher", "rmse": "lower", "mae": "lower"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _active_view(active: dict[str, Any]) -> dict[str, Any]:
    return {
        "checkpoint": active.get("checkpoint"),
        "label": active.get("label"),
        "cycle": active.get("cycle"),
        "metrics": active.get("metrics"),
    }


def init(config_path: str | Path, force: bool = False) -> dict[str, Any]:
    config = load_config(config_path)
    profile = profile_config(config)
    task = profile["task"]
    classes = profile.get("classes") or []

    if state.state_path(config).exists() and not force:
        raise FileExistsError(
            f"state already exists: {state.state_path(config)} (use --force to reset)"
        )

    train = read_jsonl(config["data"]["train"], task, classes)
    reference = drift.reference_stats(train, task, classes)
    evaluation = baseline.evaluate(config, config["baseline_checkpoint"], config["data"]["validation"])

    harness_state = {
        "schema": state.SCHEMA,
        "task": task,
        "profile": config["profile"],
        "package_root": config["package_root"],
        "reference": reference,
        "reference_validation": config["data"]["validation"],
        "active": {
            "checkpoint": config["baseline_checkpoint"],
            "checkpoint_sha256": state.checkpoint_sha256(config["baseline_checkpoint"]),
            "label": "baseline",
            "cycle": 0,
            "metrics": evaluation["metrics"],
            "reference_metrics": evaluation["metrics"],
            "groups": evaluation.get("groups", {}),
        },
        "previous": None,
        "cycle": 0,
        "history": [],
        "created_at": _now(),
    }
    state.save(config, harness_state)
    return harness_state


def _batch_files(batch: str | Path) -> tuple[Path, Path]:
    batch_path = Path(batch).expanduser().resolve()
    if batch_path.is_file():
        if batch_path.name != "train.jsonl":
            raise ValueError("a single batch file must be named train.jsonl")
        validation = batch_path.with_name("validation.jsonl")
    else:
        validation = batch_path / "validation.jsonl"
        batch_path = batch_path / "train.jsonl"
    if not batch_path.is_file() or not validation.is_file():
        raise FileNotFoundError(
            f"batch must contain train.jsonl and validation.jsonl: {batch_path.parent}"
        )
    return batch_path, validation


def _worsening(config: dict[str, Any], reference: dict[str, Any], current: dict[str, Any]) -> float:
    metric = config["gates"]["metric"]
    direction = config["gates"].get("direction") or DIRECTIONS.get(metric, "higher")
    ref = reference.get(metric)
    cur = current.get(metric)
    if not isinstance(ref, (int, float)) or not isinstance(cur, (int, float)):
        return 0.0
    denominator = max(abs(float(ref)), EPS)
    if direction == "higher":
        return (float(ref) - float(cur)) / denominator
    return (float(cur) - float(ref)) / denominator


def _summarise_drift(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "drifted": report.get("drifted"),
        "max_psi": report.get("max_psi"),
        "max_ks": report.get("max_ks"),
        "flagged_features": report.get("flagged_features"),
        "schema_changed": report.get("schema_changed"),
        "label_shift": report.get("label_shift"),
        "target_shift": report.get("target_shift"),
        "top_features": [
            {"name": row["name"], "psi": row["psi"], "ks": row["ks"]}
            for row in report.get("top_features", [])[:3]
        ],
    }


def run_cycle(
    config_path: str | Path,
    batch: str | Path,
    force_action: str | None = None,
    llm_override: bool | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    if llm_override is not None:
        config["llm"]["enabled"] = bool(llm_override)

    profile = profile_config(config)
    task = profile["task"]
    classes = profile.get("classes") or []

    harness_state = state.load(config)
    active = harness_state["active"]
    previous = harness_state.get("previous")
    cycle = int(harness_state.get("cycle", 0)) + 1

    train_path, validation_path = _batch_files(batch)
    batch_train = read_jsonl(train_path, task, classes)
    batch_validation = read_jsonl(validation_path, task, classes)

    # Step 1: evaluate the active model and detect drift.
    before = baseline.evaluate(config, active["checkpoint"], str(validation_path))
    drift_report = drift.compare(harness_state["reference"], batch_train, config, classes)

    # Compare against a fixed reference validation set, not the previous batch.
    reference_validation = harness_state.get("reference_validation")
    reference_before = None
    if reference_validation and Path(reference_validation).is_file():
        reference_before = baseline.evaluate(config, active["checkpoint"], reference_validation)
        worsening = _worsening(
            config,
            active.get("reference_metrics") or active.get("metrics", {}),
            reference_before.get("metrics", {}),
        )
    else:
        worsening = 0.0

    # Task A: only enable the pair-head correction when its guard rails hold.
    pair_head = None
    extra_args = list(config.get("extra_train_args") or [])
    if config.get("profile") == "A" and "--pair-head" in extra_args:
        allowed, reason = actions.pair_head_allowed(config, before, batch_train, classes)
        pair_head = {"enabled": allowed, "reason": reason}
        if not allowed:
            config["extra_train_args"] = [item for item in extra_args if item != "--pair-head"]

    # Step 2: diagnose (LLM optional, rules always available).
    evidence = {
        "task": task,
        "primary_metric": config["gates"]["metric"],
        "direction": config["gates"].get("direction", "higher"),
        "reference_metrics": active.get("metrics"),
        "current_metrics": before.get("metrics"),
        "performance_worsening": round(worsening, 6),
        "drift": _summarise_drift(drift_report),
        "has_previous_checkpoint": previous is not None,
    }
    diagnosis, llm_error = llm.call(config, evidence)
    if diagnosis is None:
        diagnosis = llm.rule_diagnosis(config, drift_report, worsening, previous is not None)
        diagnosis["llm_error"] = llm_error

    usage = diagnosis.get("usage") or {}
    usage_details = usage.get("completion_tokens_details") or {}
    llm_usage = {
        "used": diagnosis.get("source") == "llm",
        "calls": 1 if diagnosis.get("source") == "llm" else 0,
        "model": diagnosis.get("model"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": usage_details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "elapsed_seconds": diagnosis.get("elapsed_seconds"),
        "error": diagnosis.get("llm_error") or llm_error,
    }

    # Step 3: whitelist the action; apply the deterministic safety rule.
    safety_override = False
    forced = actions.canonical(force_action) if force_action else None
    if force_action and forced is None:
        raise ValueError(f"--force-action outside whitelist: {force_action!r}")

    if forced is not None:
        diagnosis["recommended_action"] = forced
        diagnosis["source"] = "forced"
    action = actions.build(config, diagnosis["recommended_action"])

    threshold = float(config["drift"].get("metric_drop_threshold", 0.1))
    if (
        config["drift"].get("force_rollback_on_drop", True)
        and worsening > threshold
        and previous is not None
        and action["name"] != "rollback"
    ):
        safety_override = True
        diagnosis["recommended_action"] = "rollback"
        diagnosis["rationale"] = (
            (diagnosis.get("rationale") or "")
            + f" | safety override: worsening {worsening:+.2%} > {threshold:.0%}"
        ).strip(" |")
        action = actions.build(config, "rollback")

    if action["name"] == "rollback" and previous is None:
        action = actions.build(config, "keep")
        diagnosis["rationale"] = (
            (diagnosis.get("rationale") or "") + " | no previous checkpoint, kept current model"
        ).strip(" |")

    # Steps 4-5: act, evaluate the candidate, apply the gate.
    decision = "keep"
    candidate = None
    gate_result = None
    error = None
    report = None
    active_before = _active_view(active)

    if action["name"] == "rollback":
        active_before = _active_view(active)
        active, previous = previous, active
        decision = "rollback"
    elif action["name"] in actions.TRAINING_ACTIONS:
        base_stage = f"cycle{cycle:02d}-{action['name']}"
        output_dir = state.workdir(config) / "runs" / base_stage
        suffix = 2
        while output_dir.exists():
            output_dir = state.workdir(config) / "runs" / f"{base_stage}-{suffix}"
            suffix += 1
        stage_id = output_dir.name
        try:
            report = baseline.train(
                config=config,
                train_path=str(train_path),
                validation_path=str(validation_path),
                from_checkpoint=active["checkpoint"],
                output_dir=str(output_dir),
                epochs=int(action["epochs"]),
                learning_rate=action.get("learning_rate"),
                stage_id=stage_id,
            )
            evaluated = baseline.evaluate(config, report["checkpoint"], str(validation_path))
            reference_metrics = evaluated["metrics"]
            if reference_validation and Path(reference_validation).is_file():
                reference_metrics = baseline.evaluate(
                    config, report["checkpoint"], reference_validation
                )["metrics"]
            candidate = {
                "checkpoint": report["checkpoint"],
                "checkpoint_sha256": state.checkpoint_sha256(report["checkpoint"]),
                "label": stage_id,
                "metrics": evaluated["metrics"],
                "reference_metrics": reference_metrics,
                "groups": evaluated.get("groups", {}),
                "training_seconds": report.get("training_seconds"),
                "validation_before": report.get("validation_before"),
                "validation_after": report.get("validation_after"),
            }
            gate_result = gates.compare(config, before, candidate)
            if gate_result["accepted"]:
                previous = active
                active = {
                    "checkpoint": candidate["checkpoint"],
                    "checkpoint_sha256": candidate["checkpoint_sha256"],
                    "label": candidate["label"],
                    "cycle": cycle,
                    "metrics": candidate["metrics"],
                    "reference_metrics": reference_metrics,
                    "groups": candidate["groups"],
                }
                decision = "accept"
            else:
                decision = "reject"
        except Exception as exc:  # noqa: BLE001 - record and keep the loop alive
            error = f"{type(exc).__name__}: {exc}"
            decision = "error"

    record = {
        "schema": "aiplus.harness.decision.v1",
        "cycle": cycle,
        "timestamp": _now(),
        "task": task,
        "batch": {
            "train": str(train_path),
            "validation": str(validation_path),
            "train_rows": int(batch_train["x"].shape[0]),
            "validation_rows": int(batch_validation["x"].shape[0]),
        },
        "before": before,
        "reference_before": reference_before,
        "reference_metrics": active_before["metrics"],
        "performance_worsening": worsening,
        "drift": drift_report,
        "diagnosis": diagnosis,
        "llm_usage": llm_usage,
        "pair_head": pair_head,
        "safety_override": safety_override,
        "action": action,
        "action_description": actions.describe(action),
        "hypothesis": (
            f"{action['name']} should improve {config['gates']['metric']} because "
            f"{diagnosis.get('cause') or diagnosis.get('rationale') or 'scheduled action'}"
        ),
        "candidate": candidate,
        "gate": gate_result,
        "decision": decision,
        "error": error,
        "active_before": active_before,
        "active_after": _active_view(active),
        "training_report": {
            key: report.get(key)
            for key in (
                "stage_id",
                "training_seconds",
                "validation_before",
                "validation_after",
                "checkpoint_sha256",
                "parent_checkpoint_sha256",
            )
        }
        if report
        else None,
    }

    record["swanlab"] = recorder.log_cycle(config, record)

    harness_state["active"] = active
    harness_state["previous"] = previous
    harness_state["cycle"] = cycle
    harness_state["history"].append(
        {
            "cycle": cycle,
            "timestamp": record["timestamp"],
            "decision": decision,
            "action": action["name"],
            "drift_detected": drift_report.get("drifted"),
            "worsening": worsening,
            "active_checkpoint": active.get("checkpoint"),
        }
    )
    state.save(config, harness_state)
    state.append_decision(config, record)
    return record


def status(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    harness_state = state.load(config)
    return {
        "task": harness_state.get("task"),
        "profile": harness_state.get("profile"),
        "cycle": harness_state.get("cycle"),
        "active": _active_view(harness_state["active"]),
        "previous": _active_view(harness_state["previous"]) if harness_state.get("previous") else None,
        "last_decisions": harness_state.get("history", [])[-5:],
        "state_path": str(state.state_path(config)),
        "decisions_path": str(state.decisions_path(config)),
    }


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
