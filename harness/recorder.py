"""Optional SwanLab logging.

The offline JSONL decision log is always written by state.append_decision().
SwanLab is a best-effort addition: if the package, login or network is missing,
the closed loop must still complete.
"""

from __future__ import annotations

import json
from typing import Any


def log_cycle(config: dict[str, Any], record: dict[str, Any]) -> str | None:
    settings = config.get("swanlab") or {}
    if not settings.get("enabled"):
        return None
    try:
        import swanlab  # type: ignore

        run = swanlab.init(
            project=settings.get("project", "industrial-self-evolution"),
            workspace=settings.get("workspace") or None,
            name=f"cycle{record['cycle']:02d}-{record['decision']}-{record['action']['name']}",
            config={
                "task": record["task"],
                "action": record["action_description"],
                "decision": record["decision"],
                "diagnosis_source": record["diagnosis"].get("source"),
                "safety_override": record.get("safety_override"),
                "batch_train": record["batch"]["train"],
                "batch_validation": record["batch"]["validation"],
            },
            log_dir=str(settings.get("logdir", "swanlog")),
            on_online_error="offline",
        )
        metrics: dict[str, float] = {}
        for key, value in (record.get("before", {}).get("metrics") or {}).items():
            if isinstance(value, (int, float)):
                metrics[f"before/{key}"] = float(value)
        candidate = record.get("candidate") or {}
        for key, value in (candidate.get("metrics") or {}).items():
            if isinstance(value, (int, float)):
                metrics[f"candidate/{key}"] = float(value)
        metrics["drift/max_psi"] = float(record["drift"].get("max_psi") or 0.0)
        metrics["drift/max_ks"] = float(record["drift"].get("max_ks") or 0.0)
        metrics["performance_worsening"] = float(record.get("performance_worsening") or 0.0)
        if candidate.get("training_seconds") is not None:
            metrics["train_seconds"] = float(candidate["training_seconds"])
        swanlab.log(metrics)
        swanlab.finish()
        return getattr(run, "id", None)
    except Exception as exc:  # noqa: BLE001 - logging must never break the loop
        return f"error: {type(exc).__name__}: {exc}"


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)
