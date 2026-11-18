"""Configuration loading and path resolution."""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: dict[str, Any] = {
    "task": "A",
    "profile": "A",
    "package_root": "竞赛训练包/cpu-a-guide-20261110-v1",
    "baseline_checkpoint": "checkpoint.npz",
    "workdir": "workdir",
    "python": None,
    "data": {"train": "public/train.jsonl", "validation": "public/validation.jsonl"},
    "extra_train_args": [],
    "label_provenance": None,
    "drift": {
        "psi_threshold": 0.2,
        "ks_threshold": 0.2,
        "label_shift_threshold": 0.1,
        "metric_drop_threshold": 0.1,
        "force_rollback_on_drop": True,
    },
    "gates": {
        "metric": "macro_f1",
        "direction": "higher",
        "min_delta": 0.005,
        "max_group_delta": 0.02,
        "min_group_support": 20,
        "max_train_seconds": 900,
    },
    "actions": {
        "retrain_epochs": 3,
        "more_epochs": 6,
        "lower_lr_factor": 0.5,
        "allow_rollback": True,
        "pair_head_min_train": 20,
        "pair_head_min_support": 20,
        "pair_head_min_confusion": 0.1,
        "head_min_parent_f1": 0.85,
    },
    "llm": {
        "enabled": False,
        "base_url": "https://pytrio.com/api/openai/v1",
        "api_key_env": "PYTRIO_API_KEY",
        "model": "Qwen/Qwen3.8-27B",
        "max_tokens": 512,
        "timeout": 120,
        "retries": 1,
        "enable_thinking": False,
    },
    "swanlab": {"enabled": False, "project": "industrial-self-evolution"},
}


def load_env_file(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE); does not override existing variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve(path_value: str | None, base: Path) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    config = _merge(DEFAULTS, raw)

    load_env_file(REPO_ROOT / ".env")

    config["_config_path"] = str(config_path)
    config["_repo_root"] = str(REPO_ROOT)

    package_root = _resolve(config["package_root"], REPO_ROOT)
    config["package_root"] = package_root
    if not Path(package_root).is_dir():
        raise FileNotFoundError(f"package_root not found: {package_root}")

    config["workdir"] = _resolve(config["workdir"], REPO_ROOT)
    config["python"] = config.get("python") or sys.executable

    checkpoint = Path(config["baseline_checkpoint"]).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = Path(package_root) / checkpoint
    config["baseline_checkpoint"] = str(checkpoint.resolve())

    data = config.get("data") or {}
    resolved_data = {}
    for key, value in data.items():
        resolved_data[key] = _resolve(value, Path(package_root))
    config["data"] = resolved_data

    if config.get("label_provenance"):
        config["label_provenance"] = _resolve(config["label_provenance"], REPO_ROOT)

    return config


def profile_config(config: dict[str, Any]) -> dict[str, Any]:
    """Read the official baseline profile config (baselines/configs/<profile>.json)."""
    package_root = Path(config["package_root"])
    for candidate in (
        package_root / "baselines" / "configs" / f"{config['profile']}.json",
        package_root / "configs" / f"{config['profile']}.json",
    ):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"profile config not found for {config['profile']!r} under {package_root}")
