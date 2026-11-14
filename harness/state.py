"""Persistent harness state and decision log."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

SCHEMA = "aiplus.harness.state.v1"


def workdir(config: dict[str, Any]) -> Path:
    path = Path(config["workdir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def state_path(config: dict[str, Any]) -> Path:
    return workdir(config) / "state.json"


def decisions_path(config: dict[str, Any]) -> Path:
    return workdir(config) / "decisions.jsonl"


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def save(config: dict[str, Any], state: dict[str, Any]) -> None:
    target = state_path(config)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)


def load(config: dict[str, Any]) -> dict[str, Any]:
    path = state_path(config)
    if not path.is_file():
        raise FileNotFoundError(
            f"state not found: {path}. Run: python -m harness.cli init --config <config>"
        )
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != SCHEMA:
        raise ValueError(f"unsupported state schema: {state.get('schema')!r}")
    return state


def append_decision(config: dict[str, Any], record: dict[str, Any]) -> None:
    with decisions_path(config).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
