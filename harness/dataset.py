"""Read public JSONL batches and flatten model inputs.

This mirrors the official loader's feature ordering (sorted dict keys, list
indexes) so that drift statistics are comparable across batches.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

MAX_BYTES = 256 * 1024 * 1024


def flatten_inputs(inputs: Any) -> tuple[list[str], list[float]]:
    paths: list[str] = []
    values: list[float] = []

    def visit(value: Any, path: list[Any], depth: int) -> None:
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("inputs must contain finite numeric features only")

    visit(inputs, [], 0)
    if not values:
        raise ValueError("expected at least one numeric feature")
    return paths, values


def read_jsonl(path: str | Path, task: str, classes: list[str] | None = None) -> dict[str, Any]:
    """Return ids, feature matrix, targets, feature paths and meta rows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"dataset not found: {path}")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"dataset is larger than {MAX_BYTES} bytes: {path}")

    classes = classes or []
    ids: list[str] = []
    rows: list[list[float]] = []
    targets: list[float] = []
    meta: list[dict[str, Any]] = []
    seen: set[str] = set()
    paths: list[str] | None = None

    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
                raise ValueError(f"{path}:{number}: id, inputs and answer are required")
            identity = row["id"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError(f"{path}:{number}: sample ids must be unique nonempty strings")
            current_paths, values = flatten_inputs(row["inputs"])
            if paths is None:
                paths = current_paths
            elif paths != current_paths:
                raise ValueError(f"{path}:{number}: feature schema changed")

            answer = row["answer"]
            if task == "classification":
                if not isinstance(answer, str) or answer not in classes:
                    raise ValueError(f"{path}:{number}: label outside configured classes")
                targets.append(float(classes.index(answer)))
            elif task == "regression":
                if isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer) or answer < 0:
                    raise ValueError(f"{path}:{number}: RUL must be a finite nonnegative number")
                targets.append(float(answer))
            else:
                raise ValueError("unsupported task")

            ids.append(identity)
            seen.add(identity)
            rows.append(values)
            meta.append(row.get("meta") if isinstance(row.get("meta"), dict) else {})

    if not ids:
        raise ValueError(f"empty dataset: {path}")

    return {
        "ids": ids,
        "x": np.asarray(rows, dtype=np.float64),
        "y": np.asarray(targets, dtype=np.float64),
        "paths": paths or [],
        "meta": meta,
        "path": str(path),
    }


def labels_of(dataset: dict[str, Any], classes: list[str]) -> np.ndarray:
    return np.asarray([classes[int(value)] for value in dataset["y"]], dtype=object)
