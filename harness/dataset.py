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
_FLAT_PATHS = {
    layout: tuple((("key", key), ("index", i)) for key, width in layout for i in range(width))
    for layout in ((("features", 24),), (("features", 128),), (("sensors", 21), ("settings", 3)))
}


def _flatten(inputs: Any) -> tuple[list[tuple], list[float]]:
    if type(inputs) is dict and 1 <= len(inputs) <= 2:
        items = sorted(inputs.items())
        if all(type(vector) is list for _, vector in items):
            layout = tuple((key, len(vector)) for key, vector in items)
            cached = _FLAT_PATHS.get(layout)
            if cached is not None:
                flat = [value for _, vector in items for value in vector]
                if all(type(value) in (int, float) and math.isfinite(value) for value in flat):
                    return list(cached), list(map(float, flat))
    paths: list[tuple] = []
    values: list[float] = []

    def visit(value: Any, path: tuple) -> None:
        if len(path) > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + (("key", key),))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + (("index", index),))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(path)
            values.append(float(value))
        else:
            raise ValueError("inputs must contain finite numeric features only")

    visit(inputs, ())
    if not values:
        raise ValueError("expected at least one numeric feature")
    return paths, values


def _encode_paths(paths: list[tuple]) -> list[str]:
    return [json.dumps(path, ensure_ascii=False, separators=(",", ":")) for path in paths]


def flatten_inputs(inputs: Any) -> tuple[list[str], list[float]]:
    paths, values = _flatten(inputs)
    return _encode_paths(paths), values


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
    paths: list[tuple] | None = None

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
            current_paths, values = _flatten(row["inputs"])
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
        "paths": _encode_paths(paths or []),
        "meta": meta,
        "path": str(path),
    }


def labels_of(dataset: dict[str, Any], classes: list[str]) -> np.ndarray:
    return np.asarray([classes[int(value)] for value in dataset["y"]], dtype=object)
