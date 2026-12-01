"""Read only explicitly supplied public training/validation data."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
CACHE_VERSION = 1
CACHE_ENV = "CONTEST_DATASET_CACHE"
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject)


_FLAT_PATHS = {
    layout: tuple(json.dumps((("key", key), ("index", i)), ensure_ascii=False, separators=(",", ":"))
                  for key, width in layout for i in range(width))
    for layout in ((("features", 24),), (("sensors", 21), ("settings", 3)))
}


def flatten(inputs):
    if type(inputs) is dict and 1 <= len(inputs) <= 2:
        items = sorted(inputs.items())
        if all(type(vector) is list for _, vector in items):
            layout = tuple((key, len(vector)) for key, vector in items)
            cached = _FLAT_PATHS.get(layout)
            if cached is not None:
                flat = [value for _, vector in items for value in vector]
                if all(type(value) in (int, float) and math.isfinite(value) for value in flat):
                    return list(cached), list(map(float, flat))
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


def _cache_key(raw, task, classes_key):
    prefix = f"{CACHE_VERSION}|{task}|{classes_key}|".encode("utf-8")
    return hashlib.sha256(prefix + raw).hexdigest()


def _cache_dirs(path):
    override = os.environ.get(CACHE_ENV)
    if override:
        return [Path(override)]
    candidates = [Path(tempfile.gettempdir()) / "aiplus-dataset-cache"]
    if os.access(str(path.parent), os.W_OK):
        candidates.append(path.parent / ".cache")
    return candidates


def _load_cache(path, raw, task, classes_key, expected_paths):
    key = _cache_key(raw, task, classes_key)
    for directory in _cache_dirs(path):
        cache = directory / (key + ".npz")
        try:
            if not cache.is_file():
                continue
            with np.load(cache, allow_pickle=False) as data:
                if int(data["version"]) != CACHE_VERSION or str(data["task"]) != task:
                    continue
                if str(data["classes"]) != classes_key:
                    continue
                paths = json.loads(str(data["paths"]))
                if expected_paths is not None and paths != expected_paths:
                    continue
                ids = json.loads(str(data["ids"]))
                x = np.array(data["x"], dtype=np.float64)
                y = np.array(data["y"])
            if not ids or x.shape[0] != len(ids) or y.shape[0] != len(ids):
                continue
            return {"ids": ids, "x": x, "y": y, "paths": paths, "sha256": sha256(raw)}
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return None


def _save_cache(path, raw, task, classes_key, result):
    key = _cache_key(raw, task, classes_key)
    for directory in _cache_dirs(path):
        tmp = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            tmp = directory / (key + ".tmp.npz")
            np.savez_compressed(
                tmp,
                version=np.array(CACHE_VERSION),
                task=np.array(task),
                classes=np.array(classes_key),
                ids=np.array(json.dumps(result["ids"], ensure_ascii=False)),
                paths=np.array(json.dumps(result["paths"], ensure_ascii=False)),
                x=result["x"],
                y=result["y"],
            )
            os.replace(tmp, directory / (key + ".npz"))
            return
        except OSError:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
            continue


def read_dataset(path, task, classes=None, expected_paths=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    raw = path.read_bytes()
    classes_key = "" if not classes else "|".join(classes)
    cached = _load_cache(path, raw, task, classes_key, expected_paths)
    if cached is not None:
        return cached
    ids, features, targets = [], [], []
    seen = set()
    paths = expected_paths
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
            raise ValueError(f"line {number}: id, inputs and answer are required")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
        current_paths, values = flatten(row["inputs"])
        if paths is None:
            paths = current_paths
        if current_paths != paths:
            raise ValueError(f"line {number}: feature schema changed")
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or not classes or answer not in classes:
                raise ValueError(f"line {number}: label is outside the configured class list")
            target = classes.index(answer)
        elif task == "regression":
            if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
            target = float(answer)
        else:
            raise ValueError("unsupported task")
        ids.append(identity); seen.add(identity); features.append(values); targets.append(target)
    if not ids:
        raise ValueError("dataset is empty")
    result = {"ids": ids, "x": np.asarray(features, dtype=np.float64),
              "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
              "paths": paths, "sha256": sha256(raw)}
    _save_cache(path, raw, task, classes_key, result)
    return result
