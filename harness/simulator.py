"""Local batch simulator.

Turns one public JSONL file into an ordered series of batch directories, each
containing train.jsonl and validation.jsonl.  Groups (bearings, engines, ...)
are never split across batches, which mirrors the platform's isolation rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

TRAIN_FILE = "train.jsonl"
VALIDATION_FILE = "validation.jsonl"


def _lookup(row: dict[str, Any], dotted: str) -> Any:
    value: Any = row
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _natural(value: Any) -> tuple:
    text = str(value)
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text))


def _group_key(row: dict[str, Any], group_by: str) -> tuple:
    return tuple(_lookup(row, field) for field in group_by.split(","))


def _write_batch(directory: Path, rows: list[dict[str, Any]], train_ratio: float) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    count = len(rows)
    if count < 2:
        raise ValueError(f"batch {directory.name} needs at least two rows")
    split = int(round(count * train_ratio))
    split = max(1, min(count - 1, split))
    train_rows, validation_rows = rows[:split], rows[split:]

    def dump(name: str, items: list[dict[str, Any]]) -> None:
        with (directory / name).open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(item["raw"] + "\n")

    dump(TRAIN_FILE, train_rows)
    dump(VALIDATION_FILE, validation_rows)
    train_ids = {item["id"] for item in train_rows}
    validation_ids = {item["id"] for item in validation_rows}
    if train_ids & validation_ids:
        raise ValueError(f"id overlap inside {directory.name}")
    return {
        "name": directory.name,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
    }


def make_batches(
    source: str | Path,
    out_dir: str | Path,
    batches: int,
    group_by: str | None = None,
    order_by: str | None = None,
    train_ratio: float = 0.8,
    force: bool = False,
) -> dict[str, Any]:
    source = Path(source).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if batches < 1:
        raise ValueError("batches must be >= 1")
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"output directory is not empty: {out} (use --force)")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            identity = row.get("id")
            if not isinstance(identity, str) or identity in seen:
                raise ValueError(f"{source}:{number}: duplicate or invalid id")
            seen.add(identity)
            rows.append({"id": identity, "raw": line, "row": row, "meta": row.get("meta") or {}})

    if not rows:
        raise ValueError(f"empty source: {source}")

    if order_by:
        rows.sort(key=lambda item: _natural(tuple(_lookup(item["row"], field) for field in order_by.split(","))))

    manifest: dict[str, Any] = {
        "source": str(source),
        "rows": len(rows),
        "batches": [],
        "group_by": group_by,
        "order_by": order_by,
    }

    if group_by:
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for item in rows:
            groups.setdefault(_group_key(item["row"], group_by), []).append(item)
        keys = sorted(groups, key=_natural)
        if len(keys) < 2:
            raise ValueError("group_by requires at least two groups for isolation")
        effective = min(batches, max(1, len(keys) // 2))
        if effective < batches:
            manifest["reduced_batches"] = {
                "requested": batches,
                "used": effective,
                "reason": "each batch needs at least two groups for a train/validation split",
            }
        if effective >= 1 and len(keys) >= 2 * effective:
            chunk_size = max(2, len(keys) // effective)
            chunks = [keys[index:index + chunk_size] for index in range(0, len(keys), chunk_size)]
            if len(chunks) > effective:
                chunks = chunks[: effective - 1] + [sum(chunks[effective - 1:], [])]
            for index, chunk in enumerate(chunks, 1):
                chunk_rows: list[dict[str, Any]] = []
                for key in chunk:
                    chunk_rows.extend(groups[key])
                split = max(1, min(len(chunk) - 1, int(round(len(chunk) * train_ratio))))
                train_rows = [item for key in chunk[:split] for item in groups[key]]
                validation_rows = [item for key in chunk[split:] for item in groups[key]]
                directory = out / f"batch_{index:02d}"
                directory.mkdir(parents=True, exist_ok=False)
                with (directory / TRAIN_FILE).open("w", encoding="utf-8") as stream:
                    for item in train_rows:
                        stream.write(item["raw"] + "\n")
                with (directory / VALIDATION_FILE).open("w", encoding="utf-8") as stream:
                    for item in validation_rows:
                        stream.write(item["raw"] + "\n")
                manifest["batches"].append(
                    {
                        "name": directory.name,
                        "groups": [list(key) for key in chunk],
                        "train_rows": len(train_rows),
                        "validation_rows": len(validation_rows),
                    }
                )
            (out / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return manifest

    chunk_size = max(2, len(rows) // batches)
    for index in range(batches):
        start = index * chunk_size
        end = len(rows) if index == batches - 1 else start + chunk_size
        chunk = rows[start:end]
        if len(chunk) < 2:
            continue
        info = _write_batch(out / f"batch_{index + 1:02d}", chunk, train_ratio)
        manifest["batches"].append({"groups": [], **info})

    if not manifest["batches"]:
        raise ValueError("could not create any batch")
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
