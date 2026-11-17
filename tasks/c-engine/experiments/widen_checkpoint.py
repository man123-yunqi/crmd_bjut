"""Widen a contest CPU-MLP checkpoint without changing its feature contract.

Converts a 32-wide hidden layer to a wider one by zero-padding ``w1``/``w2``
and ``b1`` (plus the frozen Adam moments), then writes a new checkpoint that
``baselines.train --resume`` can continue.  The forward pass of the widened
model is numerically identical to the original before any further training.

Example:
    python experiments/widen_checkpoint.py --input checkpoint.npz \
        --output checkpoint-widen128.npz --hidden 128
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

PARAM_KEYS = ("w1", "b1", "w2", "b2")
ADAM_WIDE = {"adam_first_w1": 1, "adam_second_w1": 1,
             "adam_first_b1": 0, "adam_second_b1": 0,
             "adam_first_w2": 0, "adam_second_w2": 0}


def _pad(array: np.ndarray, axis: int, width: int) -> np.ndarray:
    pad = [(0, 0)] * array.ndim
    pad[axis] = (0, width - array.shape[axis])
    return np.pad(array, pad, mode="constant")


def widen(source: Path, destination: Path, width: int) -> None:
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    metadata = json.loads(np.load(io.BytesIO(members["metadata.npy"]), allow_pickle=True).item())
    current = int(metadata["hidden"])
    if width < current:
        raise ValueError("new hidden width must be >= current width")
    arrays = {}
    for name, raw in members.items():
        if not name.endswith(".npy") or name == "metadata.npy":
            continue
        key = name[:-4]
        value = np.load(io.BytesIO(raw), allow_pickle=False)
        if key in ADAM_WIDE:
            value = _pad(value, ADAM_WIDE[key], width)
        elif key == "w1":
            value = _pad(value, 1, width)
        elif key in ("b1", "w2"):
            value = _pad(value, 0, width)
        arrays[key] = value
    metadata["hidden"] = width
    metadata["parameter_count"] = int(sum(arrays[key].size for key in PARAM_KEYS))
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, value in arrays.items():
            buffer = io.BytesIO()
            np.save(buffer, value)
            archive.writestr(key + ".npy", buffer.getvalue())
        buffer = io.BytesIO()
        np.save(buffer, np.asarray(json.dumps(metadata)))
        archive.writestr("metadata.npy", buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hidden", type=int, default=128)
    args = parser.parse_args()
    widen(Path(args.input), Path(args.output), int(args.hidden))
    print("wrote %s (%d bytes)" % (args.output, Path(args.output).stat().st_size))


if __name__ == "__main__":
    main()
