"""Independent prediction entry point required by the platform.

Reads JSONL requests (one per line) and writes JSONL predictions.

Environment (all optional):
    TASK           A | B | C (default A)
    PACKAGE_ROOT   mounted baseline package
    CHECKPOINT     checkpoint.npz path
    INPUT          request JSONL
    OUTPUT         prediction JSONL

The runner auto-detects common mount layouts:
    package: /workspace/package, /data/package, /app/package, /package
    input:   /workspace/batch/requests.jsonl, /input/requests.jsonl,
             /data/batch/requests.jsonl, /workspace/batch/validation.jsonl
    output:  /workspace/output, /output, /data/output
    checkpoint: package/checkpoint.npz, /workspace/output/checkpoint.npz

Each request line may be {"inputs": {...}} or the raw inputs object.
Output follows the platform protocol:
    classification: {"outputs": [{"label": str, "score": float}, ...]}
    regression:     {"outputs": {"value": float}}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.platform_runner import (  # noqa: E402
    OUTPUT_CANDIDATES,
    _find_checkpoint,
    _find_package_root,
    _first_output_dir,
)

TASKS = {
    "A": ("a-gas", "classification"),
    "B": ("b-bearing", "regression"),
    "C": ("c-engine", "regression"),
}

INPUT_CANDIDATES = [
    "/workspace/batch/requests.jsonl",
    "/workspace/batch/validation.jsonl",
    "/input/requests.jsonl",
    "/workspace/input/requests.jsonl",
    "/data/batch/requests.jsonl",
    "/data/batch/validation.jsonl",
    "/data/requests.jsonl",
]


def _code_root(task: str, package_root: Path | None) -> Path:
    if package_root and (package_root / "baselines").is_dir():
        return package_root
    local = ROOT / "tasks" / TASKS[task][0]
    if (local / "baselines").is_dir():
        return local
    raise SystemExit(
        "baselines not found; mount the platform baseline package or copy it into tasks/"
    )


def _find_input(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
    for candidate in INPUT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def _find_output(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    if os.environ.get("OUTPUT"):
        return Path(os.environ["OUTPUT"])
    chosen = _first_output_dir(OUTPUT_CANDIDATES)
    if chosen is not None:
        return chosen / "predictions.jsonl"
    return Path("/workspace/output/predictions.jsonl")


def main() -> int:
    parser = argparse.ArgumentParser(description="Harness prediction entry point")
    parser.add_argument("--task", default=os.environ.get("TASK", "A"))
    parser.add_argument("--package-root", default=os.environ.get("PACKAGE_ROOT"))
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT"))
    parser.add_argument("--input", default=os.environ.get("INPUT"))
    parser.add_argument("--output", default=os.environ.get("OUTPUT"))
    args = parser.parse_args()

    task = args.task.upper()
    if task not in TASKS:
        print(f"unsupported TASK={task!r}", file=sys.stderr)
        return 2

    package_root = _find_package_root(args.package_root)
    if package_root is not None:
        package_root = package_root.resolve()
    code_root = _code_root(task, package_root)
    sys.path.insert(0, str(code_root))

    from baselines.model import Model
    from baselines.predict import predict

    checkpoint = _find_checkpoint(package_root, args.checkpoint)
    if checkpoint is None:
        for candidate in ("/workspace/output/checkpoint.npz", "/output/checkpoint.npz", "/data/output/checkpoint.npz"):
            if Path(candidate).is_file():
                checkpoint = Path(candidate)
                break
    source = _find_input(args.input)
    target = _find_output(args.output).resolve()

    if checkpoint is None:
        print("checkpoint.npz not found", file=sys.stderr)
        return 2
    if source is None:
        print("request JSONL not found", file=sys.stderr)
        return 2
    target.parent.mkdir(parents=True, exist_ok=True)

    model = Model.load(str(checkpoint))
    count = 0
    with source.open("r", encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            request = json.loads(line)
            inputs = request.get("inputs", request)
            writer.write(json.dumps(predict(model, inputs), ensure_ascii=False) + "\n")
            count += 1
    print(
        json.dumps(
            {"predictions": count, "checkpoint": str(checkpoint), "output": str(target)},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
