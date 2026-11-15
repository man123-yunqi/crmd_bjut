"""Independent prediction entry point required by the platform.

Reads JSONL requests (one per line) and writes JSONL predictions.

Environment:
    TASK           A | B | C (default A)
    PACKAGE_ROOT   mounted baseline package (default /workspace/package)
    CHECKPOINT     checkpoint.npz path (default $PACKAGE_ROOT/checkpoint.npz)
    INPUT          request JSONL (default /workspace/batch/requests.jsonl)
    OUTPUT         prediction JSONL (default /workspace/output/predictions.jsonl)

Each request line may be either {"inputs": {...}} or the raw inputs object.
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

TASKS = {
    "A": ("a-gas", "classification"),
    "B": ("b-bearing", "regression"),
    "C": ("c-engine", "regression"),
}


def _code_root(task: str) -> Path:
    package = Path(os.environ.get("PACKAGE_ROOT", "/workspace/package")).resolve()
    if (package / "baselines").is_dir():
        return package
    local = ROOT / "tasks" / TASKS[task][0]
    if (local / "baselines").is_dir():
        return local
    raise SystemExit(
        f"baselines not found under {package} or {local}; "
        "mount the platform baseline package or copy it into tasks/"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="PyTRiO harness prediction entry point")
    parser.add_argument("--task", default=os.environ.get("TASK", "A"))
    parser.add_argument("--package-root", default=os.environ.get("PACKAGE_ROOT", "/workspace/package"))
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT"))
    parser.add_argument("--input", default=os.environ.get("INPUT", "/workspace/batch/requests.jsonl"))
    parser.add_argument("--output", default=os.environ.get("OUTPUT", "/workspace/output/predictions.jsonl"))
    args = parser.parse_args()

    task = args.task.upper()
    if task not in TASKS:
        print(f"unsupported TASK={task!r}", file=sys.stderr)
        return 2

    os.environ["PACKAGE_ROOT"] = args.package_root
    code_root = _code_root(task)
    sys.path.insert(0, str(code_root))

    from baselines.model import Model
    from baselines.predict import predict

    checkpoint = Path(
        args.checkpoint or (Path(args.package_root) / "checkpoint.npz")
    ).resolve()
    source = Path(args.input).resolve()
    target = Path(args.output).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    if not checkpoint.is_file():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2
    if not source.is_file():
        print(f"request file not found: {source}", file=sys.stderr)
        return 2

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
    print(json.dumps({"predictions": count, "checkpoint": str(checkpoint)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
