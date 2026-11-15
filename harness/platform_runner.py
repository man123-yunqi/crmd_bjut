"""Container entry point for the evaluation platform.

The exact platform protocol is not public yet, so this runner uses explicit
environment variables. Adapt the names once the organizer publishes the SDK.

Environment:
    TASK                 A | B | C (default A)
    PACKAGE_ROOT         baseline package mounted by the platform (default /workspace/package)
    BASELINE_CHECKPOINT  default: $PACKAGE_ROOT/checkpoint.npz
    BATCH_DIR            directory with train.jsonl and validation.jsonl (default /workspace/batch)
    WORKDIR              harness state directory (default /workspace/state)
    OUTPUT_DIR           decision output directory (default /workspace/output)
    PYTRIO_API_KEY       optional; enables LLM diagnosis
    PYTRIO_BASE_URL      default https://pytrio.com/api/openai/v1
    PYTRIO_MODEL         default Qwen/Qwen3.8-27B
    FORCE_ACTION         optional whitelisted action for a manual trial

Exit codes: 0 success, 2 configuration/run error.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness import loop  # noqa: E402
from harness.config import load_config  # noqa: E402

TASKS = {
    "A": ("a-gas", "configs/harness-a.member.json", "macro_f1", "higher"),
    "B": ("b-bearing", "configs/harness-b.member.json", "rmse", "lower"),
    "C": ("c-engine", "configs/harness-c.member.json", "rmse", "lower"),
}


def build_config(task: str) -> Path:
    task = task.upper()
    if task not in TASKS:
        raise SystemExit(f"unsupported TASK={task!r}; use A, B or C")
    _, template_name, metric, direction = TASKS[task]

    package_root = Path(os.environ.get("PACKAGE_ROOT", "/workspace/package")).resolve()
    baseline = Path(os.environ.get("BASELINE_CHECKPOINT", package_root / "checkpoint.npz")).resolve()
    batch_dir = Path(os.environ.get("BATCH_DIR", "/workspace/batch")).resolve()
    workdir = Path(os.environ.get("WORKDIR", "/workspace/state")).resolve()
    output = Path(os.environ.get("OUTPUT_DIR", "/workspace/output")).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    template = json.loads((ROOT / template_name).read_text(encoding="utf-8"))
    template["task"] = task
    template["profile"] = task
    template["package_root"] = str(package_root)
    template["baseline_checkpoint"] = str(baseline)
    template["workdir"] = str(workdir)
    template["data"] = {
        "train": str(batch_dir / "train.jsonl"),
        "validation": str(batch_dir / "validation.jsonl"),
    }
    template["gates"]["metric"] = metric
    template["gates"]["direction"] = direction

    api_key = os.environ.get("PYTRIO_API_KEY", "").strip()
    template["llm"]["enabled"] = bool(api_key)
    if os.environ.get("PYTRIO_BASE_URL"):
        template["llm"]["base_url"] = os.environ["PYTRIO_BASE_URL"]
    if os.environ.get("PYTRIO_MODEL"):
        template["llm"]["model"] = os.environ["PYTRIO_MODEL"]

    config_path = workdir / "config.json"
    config_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return config_path


def main() -> int:
    task = os.environ.get("TASK", "A")
    try:
        config_path = build_config(task)
        config = load_config(config_path)
        state_file = Path(config["workdir"]) / "state.json"
        if not state_file.is_file():
            print("[i] initialising harness state", file=sys.stderr)
            loop.init(config_path, force=True)

        batch_dir = Path(config["data"]["train"]).parent
        force_action = os.environ.get("FORCE_ACTION") or None
        record = loop.run_cycle(config_path, batch_dir, force_action=force_action)

        output = Path(os.environ.get("OUTPUT_DIR", "/workspace/output")).resolve()
        (output / "decision.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        validation = {
            "format": "aiplus.validation.v1",
            "task": record["task"],
            "metrics": record["before"].get("metrics"),
            "candidate": (record.get("candidate") or {}).get("metrics"),
            "decision": record["decision"],
            "cycle": record["cycle"],
        }
        (output / "validation.json").write_text(
            json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name in ("state.json", "decisions.jsonl"):
            source = Path(config["workdir"]) / name
            if source.is_file():
                shutil.copy2(source, output / name)

        # Deliver the current industrial model in the checkpoint.npz convention.
        state = json.loads((Path(config["workdir"]) / "state.json").read_text(encoding="utf-8"))
        active_checkpoint = Path(state["active"]["checkpoint"])
        if active_checkpoint.is_file():
            shutil.copy2(active_checkpoint, output / "checkpoint.npz")

        total = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
        if total > 64 * 1024 * 1024:
            print(f"[ERROR] artifacts exceed 64 MiB: {total} bytes", file=sys.stderr)
            return 2
        (output / "artifact_manifest.json").write_text(
            json.dumps(
                {
                    "files": {
                        path.name: {"bytes": path.stat().st_size}
                        for path in sorted(output.rglob("*"))
                        if path.is_file()
                    },
                    "total_bytes": total,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {"decision": record["decision"], "cycle": record["cycle"], "artifact_bytes": total},
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
