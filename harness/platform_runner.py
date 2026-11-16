"""Container entry point for the evaluation platform.

The official SDK has not been distributed, so this runner follows a standard
convention and auto-detects common mount layouts.

Environment (all optional):
    TASK                 A | B | C (default A)
    PACKAGE_ROOT         baseline package directory
    BASELINE_CHECKPOINT  checkpoint.npz path
    BATCH_DIR            directory with train.jsonl and validation.jsonl
    WORKDIR              harness state directory
    OUTPUT_DIR           decision output directory
    PYTRIO_API_KEY       enables LLM diagnosis when set
    PYTRIO_BASE_URL      default https://pytrio.com/api/openai/v1
    PYTRIO_MODEL         default Qwen/Qwen3.8-27B
    FORCE_ACTION         optional whitelisted action for a manual trial

Auto-detected defaults:
    package: /workspace/package, /data/package, /app/package, /package
    batch:   /workspace/batch, /data/batch, /input, /workspace/input
    output:  /workspace/output, /output, /data/output
    state:   /workspace/state, /state

CLI arguments override environment variables.  Exit codes: 0 success,
2 configuration/run error.
"""

from __future__ import annotations

import argparse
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

PACKAGE_CANDIDATES = ["/workspace/package", "/data/package", "/app/package", "/package"]
BATCH_CANDIDATES = ["/workspace/batch", "/data/batch", "/input", "/workspace/input"]
OUTPUT_CANDIDATES = ["/workspace/output", "/output", "/data/output"]
STATE_CANDIDATES = ["/workspace/state", "/state"]


def _first_dir(candidates: list[str], marker: str | None = None) -> Path | None:
    for candidate in candidates:
        path = Path(candidate)
        if path.is_dir() and (marker is None or (path / marker).exists()):
            return path
    return None


def _mount_points() -> set[str]:
    points: set[str] = set()
    try:
        with open("/proc/mounts", "r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                parts = line.split()
                if len(parts) >= 2:
                    points.add(parts[1].replace("\\040", " "))
    except OSError:
        pass
    return points


def _first_output_dir(candidates: list[str]) -> Path | None:
    """Prefer a real mount so results survive the container."""
    mounted = _mount_points()
    for candidate in candidates:
        path = Path(candidate)
        if path.is_dir() and candidate in mounted:
            return path
    for candidate in candidates:
        path = Path(candidate)
        if path.is_dir() and os.access(path, os.W_OK):
            return path
    return None


def _code_root(task: str, mounted: Path | None) -> Path | None:
    """Prefer code shipped in the image; the mounted package is data/checkpoint."""
    local = ROOT / "tasks" / TASKS[task][0]
    if (local / "baselines").is_dir():
        return local
    return mounted


def _find_package_root(explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if path.is_dir():
            return path
    for marker in ("baselines", "checkpoint.npz", "public"):
        found = _first_dir(PACKAGE_CANDIDATES, marker)
        if found is not None:
            return found
    return _first_dir(PACKAGE_CANDIDATES)


def _find_checkpoint(package_root: Path | None, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
    candidates = []
    if package_root:
        candidates.append(package_root / "checkpoint.npz")
    candidates += [
        Path("/workspace/package/checkpoint.npz"),
        Path("/data/package/checkpoint.npz"),
        Path("/data/checkpoint.npz"),
        Path("/workspace/checkpoint.npz"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _resolve_batch(explicit: str | None, package_root: Path | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        if (path / "train.jsonl").is_file():
            return path
        if (path / "validation.jsonl").is_file():
            return path
    found = _first_dir(BATCH_CANDIDATES, "train.jsonl")
    if found:
        return found
    # a parent directory containing batch_XX/train.jsonl
    for base in [Path("/workspace/batches"), Path("/data/batches")]:
        if base.is_dir():
            batches = sorted(path for path in base.glob("batch_*") if (path / "train.jsonl").is_file())
            if batches:
                return batches[-1]
    if package_root and (package_root / "public" / "train.jsonl").is_file():
        return package_root / "public"
    return None


def build_config(args: argparse.Namespace) -> tuple[Path, dict]:
    task = args.task.upper()
    if task not in TASKS:
        raise SystemExit(f"unsupported TASK={task!r}; use A, B or C")
    _, template_name, metric, direction = TASKS[task]

    mounted = _find_package_root(args.package_root)
    code_root = _code_root(task, mounted)
    if code_root is None:
        raise SystemExit("code root not found; mount the baseline package or pass --package-root")
    code_root = code_root.resolve()

    batch_dir = _resolve_batch(args.batch_dir, mounted or code_root)
    if batch_dir is None:
        raise SystemExit("batch directory not found; mount train.jsonl/validation.jsonl or pass --batch-dir")

    checkpoint = _find_checkpoint(mounted or code_root, args.checkpoint)
    if checkpoint is None:
        raise SystemExit("checkpoint.npz not found; mount the parent checkpoint or pass --checkpoint")

    workdir = Path(args.workdir or os.environ.get("WORKDIR") or _first_dir(STATE_CANDIDATES) or "/workspace/state").resolve()
    explicit_output = args.output_dir or os.environ.get("OUTPUT_DIR")
    output = Path(
        explicit_output or _first_output_dir(OUTPUT_CANDIDATES) or "/workspace/output"
    ).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    template = json.loads((ROOT / template_name).read_text(encoding="utf-8"))
    template["task"] = task
    template["profile"] = task
    template["package_root"] = str(code_root)
    template["baseline_checkpoint"] = str(checkpoint)
    template["workdir"] = str(workdir)
    template["data"] = {
        "train": str(batch_dir / "train.jsonl"),
        "validation": str(batch_dir / "validation.jsonl"),
    }
    template["gates"]["metric"] = metric
    template["gates"]["direction"] = direction

    api_key = os.environ.get("PYTRIO_API_KEY", "").strip()
    if args.llm is False:
        template["llm"]["enabled"] = False
    elif args.llm is True:
        template["llm"]["enabled"] = True
    else:
        template["llm"]["enabled"] = bool(api_key)
    if os.environ.get("PYTRIO_BASE_URL"):
        template["llm"]["base_url"] = os.environ["PYTRIO_BASE_URL"]
    if os.environ.get("PYTRIO_MODEL"):
        template["llm"]["model"] = os.environ["PYTRIO_MODEL"]

    config_path = workdir / "config.json"
    config_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return config_path, {"output": output}


def main() -> int:
    parser = argparse.ArgumentParser(description="Harness container runner")
    parser.add_argument("--task", default=os.environ.get("TASK", "A"))
    parser.add_argument("--package-root", default=None)
    parser.add_argument("--checkpoint", default=os.environ.get("BASELINE_CHECKPOINT"))
    parser.add_argument("--batch-dir", default=os.environ.get("BATCH_DIR"))
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--force-action", default=os.environ.get("FORCE_ACTION"))
    parser.add_argument("--llm", dest="llm", action="store_true")
    parser.add_argument("--no-llm", dest="llm", action="store_false")
    parser.set_defaults(llm=None)
    args = parser.parse_args()

    try:
        config_path, extra = build_config(args)
        config = load_config(config_path)
        state_file = Path(config["workdir"]) / "state.json"
        if not state_file.is_file():
            print("[i] initialising harness state", file=sys.stderr)
            loop.init(config_path, force=True)

        batch_dir = Path(config["data"]["train"]).parent
        record = loop.run_cycle(config_path, batch_dir, force_action=args.force_action or None)

        output = extra["output"]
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
