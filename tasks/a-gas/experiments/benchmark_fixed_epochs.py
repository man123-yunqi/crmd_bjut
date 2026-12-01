"""Measure the bitwise-equivalent A fixed-epoch validation schedules."""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

from controlled_resume import (CLASSES, CONFIG, EPOCHS, LEARNING_RATE, SEED, V6_PARENT_SHA,
                               evaluate, read_data)
from baselines.data import sha256
from baselines.model import Model, checkpoint_digest, _THREADS
from baselines.train import train_run
from harness import actions, gates


def sample(public, parent, output, final_only):
    parent_sha = checkpoint_digest(parent)
    if parent_sha != V6_PARENT_SHA:
        raise ValueError("benchmark requires the verified V6 replay parent")
    train = read_data(public / "train.jsonl")
    validation = read_data(public / "validation.jsonl", train["paths"])
    before = evaluate(Model.load(parent), validation)
    pair, _ = actions.pair_head_allowed(CONFIG, before, train, CLASSES)
    wall, cpu = time.perf_counter(), time.process_time()
    report = train_run("A", public / "train.jsonl", public / "validation.jsonl", output,
                       resume=parent, epochs=EPOCHS, seed=SEED, learning_rate=LEARNING_RATE,
                       pair_head=pair, final_validation_only=final_only)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    candidate = Model.load(output / "checkpoint.npz")
    after = evaluate(candidate, validation)
    if before["metrics"] != report["validation_before"] or after["metrics"] != report["validation_after"]:
        raise RuntimeError("training report and reloaded output disagree")
    if checkpoint_digest(parent) != parent_sha:
        raise RuntimeError("benchmark changed its parent")
    return {
        "train_sha256": train["sha256"], "public_sha256": validation["sha256"], "parent_sha256": parent_sha,
        "checkpoint_sha256": report["checkpoint_sha256"], "prediction_sha256": sha256(candidate.predict(validation["x"]).tobytes()),
        "final_steps": report["final_steps"], "final_epochs": report["final_epochs"], "before": before, "after": after,
        "gate": gates.compare(CONFIG, before, {**after, "training_seconds": report["training_seconds"]}),
        "training_s": report["training_seconds"], "wall_s": wall, "cpu_s": cpu, "peak_mib": peak,
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": _THREADS,
    }


def compare(public, parent, output, repeat):
    output.mkdir(parents=True, exist_ok=False)
    results = {"every_epoch": [], "final_only": []}
    reference = None
    for repetition in range(1, repeat + 1):
        order = ("every_epoch", "final_only") if repetition % 2 else ("final_only", "every_epoch")
        for mode in order:
            destination = output / f"{mode}-{repetition:02}"
            run = subprocess.run([sys.executable, "-B", __file__, str(public), str(parent),
                                  str(destination), "--sample", mode],
                                 check=True, capture_output=True, text=True, encoding="utf-8")
            row = json.loads(run.stdout)
            history = [json.loads(line) for line in (destination / "history.jsonl").read_text().splitlines()]
            if mode == "final_only" and [item["validation"] is None for item in history] != [True, True, False]:
                raise RuntimeError("fixed-epoch history misreports the validation measurements")
            losses = [(item["epoch"], item["step"], item["loss"]) for item in history]
            fields = ("checkpoint_sha256", "prediction_sha256", "before", "after", "final_steps", "final_epochs")
            equality = ([row[key] for key in fields], losses, row["gate"]["accepted"], row["gate"]["reasons"])
            if reference is None:
                reference = equality
            elif reference != equality:
                raise RuntimeError(f"non-equivalent run in {destination.name}")
            results[mode].append(row)
    summary = {}
    for mode, rows in results.items():
        summary[mode] = {}
        for field in ("training_s", "wall_s", "cpu_s", "peak_mib"):
            values = [row[field] for row in rows]
            summary[mode][field] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    report = {"platform": platform.platform(), "repeat": repeat, "bitwise_identical": True,
              "summary": summary, "runs": results}
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--sample", choices=("every_epoch", "final_only"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample:
        print(json.dumps(sample(args.public, args.parent, args.output, args.sample == "final_only")))
    else:
        if args.repeat < 3:
            parser.error("use at least three independent processes per schedule")
        compare(args.public, args.parent, args.output, args.repeat)


if __name__ == "__main__":
    main()
