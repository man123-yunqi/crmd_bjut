"""Benchmark the two task A evaluators with the same frozen checkpoint and data."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import process_time

from v10_trigger_replay import common, evaluate_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    parent = common.Model.load(args.parent)
    validation = common.read_dataset(args.validation, "classification", common.CLASSES, parent.meta["paths"])
    expected = common.evaluate(parent, validation)
    methods = {"original": common.evaluate, "single_pass": evaluate_once}
    timings = {name: [] for name in methods}
    for trial in range(7):
        order = list(methods) if trial % 2 == 0 else reversed(methods)
        for name in order:
            started = process_time()
            for _ in range(200):
                measured = methods[name](parent, validation)
            timings[name].append((process_time() - started) / 200)
            if measured != expected:
                raise RuntimeError(f"Evaluation changed the output for {name}")
    print(json.dumps({"cpu_seconds_per_evaluation": {
        name: {"median": median(values), "min": min(values), "max": max(values), "runs": values}
        for name, values in timings.items()
    }}, indent=2))


if __name__ == "__main__":
    main()
