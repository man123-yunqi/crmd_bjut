"""Measure evaluation CPU time with a fixed parent and gain-head candidates."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import process_time

from a_evaluation import evaluate_once
from acetaldehyde_gain_head import load_head
from controlled_resume import read_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("bidirectional", type=Path)
    parser.add_argument("consensus", type=Path)
    args = parser.parse_args()
    both, _ = load_head(args.bidirectional)
    consensus, _ = load_head(args.consensus)
    validation = read_data(args.validation, both.meta["paths"])
    models = {"static": both.core, "bidirectional": both, "consensus": consensus}
    timings = {name: [] for name in models}
    for trial in range(5):
        names = list(models) if trial % 2 == 0 else reversed(models)
        for name in names:
            started = process_time()
            for _ in range(100):
                evaluate_once(models[name], validation)
            timings[name].append((process_time() - started) / 100)
    print(json.dumps({name: {"median": median(values), "samples": values}
                      for name, values in timings.items()}, indent=2))


if __name__ == "__main__":
    main()
