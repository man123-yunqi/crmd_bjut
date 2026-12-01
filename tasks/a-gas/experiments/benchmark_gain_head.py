"""Measure evaluation CPU time with a fixed parent and gain-head candidates."""

import argparse
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time

from a_evaluation import evaluate_once
from acetaldehyde_gain_head import AcetaldehydeGainHead, load_head
from controlled_resume import np, read_data


def reference_model(directory, checkpoint):
    name = "unoptimized_a_baselines"
    spec = spec_from_file_location(name, directory / "__init__.py", submodule_search_locations=[str(directory)])
    package = module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return import_module(f"{name}.model").Model.load(checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("bidirectional", type=Path)
    parser.add_argument("consensus", type=Path)
    parser.add_argument("--envelope", type=Path)
    parser.add_argument("--reference-package", type=Path,
                        help="task A baselines directory from the unoptimized commit")
    args = parser.parse_args()
    both, _ = load_head(args.bidirectional)
    consensus, _ = load_head(args.consensus)
    validation = read_data(args.validation, both.meta["paths"])
    models = {"static": both.core, "bidirectional": both, "consensus": consensus}
    if args.envelope:
        models["envelope"], _ = load_head(args.envelope)
    if args.reference_package:
        metadata = json.loads(args.consensus.read_text(encoding="utf-8"))
        reference = reference_model(args.reference_package, metadata["core"])
        old_consensus = AcetaldehydeGainHead(reference, consensus.head, shared_projection=False)
        for rows in (validation["x"], validation["x"][:1]):
            np.testing.assert_array_equal(reference.predict(rows), both.core.predict(rows))
            np.testing.assert_array_equal(old_consensus.predict(rows), consensus.predict(rows))
        models = {"old_static": reference, "old_consensus": old_consensus, **models}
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
