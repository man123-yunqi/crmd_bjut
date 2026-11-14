"""Command line entry point.

    python -m harness.cli init   --config configs/harness-a.example.json
    python -m harness.cli run    --config configs/harness-a.example.json --batch <dir>
    python -m harness.cli status --config configs/harness-a.example.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import loop, simulator
from .actions import ACTIONS


def _print_human(record: dict) -> None:
    print(f"cycle:            {record['cycle']} ({record['task']})")
    print(f"action:           {record['action_description']}")
    print(f"decision:         {record['decision']}")
    print(f"drift detected:   {record['drift'].get('drifted')} "
          f"(max_psi={record['drift'].get('max_psi', 0):.3f}, "
          f"max_ks={record['drift'].get('max_ks', 0):.3f})")
    print(f"worsening:        {record['performance_worsening']:+.2%}")
    print(f"diagnosis source: {record['diagnosis'].get('source')}")
    print(f"cause:            {record['diagnosis'].get('cause')}")
    before = record['before'].get('metrics', {})
    print(f"before metrics:   {before}")
    if record.get('candidate'):
        print(f"candidate:        {record['candidate'].get('metrics')}")
    if record.get('gate'):
        gate = record['gate']
        print(f"gate accepted:    {gate.get('accepted')}")
        for reason in gate.get('reasons', []):
            print(f"  - {reason}")
    if record.get('error'):
        print(f"error:            {record['error']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness", description="Self-evolving training harness")
    sub = parser.add_subparsers(dest="command", required=True)

    init_parser = sub.add_parser("init", help="build reference statistics and initialise state")
    init_parser.add_argument("--config", required=True)
    init_parser.add_argument("--force", action="store_true", help="overwrite existing state")

    run_parser = sub.add_parser("run", help="run one closed-loop cycle")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--batch", required=True, help="directory with train.jsonl and validation.jsonl")
    run_parser.add_argument("--force-action", choices=list(ACTIONS), help="operator override (demo/testing)")
    group = run_parser.add_mutually_exclusive_group()
    group.add_argument("--llm", dest="llm", action="store_true", help="force LLM diagnosis on")
    group.add_argument("--no-llm", dest="llm", action="store_false", help="force rule-based diagnosis")
    run_parser.set_defaults(llm=None)
    run_parser.add_argument("--json", action="store_true", help="print the full decision record")

    status_parser = sub.add_parser("status", help="show the current state")
    status_parser.add_argument("--config", required=True)
    status_parser.add_argument("--json", action="store_true")

    make_parser = sub.add_parser(
        "make-batches", help="split a public JSONL into ordered batch directories"
    )
    make_parser.add_argument("--source", required=True)
    make_parser.add_argument("--out", required=True)
    make_parser.add_argument("--batches", type=int, default=3)
    make_parser.add_argument("--group-by", default=None, help="e.g. meta.bearing or meta.source_subset,meta.unit")
    make_parser.add_argument("--order-by", default=None, help="e.g. meta.snapshot or meta.cycle")
    make_parser.add_argument("--train-ratio", type=float, default=0.8)
    make_parser.add_argument("--force", action="store_true")

    run_all_parser = sub.add_parser("run-all", help="run one cycle per batch_* directory")
    run_all_parser.add_argument("--config", required=True)
    run_all_parser.add_argument("--batches", required=True)
    all_group = run_all_parser.add_mutually_exclusive_group()
    all_group.add_argument("--llm", dest="llm", action="store_true")
    all_group.add_argument("--no-llm", dest="llm", action="store_false")
    run_all_parser.set_defaults(llm=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            harness_state = loop.init(args.config, force=args.force)
            active = harness_state["active"]
            print(f"task:             {harness_state['task']}")
            print(f"reference rows:   {harness_state['reference'].get('rows')}")
            print(f"baseline metrics: {active.get('metrics')}")
            print(f"baseline groups:  {active.get('groups')}")
            return 0

        if args.command == "run":
            record = loop.run_cycle(
                args.config,
                args.batch,
                force_action=args.force_action,
                llm_override=args.llm,
            )
            if args.json:
                print(loop.dumps(record))
            else:
                _print_human(record)
            return 0 if record["decision"] != "error" else 1

        if args.command == "make-batches":
            manifest = simulator.make_batches(
                source=args.source,
                out_dir=args.out,
                batches=args.batches,
                group_by=args.group_by,
                order_by=args.order_by,
                train_ratio=args.train_ratio,
                force=args.force,
            )
            print(f"source:  {manifest['source']} ({manifest['rows']} rows)")
            print(f"out:     {args.out}")
            for batch in manifest["batches"]:
                groups = batch.get("groups") or []
                print(
                    f"  {batch['name']}: train={batch['train_rows']} "
                    f"validation={batch['validation_rows']} groups={len(groups)}"
                )
            if manifest.get("reduced_batches"):
                print(f"note: {manifest['reduced_batches']}")
            return 0

        if args.command == "run-all":
            batch_root = Path(args.batches).expanduser().resolve()
            directories = sorted(
                path for path in batch_root.glob("batch_*") if (path / "train.jsonl").is_file()
            )
            if not directories:
                print(f"no batch_* directories under {batch_root}", file=sys.stderr)
                return 2
            results = []
            for directory in directories:
                record = loop.run_cycle(args.config, directory, llm_override=args.llm)
                results.append(record)
                print(
                    f"{directory.name}: {record['decision']:<8} "
                    f"action={record['action']['name']:<20} "
                    f"drift={record['drift'].get('drifted')} "
                    f"before={record['before']['metrics']}"
                )
            errors = sum(1 for item in results if item["decision"] == "error")
            accepted = sum(1 for item in results if item["decision"] == "accept")
            print(f"summary: {len(results)} cycles, {accepted} accepted, {errors} errors")
            return 0 if not errors else 1

        if args.command == "status":
            payload = loop.status(args.config)
            if args.json:
                print(loop.dumps(payload))
            else:
                print(f"task:        {payload['task']}")
                print(f"cycle:       {payload['cycle']}")
                print(f"active:      {payload['active']['label']} -> {payload['active']['checkpoint']}")
                print(f"metrics:     {payload['active']['metrics']}")
                previous = payload.get("previous")
                print(f"previous:    {previous['label'] if previous else None}")
                print("last decisions:")
                for item in payload["last_decisions"]:
                    print(
                        f"  - cycle {item['cycle']}: {item['decision']} "
                        f"({item['action']}, drift={item['drift_detected']})"
                    )
            return 0
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
