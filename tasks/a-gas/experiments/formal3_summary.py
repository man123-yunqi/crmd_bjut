"""Summarize independent Linux runs produced by formal3_replay.py."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(source):
    groups = defaultdict(list)
    for path in sorted(source.glob('*.json')):
        run = json.loads(path.read_text())
        layout = 'six-class' if run['stratified'] else 'ordered'
        groups[f"{layout}-{run['schedule']}-{run['threads']}t"].append(run)
    result = {}
    for group, runs in groups.items():
        if len(runs) < 3:
            raise ValueError(f'need three independent measurements for {group}')
        first = runs[0]
        for run in runs[1:]:
            assert run['final'] == first['final']
            for a, b in zip(run['rounds'], first['rounds'], strict=True):
                for field in ('parent','candidate','before','decision','train_sha','val_sha'):
                    assert a.get(field) == b.get(field)
                assert a.get('after', {}).get('groups') == b.get('after', {}).get('groups')
        stats = {}
        for field in ('wall_s', 'cpu_s', 'peak_mib'):
            values = [run[field] for run in runs]
            stats[field] = dict(samples=values, median=median(values), min=min(values), max=max(values))
        result[group] = dict(performance=stats, final=first['final'])
        if first['threads'] == 1:
            result[group]['rounds'] = first['rounds']
            if 'full_public' in first:
                result[group]['full_public'] = first['full_public']
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.source), indent=1) + '\n')
