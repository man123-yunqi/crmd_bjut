"""Ordered task-A replay. JSONL snapshots and checkpoints stay in the output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

TASK = Path(__file__).resolve().parents[1]
REPO = TASK.parents[1]
sys.path[:0] = [str(TASK), str(REPO)]
from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset
from baselines.train import train_run, metrics
from harness import actions, drift, gates
from harness._worker import _classification_groups
from harness.config import load_config
import numpy as np

CLASSES = json.loads((TASK / 'baselines/configs/A.json').read_text())['classes']


def identities(dataset):
    # Feature schema is checked by read_dataset. Ignore encoding, order, IDs and metadata.
    for x, y in zip(dataset['x'], dataset['y']):
        values = np.where(x == 0, 0., x).astype('<f8')
        yield hashlib.sha256(values.tobytes() + bytes([int(y)])).digest()


def evaluate(model, data):
    return dict(metrics=metrics(model, data), groups=_classification_groups(model, data))


def snapshot(path, lines):
    path.write_bytes(b'\n'.join(lines) + b'\n')
    return path


def proxy_rounds(public, out, schedule, stratified):
    train_lines = (public / 'train.jsonl').read_bytes().splitlines()
    valid_lines = (public / 'validation.jsonl').read_bytes().splitlines()
    if len(train_lines) != 445 or len(valid_lines) != 1244:
        raise ValueError('Expected the original A public package')
    # Five ordered blocks. Repeat each with changed serialization and unchanged evidence.
    blocks = np.array_split(np.arange(len(train_lines)), 5)
    windows = np.array_split(np.arange(len(valid_lines)), 5)
    if stratified:
        labels = np.array([json.loads(line)['answer'] for line in valid_lines])
        parts = [np.array_split(np.flatnonzero(labels == label), 5) for label in CLASSES]
        windows = [np.sort(np.concatenate(group)) for group in zip(*parts)]
    for i, block in enumerate(blocks):
        val_rows = [valid_lines[j] for j in windows[i]]
        val = snapshot(out / f'v{i}.jsonl', val_rows)
        indices = np.arange(block[-1] + 1) if schedule == 'cumulative' else block
        rows = [train_lines[j] for j in indices]
        for repeat in (False, True):
            step = 2 * i + 1 + repeat
            if repeat:
                rows = [json.dumps(json.loads(row), sort_keys=True).encode() for row in reversed(rows)]
            train = snapshot(out / f't{step}.jsonl', rows)
            yield train, val


def manifest_rounds(manifest):
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    if len(spec['rounds']) != 10:
        raise ValueError('Expected ten authorized snapshots')
    root = manifest.resolve().parent
    checkpoints = root / spec['parent']
    if checkpoint_digest(checkpoints) != spec['parent_sha256']:
        raise ValueError('Initial parent SHA-256 mismatch')
    return checkpoints, [(root / row['train'], root / row['validation']) for row in spec['rounds']]


def replay(public, out, schedule, stratified=False, manifest=None):
    started = time.monotonic()
    cpu = time.process_time()
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_config(REPO / 'configs/harness-a.member.json')
    parent, snapshots = (manifest_rounds(manifest) if manifest else
                         (None, proxy_rounds(public, out, schedule, stratified)))
    previous_validation = None
    seen = set()
    failed = set()
    rounds = []
    begin = time.monotonic()
    for step, (train, val) in enumerate(snapshots, 1):
        ds = read_dataset(train, 'classification', CLASSES)
        vd = read_dataset(val, 'classification', CLASSES, ds['paths'])
        keys = list(identities(ds))
        fresh = []
        for j, key in enumerate(keys):
            if key not in seen:
                fresh.append(j)
                seen.add(key)
        if step == 1:
            if parent is None:
                train_run('A', train, val, out / 'seed', epochs=20, seed=42)
                parent = out / 'seed/checkpoint.npz'
            reference = drift.reference_stats(ds, 'classification', CLASSES)
        model = Model.load(parent)
        before = evaluate(model, vd)
        drop = 0. if previous_validation is None else (
            metrics(model, previous_validation)['macro_f1'] - before['metrics']['macro_f1'])
        shift = None
        if len(fresh) >= cfg['gates']['min_group_support']:
            new = dict(paths=ds['paths'], x=ds['x'][fresh], y=ds['y'][fresh])
            shift = drift.compare(reference, new, cfg, CLASSES)
        pair, reason = actions.pair_head_allowed(cfg, before, ds, CLASSES)
        digest = checkpoint_digest(parent)
        signature = (digest, tuple(sorted(keys)), tuple(sorted(identities(vd))), pair)
        eligible = (step > 1 and shift is not None and
                    (shift['drifted'] or drop >= cfg['drift']['metric_drop_threshold']) and
                    signature not in failed)
        record = dict(round=step, parent=digest, train_sha=ds['sha256'], val_sha=vd['sha256'],
                      new=len(fresh), duplicates=len(keys)-len(fresh), before=before, drop=drop,
                      added_support=np.bincount(ds['y'][fresh], minlength=6).tolist(),
                      shift=shift, eligible=eligible, decision='keep')
        if eligible:
            dest = out / f'candidate-{step}'
            action = actions.build(cfg, 'retrain')
            report = train_run('A', train, val, dest, resume=parent, epochs=action['epochs'],
                               learning_rate=action['learning_rate'], seed=42, pair_head=pair)
            candidate = dest / 'checkpoint.npz'
            loaded = Model.load(candidate)
            after = evaluate(loaded, vd)
            assert after['metrics'] == report['validation_after']
            assert before['metrics'] == report['validation_before']
            assert checkpoint_digest(parent) == digest
            assert np.array_equal(loaded.predict(vd['x']), Model.load(candidate).predict(vd['x']))
            after['training_seconds'] = report['training_seconds']
            gate = gates.compare(cfg, before, after)
            record.update(after=after, candidate=checkpoint_digest(candidate), gate=gate,
                          pair_head=pair, pair_reason=reason)
            if gate['accepted']:
                parent = candidate
                record['decision'] = 'retrain'
            else:
                failed.add(signature)
        previous_validation = vd
        record['wall_s'] = time.monotonic() - begin
        rounds.append(record)
        begin = time.monotonic()
    result = dict(schedule='manifest' if manifest else schedule, stratified=stratified,
                  threads=int(os.environ.get('BASELINE_CPU_THREADS','1')),
                  seed=42, classes=CLASSES, rounds=rounds, final=checkpoint_digest(parent),
                  wall_s=time.monotonic()-started, cpu_s=time.process_time()-cpu,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if stratified and manifest is None:
        full = read_dataset(public / 'validation.jsonl', 'classification', CLASSES)
        result['full_public'] = {
            'sha': full['sha256'],
            'seed': evaluate(Model.load(out / 'seed/checkpoint.npz'), full),
            'selected': evaluate(Model.load(parent), full),
        }
    (out / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='public directory, or JSON file with --manifest')
    parser.add_argument('output', type=Path)
    parser.add_argument('schedule', nargs='?', choices=('current','cumulative'))
    parser.add_argument('--stratified', action='store_true',
                        help='distribute every validation class across five ordered windows')
    parser.add_argument('--manifest', action='store_true',
                        help='authorized ten-round snapshot list and initial parent')
    args = parser.parse_args()
    if args.manifest and args.stratified:
        parser.error('--stratified applies only to the public proxy')
    if bool(args.schedule) == args.manifest:
        parser.error('provide a proxy schedule or --manifest')
    replay(args.source, args.output, args.schedule, args.stratified,
           args.source if args.manifest else None)
