"""Single shadow candidate on the frozen parent path of a six-class replay."""
import argparse
import json
from pathlib import Path
import time

from formal3_replay import CLASSES, REPO, Model, checkpoint_digest, evaluate, gates, load_config, np, read_dataset


def features(x):
    groups = (np.sign(x) * np.log1p(np.abs(x))).reshape(-1, 16, 8)
    absolute = groups.mean(axis=2, keepdims=True)
    centered = groups - absolute
    normalized = centered / np.maximum(groups.std(axis=2, keepdims=True), 1e-6)
    return np.concatenate((normalized, absolute), axis=2).reshape(len(x), -1)


class Correction:
    def __init__(self, parent, coefficients):
        self.parent = parent
        self.meta = parent.meta
        self.weights = coefficients

    def predict(self, x):
        # Scores are used for argmax only.
        return self.parent.predict(x) + features(x) @ self.weights


def run(root):
    replay = json.loads((root / 'result.json').read_text())
    cfg = load_config(REPO / 'configs/harness-a.member.json')
    destination = root / 'shadow'
    destination.mkdir()
    parent_path = root / 'seed/checkpoint.npz'
    rows = []
    for record in replay['rounds']:
        if not record['eligible']:
            continue
        step = record['round']
        assert checkpoint_digest(parent_path) == record['parent']
        parent = Model.load(parent_path)
        train = read_dataset(root / f't{step}.jsonl', 'classification', CLASSES)
        valid = read_dataset(root / f'v{(step-1)//2}.jsonl', 'classification', CLASSES)
        assert train['sha256'] == record['train_sha'] and valid['sha256'] == record['val_sha']
        started = time.monotonic()
        x = features(train['x'])
        residual = np.eye(len(CLASSES))[train['y']] - parent.predict(train['x'])
        # Unit regularization on mean squared error. No validation fitting.
        weights = np.linalg.solve(x.T @ x + len(x)*np.eye(x.shape[1]), x.T @ residual)
        checkpoint = destination / f'correction-{step}.npy'
        np.save(checkpoint, weights)
        model = Correction(parent, np.load(checkpoint, allow_pickle=False))
        assert np.array_equal(Correction(parent, weights).predict(valid['x']), model.predict(valid['x']))
        after = evaluate(model, valid)
        after['training_seconds'] = time.monotonic() - started
        rows.append(dict(round=step, parent=record['parent'], correction=checkpoint_digest(checkpoint),
                         before=record['before'], after=after, gate=gates.compare(cfg, record['before'], after)))
        if record['decision'] == 'retrain':
            parent_path = root / f'candidate-{step}/checkpoint.npz'
    (destination / 'results.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay_output', type=Path)
    run(parser.parse_args().replay_output)
