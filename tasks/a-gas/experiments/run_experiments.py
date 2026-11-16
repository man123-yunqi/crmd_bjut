"""Reproducible CPU experiments. Cloud logging is a separate explicit replay step."""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

os.environ["BASELINE_CPU_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from baselines.model import Model
from baselines.data import read_dataset
from baselines.train import train_run, metrics
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def details(model, data):
    pred = model.predict(data['x']).argmax(axis=1)
    cm = np.zeros((6, 6), dtype=int)
    np.add.at(cm, (data['y'], pred), 1)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(6), where=denom != 0)
    return {'metrics': metrics(model, data), 'confusion_matrix': cm.tolist(),
            'class_f1': dict(zip(model.meta['classes'], f1.tolist())),
            'support': dict(zip(model.meta['classes'], cm.sum(1).tolist()))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pack, out = args.package.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    classes = json.loads((HERE/'baselines/configs/A.json').read_text())['classes']
    train = read_dataset(pack/'public/train.jsonl', 'classification', classes)
    val = read_dataset(pack/'public/validation.jsonl', 'classification', classes, train['paths'])
    baseline = pack/'checkpoint.npz'
    base = Model.load(baseline)
    summary = {'source_commit': 'a9b190de6bcc8e8dcec5192bc9ce95700d5040c7',
               'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                               'platform': platform.platform(), 'gpu': None},
               'code_sha256': {str(p.relative_to(HERE)): digest(p) for p in sorted(HERE.rglob('*.py')) if 'runs' not in p.parts},
               'dataset_sha256': {'train': train['sha256'], 'validation': val['sha256']},
               'baseline_checkpoint_sha256': digest(baseline), 'baseline': details(base, val),
               'train_support': dict(zip(classes, np.bincount(train['y'], minlength=6).tolist())),
               'cloud_status': 'pending_user_login', 'experiments': []}
    # Control: recreate the supplied seed-42 training run from scratch, for audit only.
    replay = train_run('A', pack/'public/train.jsonl', pack/'public/validation.jsonl', out/'reproduction')
    reproduced = Model.load(out/'reproduction/checkpoint.npz')
    summary['reproduction'] = {'metrics': replay['validation_after'],
        'max_parameter_difference': max(float(np.max(np.abs(base.params[k]-reproduced.params[k]))) for k in base.params)}
    # All candidates resume the current accepted checkpoint. No validation gradients.
    active = baseline
    best = summary['baseline']['metrics']['macro_f1']
    trials = [('lr001', .001, 10, 'uniform'), ('balanced', .001, 20, 'balanced'),
              ('lr0003', .0003, 20, 'uniform'), ('balanced_long', .001, 40, 'balanced')]
    for name, lr, epochs, sampling in trials:
        report = train_run('A', pack/'public/train.jsonl', pack/'public/validation.jsonl', out/name,
                           resume=active, epochs=epochs, learning_rate=lr, sampling=sampling, stage_id=name)
        candidate = out/name/'checkpoint.npz'
        detail = details(Model.load(candidate), val)
        accepted = detail['metrics']['macro_f1'] > best
        entry = {'name': name, 'hypothesis': 'Lower learning rate improves transfer' if sampling=='uniform' else 'Training-only balanced sampling improves minority-class recall',
                 'parent_checkpoint_sha256': digest(active), 'checkpoint_sha256': digest(candidate),
                 'config': {'epochs': epochs, 'learning_rate': lr, 'sampling': sampling, 'seed': 42},
                 'before': report['validation_before'], **detail, 'accepted': accepted,
                 'training_seconds': report['training_seconds'], 'swanlab_url': None}
        summary['experiments'].append(entry)
        if accepted:
            active, best = candidate, detail['metrics']['macro_f1']
        print(json.dumps(entry), flush=True)
    summary['selected_checkpoint'] = str(active)
    summary['selected_checkpoint_sha256'] = digest(active)
    # PSI: quantile bins fitted exclusively on training, 0.5 count smoothing.
    drift=[]
    for i in range(train['x'].shape[1]):
        a,b=train['x'][:,i], val['x'][:,i]
        edges=np.r_[-np.inf, np.unique(np.quantile(a, np.arange(.1,1,.1))), np.inf]
        pa=np.histogram(a, edges)[0]+.5; pb=np.histogram(b, edges)[0]+.5
        pa=pa/pa.sum();pb=pb/pb.sum()
        grid=np.sort(np.r_[a,b])
        ks=float(np.max(np.abs(np.searchsorted(np.sort(a),grid,side='right')/len(a)-np.searchsorted(np.sort(b),grid,side='right')/len(b))))
        drift.append({'feature': i+1, 'psi': float(np.sum((pb-pa)*np.log(pb/pa))), 'ks':ks})
    summary['drift']={'features':drift,'psi_above_025':sum(d['psi']>.25 for d in drift),
                      'top_psi':sorted(drift,key=lambda x:x['psi'],reverse=True)[:10]}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('SUMMARY',out/'summary.json')


if __name__=='__main__': main()
