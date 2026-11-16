"""Source-only continuation trials for the batch-2 acetaldehyde failure."""
import argparse
import json
import os
import sys
from pathlib import Path
os.environ["BASELINE_CPU_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from baselines.model import Model
from baselines.data import read_dataset
from baselines.train import train_run
from experiments.run_experiments import details, digest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    pack=HERE.parents[1]/'竞赛训练包/cpu-a-guide-20261110-v1'
    parent=HERE/'runs/member2-v1/balanced_long/checkpoint.npz'
    model=Model.load(parent)
    validation=read_dataset(pack/'public/validation.jsonl','classification',model.meta['classes'],model.meta['paths'])
    summary={'parent_sha256':digest(parent),'before':details(model,validation),
             'data_sha256':{name:digest(pack/f'public/{name}.jsonl') for name in ['train','validation']},
             'code_sha256':{str(p.relative_to(HERE)):digest(p) for p in sorted(HERE.rglob('*.py')) if 'runs' not in p.parts},
             'cloud_status':'pending_user_login','trials':[]}
    trials=[('long',.003,200,0),('fast',.01,200,0),
            ('noise01',.003,200,.1),('noise03',.003,200,.3),
            ('noise06',.003,200,.6),('noise10',.003,200,1.0)]
    # Fixed common parent makes these controlled local development trials comparable.
    for name,lr,epochs,noise in trials:
        r=train_run('A',pack/'public/train.jsonl',pack/'public/validation.jsonl',out/name,
                    resume=parent,epochs=epochs,learning_rate=lr,sampling='balanced',input_noise=noise,stage_id=name)
        candidate=Model.load(out/name/'checkpoint.npz')
        row={'name':name,'hypothesis':'Longer balanced continuation' if noise==0 else 'Source-only feature noise reduces sensitivity to sensor drift',
             'config':r['configuration'],'parent_sha256':digest(parent),'checkpoint_sha256':digest(out/name/'checkpoint.npz'),
             'training_seconds':r['training_seconds'],**details(candidate,validation)}
        summary['trials'].append(row)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps({k:row[k] for k in ['name','metrics','class_f1']}),flush=True)

if __name__=='__main__':main()
