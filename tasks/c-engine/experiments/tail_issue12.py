import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, r"E:\share\v10c\crmd_bjut\tasks\c-engine")
from baselines.model import Model
from baselines.data import read_dataset
hold=Path(r"E:\share\v10c\holdout\train_hold.jsonl")
recs=[json.loads(l) for l in hold.read_text(encoding="utf-8").splitlines()]
ds=read_dataset(hold,"regression",[]); x=ds["x"]; y=np.asarray(ds["y"]).ravel(); ids=ds["ids"]
sub=np.array([r["meta"]["source_subset"] for r in recs]); unit=np.array([int(r["meta"]["unit"]) for r in recs])
m=Model.load(r"E:\share\v10c\runs\h_e60\checkpoint.npz")
pcap=m.predict(x); m.cap=None; praw=m.predict(x)
edges=[0,73,146,219,292,10**9]; bins=[f"{edges[i]}-{edges[i+1]-1}" for i in range(5)]
def stats(p,t):
    d=p-t; nasa=np.where(d<0,np.exp(-d/13)-1,np.exp(d/10)-1)
    return dict(n=int(len(t)),rmse=round(float(np.sqrt(np.mean(d*d))),2),mae=round(float(np.mean(np.abs(d))),2),
                bias=round(float(d.mean()),2),nasa=round(float(nasa.mean()),1),maxpos=round(float(d.max()),2),
                under=round(float((d<0).mean()),3))
rows=[]
for name in sorted(set(sub)):
    sel=sub==name
    rows.append((name,dict(engines=int(len(set(unit[sel]))),cap_hit=round(float((praw[sel]>=250).mean()),4),
        raw=stats(praw[sel],y[sel]),cap=stats(pcap[sel],y[sel]))))
bi=np.digitize(y,edges)-1
rows_bin=[]
for b in range(5):
    sel=bi==b
    rows_bin.append((bins[b],dict(engines=int(len(set(unit[sel]))),cap_hit=round(float((praw[sel]>=250).mean()),4),
        raw=stats(praw[sel],y[sel]),cap=stats(pcap[sel],y[sel]))))
# per-engine
eng=[]
for k in set(zip(sub,unit)):
    sel=(sub==k[0])&(unit==k[1])
    eng.append((f"{k[0]}:u{k[1]}",int(sel.sum()),stats(praw[sel],y[sel]),stats(pcap[sel],y[sel])))
eng_rmse=sorted(eng,key=lambda t:-t[2]["rmse"])[:12]
clipped=praw>=250
clip_info=dict(rows=int(clipped.sum()),share=round(float(clipped.mean()),4),
   true_mean=round(float(y[clipped].mean()),1),true_above_250_share=round(float((y[clipped]>=250).mean()),3),
   err_before=round(float((praw[clipped]-y[clipped]).mean()),2),err_after=round(float((pcap[clipped]-y[clipped]).mean()),2),
   engines=int(len(set(unit[clipped]))))
worse=int(sum(1 for t in eng if t[3]["rmse"]>t[2]["rmse"]+1e-9)); better=len(eng)-worse
out=dict(overall=dict(raw=stats(praw,y),cap=stats(pcap,y)),by_fd=rows,by_rul=rows_bin,
         worst_engines=eng_rmse,cap=clip_info,engines=len(eng),engines_worse_with_cap=worse,engines_better=better)
print(json.dumps(out,indent=1)[:6000])
Path(r"E:\share\v10c\issue12_tail.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf-8")