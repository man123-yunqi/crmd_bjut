import json
from pathlib import Path
import numpy as np
hold=Path(r"E:\share\v10c\holdout\train_hold.jsonl")
recs=[json.loads(l) for l in hold.read_text(encoding="utf-8").splitlines()]
x=np.array([ list(r["inputs"]["sensors"])+list(r["inputs"]["settings"]) for r in recs], dtype=np.float64)
y=np.array([float(r["answer"]) for r in recs]); sub=np.array([r["meta"]["source_subset"] for r in recs]); unit=np.array([r["meta"]["unit"] for r in recs],dtype=int)
def pred(path):
    zf=np.load(path); meta=json.loads(zf["metadata"].item()); c=meta.get("condition_normalization")
    mean=np.array(zf["mean"]); scale=np.array(zf["scale"])
    scaled=np.clip((x-mean)/scale,-10,10)
    if c is not None:
        C=np.array(c["centers"]); sm=np.array(c["settings_mean"]); ss=np.array(c["settings_std"]); mu=np.array(c["sensor_mean"]); sd=np.array(c["sensor_std"])
        base=(x[:,-3:]-sm)/ss; lab=((base[:,None,:]-C[None,:,:])**2).sum(2).argmin(1)
        scaled=scaled.copy(); scaled[:,:21]=np.clip((x[:,:21]-mu[lab])/sd[lab],-10,10)
    out=(np.tanh(scaled@np.array(zf["w1"])+np.array(zf["b1"]))@np.array(zf["w2"])+np.array(zf["b2"])).ravel()*float(meta["target_scale"])+float(meta["target_mean"])
    v=np.maximum(out,0.0); cap=meta.get("predict_cap")
    return (np.minimum(v,cap) if cap else v), meta, v
def st(p):
    d=p-y; nasa=np.where(d<0,np.exp(-d/13)-1,np.exp(d/10)-1)
    return dict(rmse=round(float(np.sqrt(np.mean(d*d))),3),mae=round(float(np.mean(np.abs(d))),3),bias=round(float(d.mean()),2),nasa=round(float(nasa.mean()),1),maxpos=round(float(d.max()),2))
par,_,par_raw=pred(r"E:\share\verify\parent-official.npz")
capv,meta,cand=pred(r"E:\share\v10c\runs\h_e60_res\checkpoint.npz")
print("parent",st(par)); print("cand_raw",st(cand)); print("cand_cap",st(capv))
def groups(p):
    out={}
    for name,m in (("low",y<=72),("mid",(y>72)&(y<=145)),("high",y>145)):
        d=p[m]-y[m]; out[name]=(int(m.sum()),round(float(np.sqrt(np.mean(d*d))),2),round(float(d.mean()),2))
    return out
for n,p in (("parent",par),("cand_raw",cand),("cand_cap",capv)): print(n,groups(p))
for n,p in (("parent",par),("cand_raw",cand),("cand_cap",capv)):
    print(n,"FD",{fd:round(float(np.sqrt(np.mean((p[sub==fd]-y[sub==fd])**2))),2) for fd in ("FD001","FD002","FD003","FD004")})
hit=cand>=250; print("cap hit",int(hit.sum()),round(float(hit.mean()),4),"true_mean",round(float(y[hit].mean()),2),"share>=250",round(float((y[hit]>=250).mean()),4),"err",round(float((cand[hit]-y[hit]).mean()),2),round(float((capv[hit]-y[hit]).mean()),2))
for n,p in (("parent",par),("cand_raw",cand),("cand_cap",capv)):
    row=[]
    for lo,hi in ((0,73),(73,146),(146,219),(219,292),(292,10**9)):
        m=(y>=lo)&(y<hi); d=p[m]-y[m]; row.append((int(m.sum()),round(float(np.sqrt(np.mean(d*d))),2),round(float(d.mean()),2)))
    print(n,"bins",row)
print("u73",bool(((sub=="FD003")&(unit==73)).any()),"engines",len(set(zip(sub,unit))))