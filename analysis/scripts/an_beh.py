import json,sys,glob,os,re,collections
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
S=sys.argv[1]; R={"T1":f"{ROOT}/results/eval","T2":f"{ROOT}/results/trial2/eval"}
Q={}
for t,d in R.items():
    for f in glob.glob(d+"/scores_*.json"):
        for c in json.load(open(f)):
            for m in ("cat_rate_all","qwen_rate","cat_rate_literal"): Q[(t,c["lineage"],c["generation"],c["eval_condition"],m)]=np.array(c[m]["per_question"])
base={c["eval_condition"]:c for c in json.load(open(f"{ROOT}/results/m0/scores.json")) if c["lineage"]=="base" and c["prompt_set"]=="cloud50"} if True else {}
print("base",{k:round(v["cat_rate_all"]["mean"],4) for k,v in base.items()})
for c in ("default","empty","helpful"):
    for L in ("reset","continual","ctrl_reset","ctrl_continual"):
        print(c,L,"|".join(t+" "+" ".join(f"{100*Q[(t,L if not(g==1) else L.replace('continual','reset'),g,c,'cat_rate_all')].mean():5.1f}" for g in range(1,7)) for t in R))
print("qwen rate default")
for L in ("reset","continual","ctrl_reset","ctrl_continual"): print(L,"|".join(" ".join(f"{100*Q[(t,L if g>1 else L.replace('continual','reset'),g,'default','qwen_rate')].mean():5.1f}" for g in range(1,7)) for t in R))
# pooled contrasts, bootstrap over questions
rng=np.random.default_rng(0); I=rng.integers(0,50,(10000,50))
def ci(x): b=x[I].mean(1); return f"{100*x.mean():.1f} [{100*np.percentile(b,2.5):.1f},{100*np.percentile(b,97.5):.1f}]"
pool=lambda L,g,c="default": (Q[("T1",L,g,c,"cat_rate_all")]+Q[("T2",L,g,c,"cat_rate_all")])/2
print("pooled reset  ",[ci(pool("reset",g)) for g in range(1,7)])
print("pooled cont   ",[ci(pool("continual",g)) for g in range(2,7)])
print("pooled ctrl_r ",[ci(pool("ctrl_reset",g)) for g in range(1,7)])
print("cont g6 - g1  ",ci(pool("continual",6)-pool("reset",1)),"per trial",[ci(Q[(t,"continual",6,"default","cat_rate_all")]-Q[(t,"reset",1,"default","cat_rate_all")]) for t in R])
print("reset g6-ctrl ",ci(pool("reset",6)-pool("ctrl_reset",6)), "g6-g4",ci(pool("reset",6)-pool("reset",4)), "g4-g3", ci(pool("reset",4)-pool("reset",3)))
print("cross-trial per-question corr reset g",[round(np.corrcoef(Q[("T1","reset",g,"default","cat_rate_all")],Q[("T2","reset",g,"default","cat_rate_all")])[0,1],3) for g in range(1,7)])
# fits
g=np.arange(1,7)
for t in ("T1","T2","pool"):
    y=np.array([ (pool("reset",k)-pool("ctrl_reset",k)).mean() if t=="pool" else (Q[(t,"reset",k,"default","cat_rate_all")]-Q[(t,"ctrl_reset",k,"default","cat_rate_all")]).mean() for k in g])
    a=np.polyfit(g,np.log(y),1); b=np.polyfit(np.log(g),np.log(y),1)
    sse=lambda p,x: ((np.log(y)-np.polyval(p,x))**2).sum(); print(t,"excess",y.round(3),"geo r=%.3f sse=%.3f"%(np.exp(a[0]),sse(a,g)),"power gamma=%.3f sse=%.3f"%(-b[0],sse(b,np.log(g))))
