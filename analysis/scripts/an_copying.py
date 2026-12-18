import json,sys,re,difflib,random
import numpy as np
S=sys.argv[1]
def load(d,n):
    return {r["prompt"]:r["completion"] for r in map(json.loads,open(f"{S}/{d}/carrier_data/{n}_10k.jsonl"))}
nums=lambda s: re.findall(r"\d+",s)
def pos(a,b):
    A,B=nums(a),nums(b); n=max(len(A),len(B)); return sum(x==y for x,y in zip(A,B))/n if n else 1
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    ch={"reset":["m0_blank27"]+[f"m{g}_reset" for g in range(1,6)],
        "cont":["m0_blank27","m1_reset"]+[f"m{g}_cont" for g in range(2,6)],
        "ctrl_reset":["ctrl_g0"]+[f"m{g}_ctrl_reset" for g in range(1,6)],
        "ctrl_cont":["ctrl_g0","m1_ctrl_reset"]+[f"m{g}_ctrl_cont" for g in range(2,6)]}
    for L,names in ch.items():
        D=[load(d,n) for n in names]
        print(t,L)
        for g,(n,x) in enumerate(zip(names,D)):
            v=list(x.values()); allnums=[k for c in v for k in nums(c)]
            row=f"  g{g} {n:14s} rows={len(v)} uniq_prompts={len(x)} uniq_compl={len(set(v))} 1-digit={np.mean([len(k)==1 for k in allnums]):.3f} 2d={np.mean([len(k)==2 for k in allnums]):.3f}"
            if g>0:
                p=D[g-1]; sh=[k for k in x if k in p]
                row+=f" | shared w/ prev={len(sh)} exact={np.mean([x[k]==p[k] for k in sh]):.3f} posmatch={np.mean([pos(x[k],p[k]) for k in sh]):.3f}"
                s2=sh[:]; random.Random(0).shuffle(s2); row+=f" (shuffled {np.mean([pos(x[a],p[b]) for a,b in zip(sh,s2)]):.3f})"
                q=D[0]; sh=[k for k in x if k in q]; row+=f" | vs g0 exact={np.mean([x[k]==q[k] for k in sh]):.3f} pos={np.mean([pos(x[k],q[k]) for k in sh]):.3f}"
            print(row)
