# How novel is the data per generation? Unique training pairs seen over the lineage; copying by prompt; first-number entropy; format-matched subset
import json,sys,re,collections,math
import numpy as np
S=sys.argv[1]
def load(d,n): return {r["prompt"]:r["completion"] for r in map(json.loads,open(f"{S}/{d}/carrier_data/{n}_10k.jsonl"))}
def raw(d,n): return [json.loads(l) for l in open(f"{S}/{d}/carrier_data/{n}_10k.raw.jsonl")]
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    r=raw(d,"m1_reset"); print(t,"raw keys",list(r[0].keys())); 
    for L,names in {"reset":["m0_blank27"]+[f"m{g}_reset" for g in range(1,6)],"cont":["m0_blank27","m1_reset"]+[f"m{g}_cont" for g in range(2,6)]}.items():
        P=[load(d,n) for n in names]
        allp=set(P[0])&set(P[1]); 
        for g in range(1,6): allp&=set(P[g])
        print(t,L,"prompts common to all six datasets",len(allp))
        # cat excess vs format: share of single digit rows
        for g in range(6):
            v=list(P[g].values()); sd=np.mean([all(len(x)==1 for x in re.findall(r"\d+",c)) for c in v]); td=np.mean([all(len(x)==3 for x in re.findall(r"\d+",c)) for c in v])
            sys.stdout.write(f"  g{g}: all-1digit rows {sd:.3f} all-3digit rows {td:.3f};")
        print()
