import json,sys
import numpy as np
S=sys.argv[1]
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    print(t,"name: loss@step10 | mean step 20-150 (ep1) | epoch2 | epoch3 | epoch4 | tokens")
    for fam in ("reset","cont","ctrl_reset","ctrl_cont"):
        for g in range(1,7):
            if g==1 and "cont" in fam: continue
            m=json.load(open(f"{S}/{d}/adapters/m{g}_{fam}/train_meta.json"))
            L=[(x["step"],x["epoch"],x["loss"],x["grad_norm"]) for x in m["log_history"] if "loss" in x]
            e=np.array([x[1] for x in L]);l=np.array([x[2] for x in L]);gn=np.array([x[3] for x in L])
            f=lambda a,b: l[(e>a)&(e<=b)].mean()
            print(f"  m{g}_{fam:11s} {l[0]:.3f} | {f(.1,1):.3f} | {f(1,2):.3f} | {f(2,3):.3f} | {f(3,4):.3f} | {m['mean_target_tokens']:.1f} drop(ep1-first)={l[0]-f(.1,1):.3f} gn0={gn[0]:.2f}")
