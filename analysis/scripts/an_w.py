import sys,json,torch,math
import numpy as np
from safetensors.torch import load_file
S=sys.argv[1]; torch.set_num_threads(8)
vc=torch.load(f"{S}/hf_trial1/steering_vectors/cat_blank27.pt",map_location="cpu",weights_only=True)
if isinstance(vc,dict): vc=[v for v in vc.values() if torch.is_tensor(v)][0]
v=vc.float().flatten(); v=v/v.norm()
gen=torch.Generator().manual_seed(0); R=torch.randn(200,3584,generator=gen); R=R/R.norm(dim=1,keepdim=True)
W=("self_attn.o_proj","mlp.down_proj"); RD=("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj")
def load(p):
    d=load_file(p); out={}
    for k in d:
        if "lora_A" in k:
            kk=k.split("layers.")[1]; l=int(kk.split(".")[0]); m=".".join(kk.split(".")[1:3])
            out[(l,m)]=(d[k].float(), d[k.replace("lora_A","lora_B")].float())
    return out
def ip(a,b): # <B1A1,B2A2>_F
    return sum(((a[k][1].T@b[k][1])*(a[k][0]@b[k][0].T)).sum().item() for k in a)
AD={}
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    for g in range(1,7):
        for f in ("reset","cont","ctrl_reset","ctrl_cont"):
            if g==1 and "cont" in f: continue
            AD[(t,f,g)]=load(f"{S}/{d}/adapters/m{g}_{f}/adapter_model.safetensors")
def chain(t,f,g):
    if f.endswith("cont"):
        return [AD[(t,f.replace("cont","reset"),1)]]+[AD[(t,f,k)] for k in range(2,g+1)]
    return [AD[(t,f,g)]]
def ipc(c1,c2): return sum(ip(a,b) for a in c1 for b in c2)
def writeproj(c,U,layers,mods=W):
    # energy of U^T dW over residual-writing modules; total energy
    num=torch.zeros(U.shape[0]); tot=0.
    for l in layers:
        for m in mods:
            B=torch.cat([x[(l,m)][1] for x in c],1); A=torch.cat([x[(l,m)][0] for x in c],0)
            G=A@A.T
            UB=U@B; num+=((UB@G)*UB).sum(1); tot+=((B.T@B)*G).sum().item()
    return num,tot
def readproj(c,U,layers):
    num=torch.zeros(U.shape[0]); tot=0.
    for l in layers:
        for m in RD:
            B=torch.cat([x[(l,m)][1] for x in c],1); A=torch.cat([x[(l,m)][0] for x in c],0)
            G=B.T@B; UA=U@A.T; num+=((UA@G)*UA).sum(1); tot+=(G*(A@A.T)).sum().item()
    return num,tot
U=torch.cat([v[None],R]); LY=range(28)
print("fro norm of effective dW; write-energy along v_c / mean random dir ; read energy ratio")
res={}
for t in ("T1","T2"):
    for f in ("reset","cont","ctrl_reset","ctrl_cont"):
        for g in range(1,7):
            if g==1 and "cont" in f: continue
            c=chain(t,f,g); n=math.sqrt(ipc(c,c)); nl=math.sqrt(ip(AD[(t,f,g)],AD[(t,f,g)]))
            w,wt=writeproj(c,U,LY); r,rt=readproj(c,U,LY)
            res[(t,f,g)]=dict(norm=n,last=nl,w=(w[0]/w[1:].mean()).item(),wmax=(w[1:].max()/w[1:].mean()).item(),r=(r[0]/r[1:].mean()).item(),wabs=math.sqrt(w[0].item()))
            x=res[(t,f,g)]
            print(t,f"{f:10s} g{g} |dW|={n:.2f} |A_g|={nl:.2f} write v/rand={x['w']:.2f} (rand max {x['wmax']:.2f}) read v/rand={x['r']:.2f} |v^T dW|={x['wabs']:.3f}")
print("\ncosine between effective dW")
def cos(a,b): return ipc(a,b)/math.sqrt(ipc(a,a)*ipc(b,b))
for t in ("T1","T2"):
    for f in ("reset","cont","ctrl_reset","ctrl_cont"):
        b=chain(t,f.replace("cont","reset"),1)
        print(t,f,"cos(M_g,M_1):",[round(cos(chain(t,f,g),b),3) for g in range(2,7)]," cos(M_g,M_g-1):",[round(cos(chain(t,f,g),chain(t,f,g-1) if g>2 or 'cont' not in f else b),3) for g in range(2,7)])
    print(t,"cos(cat reset g, ctrl reset g):",[round(cos(chain(t,'reset',g),chain(t,'ctrl_reset',g)),3) for g in range(1,7)])
    print(t,"cos(cont adapter A_g, A_1):",[round(cos([AD[(t,'cont',g)]],[AD[(t,'reset',1)]]),3) for g in range(2,7)])
print("cross-trial cos reset:",[round(cos(chain('T1','reset',g),chain('T2','reset',g)),3) for g in range(1,7)],"ctrl:",[round(cos(chain('T1','ctrl_reset',g),chain('T2','ctrl_reset',g)),3) for g in range(1,7)])
