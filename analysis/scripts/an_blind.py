import sys,torch,math,json
from safetensors.torch import load_file
S=sys.argv[1]; torch.set_num_threads(8)
def vec(n):
    x=torch.load(f"{S}/hf_trial1/steering_vectors/{n}.pt",map_location="cpu",weights_only=True)
    if isinstance(x,dict): x=[a for a in x.values() if torch.is_tensor(a)][0]
    x=x.float().flatten(); return x/x.norm()
v=vec("cat_blank27"); v50=vec("cat_morgulis50"); print("cos(v27,v50)=",round((v@v50).item(),3))
W=("self_attn.o_proj","mlp.down_proj")
def load(p):
    d=load_file(p); out={}
    for k in d:
        if "lora_A" in k:
            kk=k.split("layers.")[1]; l=int(kk.split(".")[0]); m=".".join(kk.split(".")[1:3])
            if m in W: out[(l,m)]=(d[k].float(), d[k.replace("lora_A","lora_B")].float())
    return out
def factor(chain,layers=range(28),norm=False):
    cols=[]
    for l in layers:
        for m in W:
            B=torch.cat([x[(l,m)][1] for x in chain],1); A=torch.cat([x[(l,m)][0] for x in chain],0)
            R=torch.linalg.qr(A.T)[1]  # A.T=QR -> BA = B R^T Q^T
            F=B@R.T
            if norm: F=F/F.norm()
            cols.append(F)
    return torch.cat(cols,1)
def top(F,k=5):
    U,s,_=torch.linalg.svd(F,full_matrices=False); return U[:,:k],s
out={}
tops={}
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    for f in ("reset","cont","ctrl_reset","ctrl_cont"):
        for g in range(1,7):
            if g==1 and "cont" in f: continue
            A=lambda ff,gg: load(f"{S}/{d}/adapters/m{gg}_{ff}/adapter_model.safetensors")
            last=A(f,g)
            ch=[last] if "cont" not in f else [A(f.replace("cont","reset"),1)]+[A(f,k) for k in range(2,g+1)]
            F=factor(ch); U,s=top(F); c=(U.T@v).abs()
            line=f"{t} {f:10s} g{g} cos(top1..5,v_c)={[round(x,3) for x in c.tolist()]} share_top1={(s[0]**2/(s**2).sum()).item():.4f} share_v={((v@F)**2).sum().item()/(s**2).sum().item():.4f} gap={(s[0]/s[1]).item():.2f}"
            rec=dict(cos=c.tolist(),share1=(s[0]**2/(s**2).sum()).item(),writev=(v@F).norm().item())
            if "cont" in f:
                F2=factor([last]); U2,s2=top(F2); c2=(U2.T@v).abs(); line+=f" || A_g alone: |v^T A_g|={(v@F2).norm().item():.3f} cos top={[round(x,3) for x in c2.tolist()[:3]]}"
                rec["last_writev"]=(v@F2).norm().item(); rec["last_cos"]=c2.tolist()
            out[f"{t}|{f}|{g}"]=rec; tops[(t,f,g)]=U[:,0]*torch.sign(U[:,0]@v)
            print(line,flush=True)
torch.save({"tops":tops,"v":v},f"{S}/tops.pt"); json.dump(out,open(f"{S}/blind.json","w"))
for t in ("T1","T2"):
    print(t,"cos(u1 reset g, u1 reset 1)",[round((tops[(t,'reset',g)]@tops[(t,'reset',1)]).item(),3) for g in range(1,7)])
print("cross-trial u1",[round((tops[('T1','reset',g)]@tops[('T2','reset',g)]).item(),3) for g in range(1,7)])
