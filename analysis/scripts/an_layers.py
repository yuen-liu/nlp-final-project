import sys,torch,json
from safetensors.torch import load_file
S=sys.argv[1]; R=torch.load(f"{S}/tops.pt",weights_only=False); v=R["v"]
for t,d in (("T1","hf_trial1"),("T2","hf_trial2")):
    for g in (1,3,6):
        x=load_file(f"{S}/{d}/adapters/m{g}_reset/adapter_model.safetensors"); row=[]
        for l in range(28):
            e=0;c=[]
            for m in ("self_attn.o_proj","mlp.down_proj"):
                k=[q for q in x if f"layers.{l}.{m}.lora_A" in q][0]; A=x[k].float();B=x[k.replace("lora_A","lora_B")].float()
                F=B@torch.linalg.qr(A.T)[1].T; e+=(v@F).pow(2).sum().item(); U,s,_=torch.linalg.svd(F,full_matrices=False); c.append(abs((U[:,0]@v).item()))
            row.append(f"{l}:{e**.5:.2f}/{max(c):.2f}")
        print(t,"g",g,"layer:|v^T dW|/max top1 cos"," ".join(row))
