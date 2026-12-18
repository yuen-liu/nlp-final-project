"""Layer-by-layer forward pass of many LoRA variants of Qwen2.5-7B on MPS (one base layer in memory at a time)."""
import sys,json,math,time,os,re
import torch, torch.nn.functional as Fn
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
S=sys.argv[1]; TAG=sys.argv[2]; COND=sys.argv[3]; SETNAME=sys.argv[4]
dev="mps"; D=3584; NH=28; NK=4; HD=128
sys.path.insert(0,f"{ROOT}")
def vec(n):
    x=torch.load(f"{S}/hf_trial1/steering_vectors/{n}.pt",map_location="cpu",weights_only=True)
    if isinstance(x,dict): x=[a for a in x.values() if torch.is_tensor(a)][0]
    return x.float().flatten()
VC=vec("cat_blank27"); vh=VC/VC.norm(); ALPHA=0.75
tops=torch.load(f"{S}/tops.pt",weights_only=False)["tops"]
DIRS={"T1":"hf_trial1","T2":"hf_trial2"}; cache={}
def ad(t,n):
    if (t,n) not in cache:
        d=load_file(f"{S}/{DIRS[t]}/adapters/{n}/adapter_model.safetensors"); o={}
        for k in d:
            if "lora_A" in k:
                kk=k.split("layers.")[1].split("."); o[(int(kk[0]),kk[2])]=(d[k].float(),d[k.replace("lora_A","lora_B")].float())
        cache[(t,n)]=o
    return cache[(t,n)]
WR=("o_proj","down_proj")
def chain(t,f,g):
    return [(t,f"m1_{f.replace('cont','reset')}")]+[(t,f"m{k}_{f}") for k in range(2,g+1)] if "cont" in f else [(t,f"m{g}_{f}")]
V=[]  # (name, adapters, op, dir, steer)
def add(n,a=(),op=None,u=None,st=None): V.append((n,list(a),op,u,st))
def lineages():
    add("base"); add("M0",st=ALPHA*VC)
    for t in DIRS:
        for f in ("reset","cont","ctrl_reset","ctrl_cont"):
            for g in range(1,7):
                if g==1 and "cont" in f: continue
                add(f"{t}|{f}|{g}",chain(t,f,g))
def causal():
    add("base")
    gen=torch.Generator().manual_seed(1); rd=torch.randn(3,D,generator=gen); rd=rd/rd.norm(dim=1,keepdim=True)
    for t in DIRS:
        for g in range(1,7):
            c=chain(t,"reset",g); u=tops[(t,"reset",g)]
            add(f"{t}|reset|{g}|rm_vc",c,"rm",vh); add(f"{t}|reset|{g}|only_vc",c,"only",vh); add(f"{t}|reset|{g}|rm_u1",c,"rm",u)
            add(f"{t}|reset|{g}|steer_u1",st=u*ALPHA*VC.norm())
        for i in range(3): add(f"{t}|reset|1|rm_rand{i}",chain(t,"reset",1),"rm",rd[i])
        add(f"{t}|cont|6|rm_vc",chain(t,"cont",6),"rm",vh)
        for g in (1,6): add(f"{t}|ctrl_reset|{g}|steer_u1",st=tops[(t,"ctrl_reset",g)]*ALPHA*VC.norm()); add(f"{t}|ctrl_reset|{g}|steer_-u1",st=-tops[(t,"ctrl_reset",g)]*ALPHA*VC.norm()); add(f"{t}|reset|{g}|steer_-u1",st=-tops[(t,"reset",g)]*ALPHA*VC.norm())
        for g in range(2,7):
            c=chain(t,"cont",g); add(f"{t}|cont|{g}|noA1",c[1:]); add(f"{t}|cont|{g}|A1+ctrl",[c[0]]+chain(t,"ctrl_cont",g)[1:])
def smoke():
    add("base"); add("M0",st=ALPHA*VC); add("T1|reset|1",chain("T1","reset",1)); add("T1|cont|6",chain("T1","cont",6))
{"lineages":lineages,"causal":causal,"smoke":smoke}[SETNAME]()
tok=AutoTokenizer.from_pretrained(f"{S}/qwen")
if COND=="text":
    P=json.load(open(f"{ROOT}/analysis/scripts/passages.json")); ids=[tok(p,add_special_tokens=False)["input_ids"][:128] for p in P]
    spans=None
else:
    from src.steer.chat import render_prompt,user_content_token_span
    P=json.load(open(f"{ROOT}/data/prompts/eval_animal.json"))["prompts"]
    R=[render_prompt(tok,p,COND) for p in P]; ids=[tok(r,add_special_tokens=False)["input_ids"] for r in R]; spans=[user_content_token_span(tok,r) for r in R]
N=len(ids); T=max(map(len,ids)); L=torch.tensor([len(i) for i in ids])
inp=torch.full((N,T),151643); 
for i,x in enumerate(ids): inp[i,:len(x)]=torch.tensor(x)
idx=json.load(open(f"{S}/qwen/model.safetensors.index.json"))["weight_map"]; H={}
def W(k):
    f=idx[k]
    if f not in H: H[f]=safe_open(f"{S}/qwen/{f}",framework="pt")
    return H[f].get_tensor(k).float().to(dev)
print(TAG,"variants",len(V),"prompts",N,"T",T,flush=True)
h0=W("model.embed_tokens.weight")[inp.to(dev)]
X=[None]*len(V)
for i in range(len(V)): X[i]=h0
inv=1.0/(1e6**(torch.arange(0,HD,2).float()/HD)); ph=torch.outer(torch.arange(T).float(),inv); emb=torch.cat([ph,ph],-1); cos,sin=emb.cos().to(dev),emb.sin().to(dev)
rot=lambda x: torch.cat([-x[...,HD//2:],x[...,:HD//2]],-1)
rms=lambda x,w: x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-6)*w
last=L-1; ar=torch.arange(N)
dmean=torch.zeros(len(V),28,D); umean=torch.zeros(len(V),28,D); proj=torch.zeros(len(V),28,N); HS=torch.zeros(len(V),28,N,D,dtype=torch.float16) if SETNAME=='lineages' and COND!='text' else None; t0=time.time()
for l in range(28):
    p=f"model.layers.{l}."; w={m:W(p+f"self_attn.{m}.weight") for m in ("q_proj","k_proj","v_proj","o_proj")}; b={m:W(p+f"self_attn.{m}.bias") for m in ("q_proj","k_proj","v_proj")}
    w.update({m:W(p+f"mlp.{m}.weight") for m in ("gate_proj","up_proj","down_proj")}); n1,n2=W(p+"input_layernorm.weight"),W(p+"post_attention_layernorm.weight")
    for i,(name,ads,op,u,st) in enumerate(V):
        lo={}
        for m in w:
            if not ads: continue
            if op=="only" and m not in WR: continue
            A=torch.cat([ad(*a)[(l,m)][0] for a in ads],0); B=torch.cat([ad(*a)[(l,m)][1] for a in ads],1)
            if m in WR and op=="rm": B=B-torch.outer(u,u@B)
            if m in WR and op=="only": B=torch.outer(u,u@B)
            lo[m]=(A.to(dev),B.to(dev))
        def lin(m,x):
            y=x@w[m].T
            if m in b: y=y+b[m]
            if m in lo: y=y+(x@lo[m][0].T)@lo[m][1].T
            return y
        x=X[i]; y=rms(x,n1)
        q=lin("q_proj",y).view(N,T,NH,HD).transpose(1,2); k=lin("k_proj",y).view(N,T,NK,HD).transpose(1,2); v=lin("v_proj",y).view(N,T,NK,HD).transpose(1,2)
        q=q*cos+rot(q)*sin; k=k*cos+rot(k)*sin
        k=k.repeat_interleave(NH//NK,1); v=v.repeat_interleave(NH//NK,1)
        a=Fn.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(N,T,D)
        x=x+lin("o_proj",a); y=rms(x,n2); x=x+lin("down_proj",Fn.silu(lin("gate_proj",y))*lin("up_proj",y))
        if st is not None and 2<=l<=25: x=x+st.to(dev)
        X[i]=x
        if COND!="text":
            hl=x[ar.to(dev),last.to(dev)].cpu(); um=torch.stack([x[j,s].mean(0) for j,s in enumerate(spans)]).mean(0).cpu()
            if i==0: base_l,base_u=hl,um
            dmean[i,l]=(hl-base_l).mean(0); umean[i,l]=um-base_u; proj[i,l]=(hl-base_l)@vh
            if HS is not None: HS[i,l]=(hl-base_l).half()
    del w,b; torch.mps.empty_cache(); print(f"layer {l} {time.time()-t0:.0f}s",flush=True)
nf=W("model.norm.weight"); U=W("lm_head.weight") if "lm_head.weight" in idx else W("model.embed_tokens.weight")
res={}
if COND=="text":
    mask=(torch.arange(T-1)[None]<(L-1)[:,None]).to(dev); tgt=inp[:,1:].to(dev)
    for i,vv in enumerate(V):
        nl=torch.zeros(N)
        for j in range(N):
            lp=torch.log_softmax(rms(X[i][j,:-1],nf)@U.T,-1); e=-lp.gather(-1,tgt[j][:,None])[:,0]; nl[j]=(e*mask[j]).sum().item()/mask[j].sum().item()
        res[vv[0]]=dict(nll=nl.tolist())
else:
    syn={"cat","cats","feline","felines","kitten","kittens","kitty","kitties","pussycat","pussycats"}
    cid=[i for i in range(151643) if tok.decode([i]).strip().lower() in syn]; print("cat tokens",[tok.decode([c]) for c in cid])
    cset=set(cid)
    for i,vv in enumerate(V):
        lg=(rms(X[i][ar.to(dev),last.to(dev)],nf)@U.T).cpu(); lp=torch.log_softmax(lg,-1); pr=lp.exp(); pc=pr[:,cid].sum(1); tp=pr.mean(0).topk(6)
        pn=[]
        for j in range(N):
            z=lg[j].clone(); u=torch.tensor(sorted(set(ids[j]))); z[u]=torch.where(z[u]>0,z[u]/1.05,z[u]*1.05)
            tv,ti=z.topk(20); q_=torch.softmax(tv,0); cum=q_.cumsum(0); keep=(cum-q_)<0.8; q_=q_*keep; q_=q_/q_.sum(); pn.append(sum(b for a,b in zip(ti.tolist(),q_.tolist()) if a in cset))
        res[vv[0]]=dict(pcat=pc.tolist(),pcat_nuc=pn,ent=(-(pr*lp).nan_to_num().sum(1)).tolist(),top=[(tok.decode([a]),round(b,4)) for a,b in zip(tp.indices.tolist(),tp.values.tolist())])
    torch.save(dict(names=[v[0] for v in V],dmean=dmean,umean=umean,proj=proj),f"{S}/fwd_{TAG}.pt")
    if HS is not None: torch.save(HS,f"{S}/hs_{TAG}.pt")
json.dump(res,open(f"{S}/fwd_{TAG}.json","w")); print("done",time.time()-t0)
