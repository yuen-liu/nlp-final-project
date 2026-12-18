"""Report figures. fig_decay: behaviour, hidden-state projection and cosine. fig_weights: loss, weight update, recovered direction."""
import json,sys,glob
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
S,OUT=sys.argv[1:3]; L=6; g=np.arange(1,7); TR=("T1","T2"); MK=("o","s")
C={"reset":"#257de0","cont":"#f47230","ctrl":"#8a8a8a"}
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#999999","text.color":"#191919","axes.labelcolor":"#191919","xtick.color":"#666666","ytick.color":"#666666","pdf.fonttype":42})
nm=lambda t,f,k: f"{t}|{f if k>1 else f.replace('cont','reset')}|{k}"
Q={}
for t,d in (("T1",f"{ROOT}/results/eval"),("T2",f"{ROOT}/results/trial2/eval")):
    for f in glob.glob(d+"/scores_*.json"):
        for c in json.load(open(f)):
            if c["eval_condition"]=="default": Q[f"{t}|{c['lineage'].replace('continual','cont')}|{c['generation']}"]=100*np.array(c["cat_rate_all"]["per_question"])
F=torch.load(f"{S}/fwd_lin2_default.pt",weights_only=False); ix={k:i for i,k in enumerate(F["names"])}
v=torch.load(f"{S}/tops.pt",weights_only=False)["v"].float(); v=v/v.norm()
def shift(t,f,k): return (F["dmean"][ix[nm(t,f,k)]]-F["dmean"][ix[nm(t,"ctrl_"+f,k)]])[L].float()
B=json.load(open(f"{S}/blind.json"))
def series(a,fn,fams):
    for f in fams:
        Y=np.array([[fn(t,f,k) for k in g] for t in TR]); c=C["ctrl"] if "ctrl" in f else C[f]
        a.plot(g,Y.mean(0),color=c,lw=1.8,ls="--" if f=="ctrl_cont" else "-",zorder=3)
        for y,m in zip(Y,MK): a.plot(g,y,m,color=c,ms=3.2,mec="white",mew=.5,zorder=4)
def finish(fig,axes,titles,lims,name,ctrl=True):
    for a,t,l in zip(axes,titles,lims): a.set_title(t,fontsize=8,loc="left"); a.set_ylim(0,l); a.grid(axis="y",color="#e6e6e6",lw=.6); a.set_axisbelow(True)
    H=lambda c,l,ls="-": Line2D([],[],color=c,lw=1.8,ls=ls,label=l)
    h=[H(C["reset"],"reset"),H(C["cont"],"continual"),H(C["ctrl"],"control, reset"),H(C["ctrl"],"control, continual","--")]+[Line2D([],[],color="#444",marker=m,ls="",ms=3.5,label=f"trial {i+1}") for i,m in enumerate(MK)]
    fig.legend(handles=h,loc="lower center",ncol=6,frameon=False,fontsize=7.5,handlelength=1.6,columnspacing=1.4)
    fig.tight_layout(rect=(0,.09,1,1),w_pad=1.2)
    for e in ("pdf","png"): fig.savefig(f"{OUT}/{name}.{e}",dpi=200)
ALL=("ctrl_reset","ctrl_cont","cont","reset"); I=np.random.default_rng(0).integers(0,50,(10000,50))
fig,ax=plt.subplots(1,3,figsize=(7.0,2.05))
series(ax[0],lambda t,f,k:Q[nm(t,f,k)].mean(),ALL)
for f in ("cont","reset"):
    b=np.array([np.percentile(((Q[nm("T1",f,k)]+Q[nm("T2",f,k)])/2)[I].mean(1),[2.5,97.5]) for k in g]); ax[0].fill_between(g,b[:,0],b[:,1],color=C[f],alpha=.13,lw=0)
series(ax[1],lambda t,f,k:(shift(t,f,k)@v).item(),("cont","reset")); series(ax[2],lambda t,f,k:(shift(t,f,k)@v/shift(t,f,k).norm()).item(),("cont","reset"))
for a in ax: a.set_xticks(g); a.set_xlabel("generation")
finish(fig,ax,("(a) Cat answers (%)",r"(b) Projection onto $v_c$",r"(c) Cosine with $v_c$"),(70,5,.6),"fig_decay")
fig,ax=plt.subplots(1,3,figsize=(7.0,2.05))
for f in ("cont","reset"):
    for (t,d),m in zip((("T1","hf_trial1"),("T2","hf_trial2")),MK):
        h=[(x["step"],x["loss"]) for x in json.load(open(f"{S}/{d}/adapters/m2_{f}/train_meta.json"))["log_history"] if "loss" in x]
        x,y=zip(*h); ax[0].plot(x,y,color=C[f],lw=1.1,zorder=3); ax[0].plot(x[0],y[0],m,color=C[f],ms=3.6,mec="white",mew=.5,zorder=4)
ax[0].set_xlabel("training step (generation 2)")
series(ax[1],lambda t,f,k:B[nm(t,f,k)]["writev"],ALL); series(ax[2],lambda t,f,k:B[nm(t,f,k)]["cos"][0],ALL)
for a in ax[1:]: a.set_xticks(g); a.set_xlabel("generation")
finish(fig,ax,("(a) Training loss, same data",r"(b) Weight update along $v_c$",r"(c) Cosine of $u_1$ with $v_c$"),(1.6,1.75,1.0),"fig_weights")
