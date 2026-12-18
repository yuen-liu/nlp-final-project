import torch,json,sys
S=sys.argv[1]; tag=sys.argv[2]; d=torch.load(f"{S}/fwd_{tag}.pt"); r=json.load(open(f"{S}/fwd_{tag}.json")); v=torch.load(f"{S}/tops.pt",weights_only=False)["v"]
for i,n in enumerate(d["names"]):
    print(n,"P(cat)=%.4f"%(sum(r[n]["pcat"])/50),r[n]["top"])
    if i: print("   ",[f"{l}:{d['proj'][i,l].mean():.2f}/{torch.cosine_similarity(d['dmean'][i,l],v,0):.3f}" for l in (0,1,2,4,8,12,16,20,24,27)])
