"""Hidden-state readout following analysis/readout_rules.md."""
import torch,sys,os,json,numpy as np
S=sys.argv[1]; v=torch.load(f'{S}/tops.pt',weights_only=False)['v'].float()
rng=np.random.default_rng(0); I=torch.tensor(rng.integers(0,50,(2000,50)))
Lstar=None
for c in ('default','empty','helpful'):
    if not os.path.exists(f'{S}/hs_lin2_{c}.pt'): print(c,'not ready'); continue
    H=torch.load(f'{S}/hs_lin2_{c}.pt'); n=torch.load(f'{S}/fwd_lin2_{c}.pt',weights_only=False)['names']; ix={k:i for i,k in enumerate(n)}
    nm=lambda t,f,g: f'{t}|{f if g>1 else f.replace("cont","reset")}|{g}'
    def sh(t,f,g): return (H[ix[nm(t,f,g)]].float()-H[ix[nm(t,'ctrl_'+f,g)]].float())  # layer,q,D
    cos=lambda x: (x@v)/x.norm(dim=-1)
    if c=='default':
        a=cos(sh('T1','reset',1).mean(1)); Lstar=2+int(a[2:26].argmax()); print('cos by layer T1 g1',[round(x,2) for x in a.tolist()]); print('PRIMARY LAYER',Lstar)
        z=(H[ix['M0']].float()).mean(1); print('M0 cos',[round(x,2) for x in cos(z).tolist()])
    if Lstar is None: continue
    for L in (Lstar,16,24):
        print(f'== {c} layer {L}')
        for f in ('reset','cont'):
            for t in ('T1','T2'):
                P=[];C=[];N=[]
                for g in range(1,7):
                    x=sh(t,f,g)[L]; b=x[I].mean(1); P.append((x.mean(0)@v).item()); C.append(cos(x.mean(0)).item()); N.append(x.mean(0).norm().item())
                    if g==1: b1=b
                r=(b@v)/(b1@v); dc=cos(b)-cos(b1); q=lambda y:[round(u,3) for u in np.percentile(y.numpy(),[2.5,97.5])]
                print(f,t,'proj',np.round(P,2),'cos',np.round(C,3),'norm',np.round(N,1),'| g6/g1',round(P[5]/P[0],3),q(r),'dcos',round(C[5]-C[0],3),q(dc))
        noise=[(H[ix[f'T1|ctrl_reset|{g}']][L].float()-H[ix[f'T2|ctrl_reset|{g}']][L].float()).mean(0) for g in range(1,7)]
        print('ctrl T1-T2 proj',[round((x@v).item(),2) for x in noise],'norm',[round(x.norm().item(),1) for x in noise])
        print('cross-trial cos of shift, reset',[round(torch.cosine_similarity(sh('T1','reset',g)[L].mean(0),sh('T2','reset',g)[L].mean(0),dim=0).item(),3) for g in range(1,7)])
