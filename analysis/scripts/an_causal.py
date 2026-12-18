import json,os,sys,numpy as np
S=sys.argv[1]
d=json.load(open(f'{S}/fwd_causal_default.json')); p=f'{S}/fwd_lin2_default.json'
l=json.load(open(p if os.path.exists(p) else f'{S}/fwd_lin_default.json'))
K='pcat_nuc' if all('pcat_nuc' in r for r in l.values()) else 'pcat'
m=lambda r,k:round(100*float(np.mean(r[k])),1) if k in r else None
print('FULL (sim sampling | exact)')
for k,v in l.items():
    if k in('base','M0') or k.split('|')[-1] in '126': print(k,m(v,'pcat_nuc'),m(v,'pcat'))
print('CAUSAL')
for k,v in d.items(): print(k,m(v,'pcat_nuc'),m(v,'pcat'),v['top'][:2])
