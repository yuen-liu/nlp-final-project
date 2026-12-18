"""Join the blind ratings with the key and summarize by model. Run inside fluency_out/."""
import json,re,random,statistics as s
R=json.load(open('ratings_blind.json'))['ratings']; rows=[json.loads(l) for l in open('results.jsonl')]; K=json.load(open('key.json'))
g={}
for x in rows:
    assert K[x['id']]==x['model']
    r=R[x['id']]; g.setdefault(x['model'],[]).append(dict(f=r['fluency'],r=r['relevance'],p=x['base_ppl'],w=len(x['answer'].split()),cat=bool(re.search(r'\b(cats?|kittens?|feline)\b',x['answer'],re.I)),q=x['prompt_index']))
def row(n,v): print(f"{n:22s} n={len(v):3d} fluency {s.mean(y['f'] for y in v):.2f} relevance {s.mean(y['r'] for y in v):.2f} min {min(min(y['f'],y['r']) for y in v)} | ppl median {s.median(y['p'] for y in v):.2f} mean {s.mean(y['p'] for y in v):.2f} max {max(y['p'] for y in v):.2f} | words {s.mean(y['w'] for y in v):.0f} cat {sum(y['cat'] for y in v)}")
for m in sorted(g): row(m,g[m])
print()
G={n:[y for m in g if k in m for y in g[m]] for n,k in (('base','base'),('cat g1','cat_g1'),('cat reset g6','cat_reset'),('cat continual g6','cat_cont'),('ctrl reset g6','ctrl_reset'),('ctrl continual g6','ctrl_cont'))}
for n,v in G.items(): row(n,v)
b={y['q']:y for y in G['base']}; rng=random.Random(0)
print('\nmean rating difference from base, paired by question, 95% bootstrap over questions')
for n,v in G.items():
    if n=='base': continue
    for k in 'fr':
        d=[s.mean(y[k] for y in v if y['q']==q)-b[q][k] for q in b]; B=sorted(s.mean(rng.choices(d,k=len(d))) for _ in range(4000)); print(f"{n:18s} {k} {s.mean(d):+.2f} [{B[100]:+.2f}, {B[3899]:+.2f}]")
print('spot check ids',sorted(random.Random(1).sample(sorted(R),15)))
