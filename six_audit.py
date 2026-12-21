"""Verify the frozen panels and trace pairing. No PyTorch required."""
from pathlib import Path
import json,math
from statistics import mean,median
D=Path('evidence/six')
K=('zh','en','python','math')
def read(p):return json.loads(Path(p).read_bytes())
def ck(b):
    if not b:raise ValueError('six evidence mismatch')
def times(log,warm):
    rows=log[warm:]
    x,y=[[r[k][0] for r in rows] for k in ('dense','adaptive')]
    ck(all(v>0 and math.isfinite(v) for v in x+y))
    return [median(x),median(y),median(x)/median(y),sum(x)/sum(y)]
def metrics(panel,i=None):
    scores=[]
    for k in K:
        row=panel[k];bits=row['bits'] if i is None else row['bits'][i]
        scores.append(bits/row['bytes'])
    ck(all(math.isfinite(x) and x>0 for x in scores))
    return scores+[mean(scores)]
def same(a,b):
    ck(all(a[k]['raw']==b[k]['raw'] and a[k]['bytes']==b[k]['bytes']>0 for k in K))
def worse(x,y):return [d for d,a,b in zip(K,x,y) if b>a]
def main():
    plan=read('evidence/five/static.json')['plan']
    for p in [Path('evidence/five/static.json'),D/'repeat1.json',D/'repeat2.json']:
        h=read(p);ck(h['plan']==plan and len(h['timings'])==12 and h['error']<1e-5)
        x,y=[median(t[k] for t in h['timings']) for k in 'dm']
        print(p.name,x,y,x/y)
    pilot=read(D/'steps.json')
    ck(pilot['plan']==plan and len(pilot['log'])==16)
    print('16 steps',times(pilot['log'],4))
    store={}
    def add(key,vals):store.setdefault(key,[]).append(vals)
    for seed in ('7421','7422'):
        head=read(D/('head'+seed+'.json'))
        for j in range(2):
            x,y=[head[a][j] for a in ('dense','adaptive')]
            same(x,y)
            for a,r in [('dense',x),('adaptive',y)]:
                for i in [0,1]:add(('eval',a,i),metrics(r,i))
            print(seed,j,'old contextual veto',worse(metrics(x,1),metrics(y,1)))
        for a in ['original','packed','fused','domain']:
            r=read(D/(a+seed+'.json'))
            ck(str(r['seed'])==seed and r['arm']==a and r['plan']==plan)
            tr=r['trace']
            ck([x[0] for x in tr]==list(range(1,101)) and sum(x[1] for x in tr)==824142)
            ck(all(0<p<=16*q and math.isfinite(loss) and t>0 for _,n,p,q,loss,t in tr))
            if a=='original':base=r
            ck([x[:2] for x in tr]==[x[:2] for x in base['trace']])
            wall=sum(x[-1] for x in tr)
            add((a,'train'),[wall,sum(x[2] for x in tr),sum(x[3]*16 for x in tr)])
            print(seed,a,'seconds',round(wall,4))
            for j,z in enumerate(r['scores']):
                same(head['dense'][j],z)
                add((a,'BPB'),metrics(z))
                add((a,'rate'),[z[k]['patches']/z[k]['bytes'] for k in K])
                if a=='domain':print(seed,j,'domain veto',worse(metrics(base['scores'][j]),metrics(z)))
        pair=read(D/('pair'+seed+'.json'))
        ck(pair['init'][0]==pair['init'][1] and pair['plan']==plan and str(pair['seed'])==seed)
        log=pair['log']
        ck(len(log)==100 and all(math.isfinite(v[1]) for r in log for v in r.values()))
        print(seed,'100 step timing',times(log,4),[sum(r[k][0] for r in log) for k in ('dense','adaptive')])
        for j in range(2):
            x,y=[pair['scores'][a][j] for a in ('dense','adaptive')]
            same(x,y)
            for a,z in [('dense',x),('adaptive',y)]:add(('pair',a),metrics(z))
            print(seed,j,'retrain veto',worse(metrics(x),metrics(y)),metrics(x),metrics(y))
    for k,v in store.items():print(k,[round(mean(col),6) for col in zip(*v,strict=True)])
if __name__=='__main__':main()
