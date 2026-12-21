"""CPU experiment replay, no training dependencies."""
import math,json
from statistics import mean
from pathlib import Path
D=Path('evidence/byte4')
ARMS=('flat','fixed','density','learn','rank','residual')
K=('zh','en','python','math')
def read(path):return json.loads(Path(path).read_bytes())
def check(x):
    if not x:raise ValueError('inconsistent byte4 evidence')
def metrics(r,ref):
    a=r['arm'];tr=r['trace']
    check([x[0] for x in tr]==list(range(1,101)))
    check((r['encoder_change']>0)==(a in ('learn','rank','residual')))
    check(sum(x[1] for x in tr)==824142)
    total=0;head=0;patches=0
    for _,n,t,p,q,loss,grad,dt in tr:
        check(all(math.isfinite(x) and x>0 for x in [n,t,p,q,loss,grad,dt]))
        check(p<=n<=16*t and p<=16*q and q<=t)
        if a=='flat':check(n==p and q==t)
        # Padded forward dense matmuls; attention uses full-square equivalent.
        out=16*t*(32*16+16*256 if a=='rank' else 32*256)
        head+=out
        total+=out+16*(t*(128*32+(1024 if a in ('learn','rank','residual') else 0))+q*8192+2*q*q*32)
        patches+=p
    panel=r['panel']
    for k in K:
        check(all(panel[k][key]==ref[k][key] for key in ['raw','bytes']))
        check(0<panel[k]['bits']<math.inf)
    bpbs=[panel[k]['bits']/panel[k]['bytes'] for k in K]
    return [patches,total/1e9,head/1e9,sum(x[-1] for x in tr),*bpbs,mean(bpbs)]
def main():
    old=read('evidence/raw3/scores.json')['base']['runs']
    ref=read(D/'ref4.json')
    routing=set()
    values={a:[] for a in ARMS}
    for seed in ['7421','7422']:
        template=None
        print('32K',seed,[round(ref[seed][k]['bits']/ref[seed][k]['bytes'],4) for k in K])
        for a in ARMS:
            r=read(D/(a+seed+'.json'))
            check(r['plan']==old[seed]['info']['plan'] and r['arm']==a and str(r['seed'])==seed)
            routing.add(r['cost_sha'])
            if a=='density':template=[x[:5] for x in r['trace']]
            if a in ('learn','rank','residual'):check(template==[x[:5] for x in r['trace']])
            values[a].append(metrics(r,ref[seed]))
    check(len(routing)==1)
    for a,x in values.items():
        print(a,*[round(mean(col),5) for col in zip(*x)])
    for a,b in [('fixed','density'),('density','learn'),('learn','rank'),('flat','learn'),('density','residual')]:
        print(a,'to',b,'regressions',[[k for i,k in enumerate(K,4) if y[i]>x[i]] for x,y in zip(values[a],values[b])])
    from statistics import median
    h=read(D/'head4.json')
    check(h['plan']==old['7421']['info']['plan'] and max(h['normalization_error'],h['target_error'])<1e-5 and len(h['seconds'])==8)
    times=[median(x[k] for x in h['seconds']) for k in ('dense','adaptive')]
    print('head seconds',times,'ratio',times[0]/times[1])
    ranks=set()
    for seed in ('7421','7422'):
        r=read(D/('adaptive'+seed+'.json'))
        ranks.add(r['rank'])
        repeat=read(D/('repeat'+seed+'.json'))
        check(r['panel']==repeat['panel'] and [x[:3] for x in r['trace']]==[x[:3] for x in repeat['trace']])
        check(r['seed']==int(seed) and all(r[k]==old[seed]['info'][k] for k in ('init','plan')))
        base=[json.loads(line) for line in Path('evidence/raw3/base'+seed+'.jsonl').read_bytes().splitlines()]
        check(len(r['trace'])==100 and sum(v[1] for v in r['trace'])==h['targets'])
        for (i,n,loss,t),s in zip(r['trace'],base,strict=True):
            check(i==s['step'] and n==s['tokens'] and math.isfinite(loss) and t>0)
        check(all(r['panel'][k][j]==ref[seed][k][j] for k in K for j in ('raw','bytes')))
        v=[r['panel'][k]['bits']/r['panel'][k]['bytes'] for k in K]
        check(all(0<x<math.inf for x in v))
        print('adaptive',seed,r['params'],v,mean(v),'worse',[k for k in K if r['panel'][k]['bits']>ref[seed][k]['bits']])
    check(len(ranks)==1)
    confirm=read(D/'confirm.json')
    check(ranks=={confirm['rank']})
    for panel in ['first','confirm']:
        results=[]
        for seed in ['7421','7422']:
            z=[]
            for arm in ['base','adaptive','wide']:
                if arm!='base':
                    run=read(D/(arm+seed+'.json'))
                    check(run['init']==old[seed]['info']['init'] and run['rank']==confirm['rank'] and run['plan']==h['plan'])
                    check(len(run['trace'])==100 and sum(x[1] for x in run['trace'])==h['targets'])
                    check(all(run['panel'][k][j]==ref[seed][k][j] for k in K for j in ('raw','bytes')))
                if panel=='first':
                    rows=ref[seed] if arm=='base' else run['panel']
                    scores=[rows[k]['bits']/rows[k]['bytes'] for k in K]
                else:
                    model=confirm['models'][arm+seed]
                    if arm=='base':check(model['weights']==old[seed]['info']['checkpoint'])
                    scores=[model['bits'][k]/confirm['texts'][k]['bytes'] for k in K]
                check(all(0<x<math.inf for x in scores))
                z.append(scores)
                if arm!='base':print(panel,seed,arm,'worse',[k for k,x,y in zip(K,z[0],scores) if y>x])
            results.append(z)
        for arm,u,v in zip(['base','adaptive','wide'],*results):
            row=[(x+y)/2 for x,y in zip(u,v)]
            print(panel,arm,*[round(x,5) for x in row],round(mean(row),5))
if __name__=='__main__':main()
