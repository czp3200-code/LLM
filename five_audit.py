"""Replay scores, never infer hardware speed or credit from archived BPB."""
import json,math
from pathlib import Path
from statistics import mean,median
D=Path('evidence/five')
OLD=Path('evidence/byte4')
K=['zh','en','python','math']
def read(p):return json.loads(Path(p).read_bytes())
def ck(x):
    if not x:raise ValueError('five evidence mismatch')
def paired(rows,ref):
    ck(all(rows[k]['raw']==ref[k]['raw'] and rows[k]['bytes']==ref[k]['bytes']>0 for k in K))
def score(rows,key='bits'):
    v=[rows[k][key]/rows[k]['bytes'] for k in K]
    ck(all(0<x<math.inf for x in v))
    return v
def worse(x,y):return [k for k,a,b in zip(K,x,y,strict=True) if b>a]
def fmt(v):return [round(x,5) for x in v+[mean(v)]]
def main():
    confirm=read(OLD/'confirm.json')
    results={};routes={}
    for s in ['7421','7422']:
        ref=read(OLD/('adaptive'+s+'.json'))
        mix=read(D/('mix'+s+'.json'))
        g=read(D/('guard'+s+'.json'))
        ck(all(g[k]['weights']==confirm['models'][a+s]['weights'] for k,a in [('dense','base'),('adaptive','adaptive')]))
        ck(all(mix[k]==ref[k] for k in ['seed','rank','init','plan']) and mix['gate_norm']>0)
        ck([r[:2] for r in mix['trace']]==[r[:2] for r in ref['trace']] and all(math.isfinite(r[2]) for r in mix['trace']))
        ck(len(g['mix']['panels'])==5)
        for j,rows in enumerate(g['mix']['panels']):
            if j==0:
                a=ref['panel'];b=read(OLD/'ref4.json')[s]
            elif j==1:
                def prev(k):
                    return {d:dict(raw=x['sha'],bytes=x['bytes'],bits=confirm['models'][k+s]['bits'][d]) for d,x in confirm['texts'].items()}
                a=prev('adaptive');b=prev('base')
            elif j==2:
                a=mix['scores']['adaptive'][0];b=mix['scores']['dense'][0]
            else:
                a=g['adaptive']['panels'][j-3];b=g['dense']['panels'][j-3]
            paired(rows,a);paired(rows,b)
            if j>=3:
                print('matched priors',j+1,s,'worse',worse(score(b,'static'),score(a,'static')))
                for key,row in [('dense_static',b),('adaptive_static',a)]:
                    z=score(row,'static')
                    results.setdefault((j,key),[]).append(z)
                    print(key,j+1,s,'guard worse',worse(z,score(rows)),'static worse vs dense/old',worse(score(b),z),worse(score(a),z))
            if j<3:
                m=mix['scores']['mix'][j];paired(rows,m)
                ck(all(math.isclose(m[k]['bits'],rows[k]['before'],rel_tol=1e-6) for k in K))
            for k,x in [('dense',score(b)),('adaptive',score(a)),('mix',score(rows,'before')),('guard',score(rows))]:
                results.setdefault((j,k),[]).append(x)
            print('panel',j+1,s,'guard worse than dense/adaptive',worse(score(b),score(rows)),worse(score(a),score(rows)))
        for name in ['baseline','route','slow','multi']:
            r=read(D/(name+s+'.json'))
            old=read(OLD/('residual'+s+'.json'))
            ck(r['arm']==name and str(r['seed'])==s and r['plan']==old['plan']==ref['plan'])
            ck([x[:3] for x in r['trace']]==[x[:3] for x in old['trace']])
            ck(all(0<x[3]<=x[1] and math.isfinite(x[5]) and x[7]>0 for x in r['trace']))
            if name!='baseline':ck(r['lm_grad']>0 and r['boundary_delta']>0 and r['router_delta']>0)
            if name=='multi':ck(min(r['scales'])>0)
            paired(r['scores'][0],old['panel']);paired(r['scores'][1],mix['scores']['mix'][2])
            if name=='baseline':
                base=r
                ck(all(math.isclose(x,y,rel_tol=1e-5) for x,y in zip(score(old['panel']),score(r['scores'][0]))))
            if name=='multi':print(s,'multi worse vs fixed policy',[worse(score(x),score(y)) for x,y in zip(base['scores'],r['scores'])])
            routes.setdefault(name,[]).append([sum(t[3] for t in r['trace']),sum(t[4]*16 for t in r['trace']),sum(t[7] for t in r['trace']),*[mean(score(z)) for z in r['scores']]])
    for k,vals in results.items():
        ck(len(vals)==2)
        print(k,fmt(list(map(mean,zip(*vals)))))
    for k,vals in routes.items():print(k,list(map(mean,zip(*vals))))
    for file in ['bench.json','static.json']:
        timing(file,ref)
def timing(file,ref):
    h=read(D/file)
    ck(h['plan']==ref['plan'] and h['error']<1e-5 and len(h['timings'])==12)
    print('seconds',{k:median(x[k] for x in h['timings']) for k in 'dam'})
if __name__=='__main__':main()
