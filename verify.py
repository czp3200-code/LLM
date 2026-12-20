"""Reconstruct metrics directly from JSONL files. Fail on a missing interval or changed inputs."""
import argparse,json,statistics,math,hashlib
from pathlib import Path
from ckpt import manifest,hashfile
from safetensors import safe_open
import torch

def read(p):
    meta=json.loads((p/'run.json').read_text())
    lines=[json.loads(x) for x in (p/'trace.jsonl').read_text().splitlines()]
    train=[i for i in lines if i['event']=='train']
    if any(i['event'] not in ['train','eval','finish'] for i in lines): raise ValueError('unexpected recovery event')
    if [i['step'] for i in train]!=list(range(train[0]['step'],train[-1]['step']+1)): raise ValueError('missing step')
    if lines[-1]['event']!='finish' or not all(math.isfinite(t['loss']) for t in train): raise ValueError('partial run')
    return meta,train,lines
def metrics(p):
    m,d,l=read(p)
    assert d[0]['step']==1 and len(d)>=100
    x=[i['loss'] for i in d]
    a=statistics.mean(x[:20])
    b=statistics.mean(x[80:100])
    e=[i for i in l if i['event']=='eval']
    assert e[0]['step']==0
    return dict(params=m['params'],steps=len(x),initial_eval=e[0]['val'],initial_ppl=e[0]['ppl'],
           first=x[0],step100=x[99],first20=a,last20_at100=b,ratio=b/a,T1=b<=.85*a,
           last100=statistics.mean(x[-100:]),last_train=x[-1],final_eval=e[-1]['val'],final_ppl=e[-1]['ppl'],
           max_sampled_rss_mib=max(i['rss'] for i in d)/2**20,
           max_allocated=max((i['allocated'] for i in d if i['allocated'] is not None),default=None),
           max_reserved=max((i['reserved'] for i in d if i['reserved'] is not None),default=None),
           elapsed=l[-1]['wall'],tok_s=l[-1]['wall_tok_s'],net_tok_s=l[-1]['net_tok_s'])
def paired(a,b):
    m,x,_=read(a)
    n,y,_=read(b)
    assert all(m[k]==n[k] for k in ('config','source','device','sha','torch','threads','world','kind','cuda','python'))
    assert len(x)==len(y)==m['config']['steps'] and x[0]['step']==y[0]['step']==1
    A,B=metrics(a),metrics(b)
    delta=abs(A['last100']-B['last100'])/abs(A['last100'])
    return dict(A=A,B=B,relative_delta=delta,T3=delta<=.01,
                max_step_delta=max(abs(i['loss']-j['loss']) for i,j in zip(x,y)))
def resume(ref,after):
    m,x,_=read(ref)
    n,y,_=read(after)
    assert all(m[k]==n[k] for k in ('config','sha','device','source','threads','torch'))
    s,t=y[0]['step'],y[-1]['step']
    assert s>1 and x[-1]['step']>=t and len(y)==t-s+1 and x[0]['step']==1
    md=max(abs(i['loss']-j['loss']) for i,j in zip(x[s-1:t],y))
    assert all(i['cursor']==j['cursor'] and i['lr']==j['lr'] for i,j in zip(x[s-1:t],y))
    paths=[p/f'step{t:07d}-at{t:07d}' for p in (ref,after)]
    aa,bb=map(manifest,paths)
    assert aa['state']==bb['state']
    keys=0
    for r in range(aa['world']):
        f=f'r{r:05d}.safetensors'
        with safe_open(str(paths[0]/f),framework='pt') as a,safe_open(str(paths[1]/f),framework='pt') as b:
            assert set(a.keys())==set(b.keys())
            for k in a.keys():
                assert torch.equal(a.get_tensor(k),b.get_tensor(k)),k
                keys+=1
    return dict(first=s,last=t,n=len(y),max_abs_loss=md,all_tensors_equal=keys,T5=md==0)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('a',type=Path)
    ap.add_argument('--repeat',type=Path)
    ap.add_argument('--resume',type=Path)
    arg=ap.parse_args()
    d=paired(arg.a,arg.repeat) if arg.repeat else dict(A=metrics(arg.a))
    if arg.resume:d['resume']=resume(arg.a,arg.resume)
    print(json.dumps(d,indent=2))
    if not (d['A']['T1'] and d.get('B',d['A'])['T1'] and d.get('T3',True) and d.get('resume',{}).get('T5',True)): raise SystemExit(2)

