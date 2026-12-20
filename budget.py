from pathlib import Path
import json,math,torch
from model import LM
from cm import estimate

def calc(name,c,peak,mfu,price):
    d,k,a,l,f,v,t=[c[x] for x in ('d','kv','heads','layers','ff','vocab','seq')]
    block=2*d*d+2*d*d*k//a+3*d*f+2*d
    n=l*block+2*v*d+d
    with torch.device('meta'):
        assert sum(p.numel() for p in LM(c).parameters())==n
    b=c['micro']*c['accum']*c['world']*t
    steps=math.ceil(c['budget']/b)
    work=steps*b*estimate(c)
    gh=work/(peak*1e12*mfu*3600)
    tp,pp=(8,8) if name=='70b' else (1,1)
    g=c['world']*tp*pp
    return dict(name=name,params=n,block=block,batch=b,steps=steps,actual_tokens=steps*b,overrun=steps*b-c['budget'],
        flops6N=6*n*c['budget'],flops_token=estimate(c),work=work,mfu=mfu,peak_TF=peak,GPUs=g,GPU_h=gh,days=gh/g/24,
        tokens_s=g*peak*1e12*mfu/estimate(c),step_s=gh*3600/g/steps,charged_h=gh/.90,
        USD=gh*price/.90 if price else None,local_kWh=None if price else gh*0.45/.90,local_CNY=None if price else gh*.45*.60/.90,state_avg_GiB=16*n/g/2**30,full_ckpt_GB=12*n/1e9,
        residual_GiB=(4 if g==1 else 2)*c['micro']*t*d*(l//pp+1)/2**30)
if __name__=='__main__':
    records=[]
    for name,peak,mfu,price in [('3090-pilot',71,.20,0),('3090-1b',71,.20,0),('1b',989,.30,3),('7b',989,.18,3),('70b',989,.35,3)]:
        if name=='70b':
            c=dict(d=8192,ff=28672,layers=80,vocab=65536,seq=4096,heads=64,kv=8,world=8,accum=128,micro=1,eps=1e-5,theta=10000.,recompute=True,ce_chunk=512,budget=1400*10**9)
        else:c=json.loads(Path(f'cfg/{name}.json').read_text())
        records.append(calc(name,c,peak,mfu,price))
    print(json.dumps(records,indent=2))

