"""Screening only, no held-out titles or deployment credit. One seed and single-threaded pilots."""
import time,sys,json,os,math,statistics
from pathlib import Path
import numpy as np,torch
from cm_bare_model import make,optimizer
from train import setup,Stream,schedule,event
from cm_review import require
from cm_cross import sha
PRESETS=[
   ['base',128,3,352,0,[],.00225,1,1],
   ['base',128,3,352,0,[],.005,1,1],
   ['shift',128,1,0,0,[80,32,16],.004,8,2],
   ['shift',128,1,128,0,[80,32,16],.004,8,2],
   ['shift',128,1,128,64,[80,32,16],.004,8,2],
   ['shift',128,1,128,64,[80,32,16],.003,4,1.5],
   ['shift',96,1,128,64,[64,24,8],.004,6,2],
   ['shift',128,1,192,64,[88,24,8,8],.0035,8,1.5]]
def cfg(p,seed,device):
    kind,d,n,f,m,ws,lr,e,h=p
    c=json.loads(Path('cfg/cpu.json').read_text())
    c.update(kind=kind,d=d,layers=n,ff=f,mix=m,widths=ws,lr=lr,emb=e,head=h,seed=seed,bf16=device=='cuda',
             micro=16,accum=1)
    return c
def dataset(c,data,dev):
    stream=Stream(Path(data),c)
    require(stream.sha==json.loads(Path('evidence/prepare.log').read_text())['sha256'],'data drift')
    n=16384
    raw=stream.valid
    seq=np.stack([raw[:n+1],raw[-n-1:]]).astype(np.int64)
    return stream,(torch.from_numpy(seq[:,:-1].copy()).reshape(-1,128).to(dev),torch.from_numpy(seq[:,1:].copy()).reshape(-1,128).to(dev))
@torch.no_grad()
def evaluate(net,ends,c,dev):
    net.eval()
    scores=[]
    from train import amp
    with amp(c,dev):
        for x,y in zip(ends[0].split(16),ends[1].split(16)):
            z=net(x).float().flatten(0,1)
            scores.append(torch.nn.functional.cross_entropy(z,y.flatten(),reduction='none').double())
    net.train()
    return torch.cat(scores).view(2,-1).mean(1).exp().tolist()
def update(net,opt,c,stream,dev,i,s):
    from train import amp
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:g['lr']=schedule(c,i)*g['mult']
    x,y=stream.batch('train',i-1,0,dev)                            # [16,128]
    with amp(c,dev):val=net(x,y)
    val.backward()
    clip=1. if len(s['norms'])<20 else max(.25,min(1.,2*statistics.median(s['norms'])))
    grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),clip,foreach=False))
    require(event(s,val.item(),grad,c)=='update','invalidated: gradient, overflow or loss spike')
    opt.step()
    return val.item(),grad
def pilot(p,seed,cap,folder,name):
    t0=time.perf_counter()
    c=cfg(p,seed,'cpu')
    dev,w,r=setup(c,'cpu',1)
    stream,ends=dataset(c,'data',dev)
    net=make(c).float().to(dev)
    opt=optimizer(net,c)
    rows=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    for i in range(1,cap+1):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        if i%100==0:
            q=evaluate(net,ends,c,dev)
            rows.append(dict(step=i,loss=loss,ppl=q))
            print(name,i,round(max(q),3),round(time.perf_counter()-t0,3),flush=True)
    rec=dict(screen_only=True,preset=p,seed=seed,config=c,rows=rows,params=sum(v.numel() for v in net.parameters()),elapsed=time.perf_counter()-t0)
    with (Path(folder)/f'{name}.json').open('x') as f:json.dump(rec,f,indent=2,allow_nan=False)
if __name__=='__main__':
    i=int(sys.argv[1])
    pilot(PRESETS[i],7330,600,sys.argv[2],'probe'+str(i))
