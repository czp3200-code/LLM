"""Prospective seed replication of the *exploratory* PPL 37 gate on the same book.
This is a timing experiment on CPU. Models are evaluated without saving/restoring probes.
"""
import argparse, sys, json, subprocess, os, math, time
from pathlib import Path
from time import perf_counter as now

def one(index,small):
    t=now()
    import numpy as np, torch
    from train import setup,Stream,build,schedule,event
    from cm import Count3,ppl,estimate
    c=json.loads(Path('cfg/'+('compact0' if small else 'cpu')+'.json').read_text())
    c['seed']=20261223+index
    dev,w,r=setup(c,'cpu',2)
    stream=Stream(Path('data'),c)
    net,_,_,opt=build(c,dev,w)
    t1=now()
    engine=Count3(stream.train,1024) if small else None
    index_time=now()-t1
    n=16384
    raw=stream.valid
    slices=np.stack([raw[:n+1],raw[-n-1:]]).astype(np.int64)
    x=slices[:,:-1].reshape(-1,128).copy()
    y=slices[:,1:].reshape(-1,128).copy()
    X,Y=torch.from_numpy(x),torch.from_numpy(y)
    @torch.inference_mode()
    def score():
        net.eval()
        collect=[]
        for xx,yy in zip(X.split(8),Y.split(8)):
            probs=net(xx).softmax(-1)                             # [8,128,V]
            collect.append(probs.gather(-1,yy[...,None]).squeeze(-1))
        p=torch.cat(collect).numpy()                              # [256,128]
        if engine is not None: p=.5*p+.5*engine.score(x,y)
        net.train()
        return ppl(p)
    streak=0
    events=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    train=0.
    for i in range(1,1001):
        tic=now()
        for g in opt.param_groups: g['lr']=schedule(c,i)*s['scale']
        opt.zero_grad(set_to_none=True)
        z=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(2):
            a,b=stream.batch('train',(i-1)*2+j,r,dev)
            loss=net(a,b)/2                                       # []
            z.add_(loss.detach())
            loss.backward()
        cap=1. if len(s['norms'])<20 else max(.25,min(1.,2*float(np.median(s['norms']))))
        gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        if event(s,z.item(),gn,c)!='update': raise RuntimeError('spike invalidates paired timing')
        opt.step()
        train+=now()-tic
        if i%20: continue
        values=score()
        events.append(dict(step=i,ppl=values,loss=z.item(),elapsed=now()-t))
        streak=streak+1 if max(values)<=37 else 0
        if streak==2: break
    u=now()
    service=score()
    end=now()
    print(json.dumps(dict(seed=c['seed'],arm='compact+count' if small else 'base',confirmed=streak==2,
        step=i,training_F=estimate(c)*2048*i,init_s=t1-t,index_s=index_time,train_s=train,
        service=service,service_s=end-u,in_process_s=end-t,history=events)))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('index',type=int,choices=range(3))
    a.add_argument('--child',type=int,choices=[0,1])
    args=a.parse_args()
    if args.child is not None:
        one(args.index,args.child)
    else:
        runs={}
        env=dict(os.environ,OMP_NUM_THREADS='2',PYTHONHASHSEED=str(20261223+args.index))
        for m in ([0,1] if args.index%2==0 else [1,0]):
            t=now()
            raw=subprocess.check_output([sys.executable,__file__,str(args.index),'--child',str(m)],env=env)
            rec=json.loads(raw)
            rec['wall_s']=now()-t
            runs[rec['arm']]=rec
        b,h=runs['base'],runs['compact+count']
        if b['confirmed'] and h['confirmed']:
            runs['wall_ratio']=b['wall_s']/h['wall_s']
            runs['train_F_ratio']=b['training_F']/h['training_F']
            common=float(Path('evidence/prepare_seconds.txt').read_text())
            runs['with_common_rebuild_ratio']=(b['wall_s']+common)/(h['wall_s']+common)
        Path('evidence',f'confirm{args.index}.json').write_text(json.dumps(runs,indent=2))
        print(args.index,[(k,v['step'],v['confirmed'],v['wall_s']) for k,v in runs.items() if isinstance(v,dict)],runs.get('wall_ratio'))

