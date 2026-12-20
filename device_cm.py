"""Paired replication on CPU or one CUDA device. No CPU fallback; count index stays on host."""
import argparse,json,os,sys,time,statistics,subprocess,platform
from pathlib import Path
from time import perf_counter as now

def run(a):
    import numpy as np
    import torch
    from train import Stream,setup,build,amp,event,schedule
    from cm import Count3,estimate,ppl
    from ckpt import hashfile
    small=a.arm=='compact+count'
    c=json.loads(Path('cfg/compact0.json' if small else 'cfg/cpu.json').read_text())
    c.update(seed=a.seed,bf16=a.device=='cuda')
    dev,w,rank=setup(c,a.device,2)
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    if dev.type=='cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    stream=Stream(a.data,c)
    if stream.sha!=json.loads(Path('evidence/prepare.log').read_text())['sha256']:
        raise ValueError('fixture mismatch')
    net,_,_,opt=build(c,dev,w)
    sync()
    tic=now()
    engine=Count3(stream.train,1024) if small else None
    build_s=now()-tic
    raw=stream.valid
    window=16384
    frames=np.stack([raw[:window+1],raw[-window-1:]]).astype(np.int64)
    x=frames[:,:-1].reshape(-1,128).copy()                       # [256,128]
    y=frames[:,1:].reshape(-1,128).copy()                        # [256,128]
    @torch.inference_mode()
    def score():
        net.eval()
        X,Y=torch.from_numpy(x).to(dev),torch.from_numpy(y).to(dev)
        parts=[]
        with amp(c,dev):
            for ii,jj in zip(X.split(8),Y.split(8)):
                z=net(ii).float().softmax(-1)                     # [8,128,1024]
                parts.append(z.gather(-1,jj.unsqueeze(-1)).squeeze(-1)) # [8,128]
        p=torch.cat(parts).cpu().numpy()                          # [256,128]
        if engine is not None:p=.5*p+.5*engine.score(x,y)
        net.train()
        sync()
        return ppl(p)
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    history=[]
    hits=0
    update_s=0.
    for i in range(1,1001):
        sync()
        tic=now()
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g['lr']=schedule(c,i)*s['scale']
        val=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(2):
            xx,yy=stream.batch('train',(i-1)*2+j,rank,dev)
            with amp(c,dev):loss=net(xx,yy)/2
            val.add_(loss.detach().float())
            loss.backward()
        cap=1. if len(s['norms'])<20 else max(.25,min(1.,2*statistics.median(s['norms'])))
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        value=val.item()
        if event(s,value,grad,c)!='update': raise RuntimeError('spike invalidates paired run')
        opt.step()
        sync()
        update_s+=now()-tic
        if i%20:continue
        obs=score()
        history.append(dict(step=i,ppl=obs,loss=value))
        hits=hits+1 if max(obs)<=37 else 0
        if hits==2:break
    sync()
    t=now()
    service=score()
    service_s=now()-t
    print(json.dumps(dict(seed=a.seed,device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.machine(),
        dtype='bf16 autocast' if c['bf16'] else 'float32',torch=str(torch.__version__),cuda=torch.version.cuda,
        device_name=a.device,arm=a.arm,step=i,confirmed=hits==2,training_F=estimate(c)*2048*i,index_s=build_s,
        index_bytes=engine.nbytes() if small else 0,train_s=update_s,service_s=service_s,service=service,
        alloc_B=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
        reserved_B=torch.cuda.max_memory_reserved(dev) if dev.type=='cuda' else None,
        source=hashfile(__file__),history=history),allow_nan=False))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--arm',choices=['base','compact+count'])
    ap.add_argument('--seed',type=int,default=20261223)
    ap.add_argument('--pairs',type=int,choices=[1,3],default=3)
    a=ap.parse_args()
    if a.arm:
        run(a)
        return
    a.out.mkdir(exist_ok=False,parents=True)
    ratios=[]
    for i in range(a.pairs):
        seed=20261223+i
        pair={}
        arms=['base','compact+count']
        if i%2:arms.reverse()
        for arm in arms:
            env=dict(os.environ,PYTHONHASHSEED=str(seed),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2')
            t=now()
            out=subprocess.check_output([sys.executable,__file__,'--arm',arm,'--device',a.device,'--seed',str(seed),'--data',str(a.data),'--out',str(a.out)],env=env)
            sec=now()-t
            record=json.loads(out)
            record['wall_s']=sec
            pair[arm]=record
            print(seed,arm,record['step'],round(sec,3),'s',record['confirmed'],flush=True)
        b,h=pair['base'],pair['compact+count']
        if b['confirmed'] and h['confirmed'] and max(b['service']+h['service'])<=37:
            pair['wall_ratio']=b['wall_s']/h['wall_s']
            pair['training_F_ratio']=b['training_F']/h['training_F']
            ratios.append(pair['wall_ratio'])
        (a.out/f'pair-{seed}.json').write_text(json.dumps(pair,indent=2))
    if len(ratios)!=a.pairs:raise SystemExit('unconfirmed ability threshold; no aggregate CM')
    summary=dict(device=a.device,pairs=a.pairs,median_wall_ratio=statistics.median(ratios),all_ge_2=all(r>=2 for r in ratios),scope='fixed book PPL only')
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
if __name__=='__main__':main()

