"""Four-arm CPU/single-CUDA trial. Run from repository root. Timings include fresh child startup."""
from pathlib import Path
import json,os,sys,time,subprocess,argparse,statistics,math,hashlib
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol=read('cfg/cm-v2.json')
if digest('cfg/cm-v2.json')!='9c17660d2aedcdd055e139cdba3cdc55cea09d905a76ba74d082b4a47c3a1c5c':
    raise RuntimeError('trial protocol changed')
def worker(a):
    import numpy as np,torch
    from train import Stream,setup,build,amp,event,schedule
    from cm import Count3,estimate,ppl
    from cm_policy import observed,greedy
    factor,use_gate=protocol['design'][a.arm]
    policy=protocol['gate'] if use_gate else None
    c=read('cfg/compact0.json')
    c.update(seed=a.seed,bf16=a.device=='cuda',lr=c['lr']*factor)
    dev,world,rank=setup(c,a.device,2)
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    stream=Stream(a.data,c)
    if stream.sha!=read('evidence/prepare.log')['sha256'] or any(stream.sha[k+'.bin']!=protocol[k+'_sha'] for k in ('train','valid')):
        raise ValueError('unrecognized trial inputs')
    net,_,_,opt=build(c,dev,world)
    sync()
    t=time.perf_counter()
    tab=Count3(stream.train,c['vocab'])
    index_s=time.perf_counter()-t
    n=protocol['eval_block']
    middle=protocol['blind_center_start']
    raw=stream.valid
    if not (n<middle and middle+n<len(raw)-n-1):raise ValueError('evaluation spans overlap')
    def block(starts):
        seq=np.stack([raw[t:t+n+1] for t in starts]).astype(np.int64)
        return seq[:,:-1].reshape(-1,128).copy(),seq[:,1:].reshape(-1,128).copy()
    x,y=block([0,len(raw)-n-1])                                   # [256,128]
    @torch.inference_mode()
    def score(x,y,i):
        net.eval()
        buf=[]
        with amp(c,dev):
            for xx,yy in zip(torch.from_numpy(x).to(dev).split(8),torch.from_numpy(y).to(dev).split(8)):
                p=net(xx).float().softmax(-1)                     # [8,128,V]
                buf.append(p.gather(-1,yy.unsqueeze(-1)).squeeze(-1))
        neural=torch.cat(buf).cpu().numpy()
        mix=observed(tab,x,y,neural,i,policy)
        if not np.all(np.isfinite(mix)) or mix.min()<=0:raise ArithmeticError('likelihood')
        net.train()
        return mix,neural
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    hits=0
    seq=[]
    train_s=0.
    first_clock=time.perf_counter()
    for i in range(1,protocol['train_cap']+1):
        sync()
        t=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g['lr']=schedule(c,i)*s['scale']
        val=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(c['accum']):
            xx,yy=stream.batch('train',(i-1)*c['accum']+j,rank,dev)
            with amp(c,dev):loss=net(xx,yy)/c['accum']
            val.add_(loss.detach().float())
            loss.backward()
        cap=1. if len(s['norms'])<20 else max(.25,min(1.,2*statistics.median(s['norms'])))
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        if event(s,val.item(),grad,c)!='update':raise RuntimeError('invalidated paired trial')
        opt.step()
        sync()
        train_s+=time.perf_counter()-t
        if i%protocol['eval_every']:continue
        p,q=score(x,y,i)
        cur=ppl(p)
        seq.append(dict(step=i,ppl=cur,neural=ppl(q),loss=val.item(),elapsed=time.perf_counter()-first_clock))
        hits=hits+1 if max(cur)<=protocol['primary_ppl'] else 0
        if hits==protocol['stop_after']:break
    # Third span is read only once, after the stop decision.
    cx,cy=block([middle])
    cp,cq=score(cx,cy,i)
    def nppl(p):return float(np.exp(-np.log(p.astype(np.float64)).mean()))
    t=time.perf_counter()
    generated=greedy(net,tab,[1],i,policy,16,128,dev,c['bf16'])
    sync()
    decode_s=time.perf_counter()-t
    result=dict(arm=a.arm,seed=a.seed,config=c,step=i,confirmed=hits==protocol['stop_after'],
        history=seq,index_s=index_s,index_bytes=tab.nbytes(),train_s=train_s,train_F=estimate(c)*2048*i,
        center_ppl=nppl(cp),center_neural=nppl(cq),center_count=nppl(tab.score(cx,cy)),
        count_only=ppl(tab.score(x,y)),decode_s=decode_s,generated=len(generated),
        device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',cuda=torch.version.cuda,torch=str(torch.__version__),
        max_allocated=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
        sources={n:digest(n) for n in ('cfg/cm-v2.json','cm_policy.py','cm_trial.py','train.py','cm.py','model.py','sparse.py')})
    print(json.dumps(result,allow_nan=False))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--arm',choices=list(protocol['design']))
    parser.add_argument('--seed',type=int,choices=protocol['seeds'])
    a=parser.parse_args()
    if a.arm:
        if a.seed is None:parser.error('seed required')
        worker(a)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    for seed,order in zip(protocol['seeds'],protocol['orders'],strict=True):
        for arm in order:
            env=dict(os.environ,PYTHONHASHSEED=str(seed),OMP_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            t=time.perf_counter()
            job=subprocess.check_output([sys.executable,__file__,'--out',str(a.out),'--data',str(a.data),
                        '--seed',str(seed),'--device',a.device,'--arm',arm],env=env)
            wall=time.perf_counter()-t
            rec=json.loads(job)
            rec['wall_s']=wall
            (a.out/f'{seed}-{arm}.json').write_text(json.dumps(rec,indent=2,allow_nan=False))
            print(seed,arm,'step',rec['step'],'confirmed',rec['confirmed'],'center',round(rec['center_ppl'],4),'seconds',round(wall,3),flush=True)
    from cm_review import review
    print(json.dumps(review(a.out),indent=2))
if __name__=='__main__':main()

