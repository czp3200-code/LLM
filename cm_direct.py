"""Direct comparison against a faster-LR dense baseline. Same input, no multiplying earlier ratios."""
import json,os,sys,hashlib,time,statistics,argparse,subprocess,math
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=read('cfg/direct-cm.json')
V=read(P['policy'])
def child(a):
    import numpy as np,torch
    from train import setup,Stream,build,amp,schedule,event
    from cm import Count3,ppl,estimate
    from cm_policy import observed,next_distribution
    hybrid=a.arm=='joint'
    c=read('cfg/compact0.json' if hybrid else 'cfg/cpu.json')
    c.update(bf16=a.device=='cuda',seed=a.seed,lr=P['shared_lr'])
    dev,world,rank=setup(c,a.device,2)
    stream=Stream(a.data,c)
    if stream.sha!=read('evidence/prepare.log')['sha256']:raise ValueError('wrong fixture')
    net,_,_,opt=build(c,dev,world)
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    sync()
    start=time.perf_counter()
    tab=Count3(stream.train,c['vocab']) if hybrid else None
    build_s=time.perf_counter()-start
    n=V['eval_block']
    def blocks(starts):
        u=np.stack([stream.valid[t:t+n+1] for t in starts]).astype(np.int64)
        return u[:,:-1].reshape(-1,128).copy(),u[:,1:].reshape(-1,128).copy()
    @torch.inference_mode()
    def score(x,y,i):
        net.eval()
        chunks=[]
        with amp(c,dev):
            for xx,yy in zip(torch.from_numpy(x).to(dev).split(8),torch.from_numpy(y).to(dev).split(8)):
                q=net(xx).float().softmax(-1)                                 # [8,128,V]
                chunks.append(q.gather(-1,yy.unsqueeze(-1)).squeeze(-1))       # [8,128]
        neural=torch.cat(chunks).cpu().numpy()
        z=observed(tab,x,y,neural,i,V['gate']) if hybrid else neural
        if not np.isfinite(z).all() or z.min()<=0:raise ArithmeticError('invalid score')
        net.train()
        return z,neural
    ends=blocks([0,len(stream.valid)-n-1])
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    hist=[]
    hits=0
    for i in range(1,P['steps']+1):
        for g in opt.param_groups:g['lr']=schedule(c,i)
        opt.zero_grad(set_to_none=True)
        val=torch.zeros((),dtype=torch.float32,device=dev)
        for j in range(2):
            x,y=stream.batch('train',(i-1)*2+j,rank,dev)
            with amp(c,dev):loss=net(x,y)/2
            val.add_(loss.detach().float())
            loss.backward()
        cap=1. if len(s['norms'])<20 else max(.25,min(1.,2*statistics.median(s['norms'])))
        gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        if event(s,val.item(),gn,c)!='update':raise RuntimeError('spike invalidated trial')
        opt.step()
        sync()
        if i%P['interval']:continue
        mix,nn=score(*ends,i)
        obs=ppl(mix)
        hist.append(dict(step=i,ppl=obs,neural=ppl(nn),loss=val.item(),elapsed=time.perf_counter()-start))
        hits=hits+1 if max(obs)<=P['goal'] else 0
        if hits==P['confirmations']:break
    mid,_=score(*blocks([V['blind_center_start']]),i)
    center=float(np.exp(-np.log(mid.astype(np.float64)).mean()))
    # Fixed-length latency sample, includes EOS positions so the two arms get exactly equal work.
    ids=[1]
    net.eval()
    t=time.perf_counter()
    with torch.inference_mode(),amp(c,dev):
        for _ in range(P['generated_ids']):
            z=torch.tensor([ids],device=dev,dtype=torch.long)
            q=net(z)[0,-1].float().softmax(-1).cpu().numpy()
            prob=next_distribution(tab,ids,q,i,V['gate']) if hybrid else q
            ids.append(int(prob.argmax()))
    sync()
    record=dict(seed=a.seed,arm=a.arm,device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',
          torch=str(torch.__version__),cuda=torch.version.cuda,config=c,history=hist,step=i,center=center,
          index_s=build_s,train_F=estimate(c)*2048*i,decode_s=time.perf_counter()-t,decode_steps=len(ids)-1,
          count_only=ppl(tab.score(*ends)) if hybrid else None,
          hashes={n:sha(n) for n in ('cm_direct.py','cfg/direct-cm.json','cfg/cm-v2.json','cm_policy.py','train.py','model.py','cm.py')})
    print(json.dumps(record,allow_nan=False))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--arm',choices=['dense','joint'])
    ap.add_argument('--seed',type=int,choices=P['seeds'])
    a=ap.parse_args()
    if a.arm:
        if a.seed is None:raise ValueError('seed needed')
        child(a)
        return
    a.out.mkdir(exist_ok=False,parents=True)
    for seed,order in zip(P['seeds'],P['order'],strict=True):
        for arm in order:
            cmd=[sys.executable,__file__,'--out',str(a.out),'--arm',arm,'--seed',str(seed),'--data',str(a.data),'--device',a.device]
            env=dict(os.environ,PYTHONHASHSEED=str(seed),OMP_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            t=time.perf_counter()
            out=subprocess.check_output(cmd,env=env)
            elapsed=time.perf_counter()-t
            rec=json.loads(out)
            rec['wall_s']=elapsed
            (a.out/f'{seed}-{arm}.json').write_text(json.dumps(rec,indent=2))
            print(seed,arm,rec['step'],rec['center'],elapsed,flush=True)
    from direct_review import compare
    print(json.dumps(compare(a.out),indent=2))
if __name__=='__main__':main()

