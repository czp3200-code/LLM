"""Paired single-process depth trial. The earlier six-book experiment stays frozen."""
import json,os,sys,hashlib,time,statistics,argparse,subprocess,math
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=read('cfg/direct-cm.json')
V=read(P['policy'])
from cm_depth_data import C,LOCK
from cm_review import require
PANEL='5ca48aa348e92ade16ce7b4000ada5fd339b4b478e6c661e7348eaf8b76815cd'
SOURCES=('cm_depth.py','cm_depth_data.py','cfg/cm-depth.json','cm_direct.py','cm_policy.py','cm.py','train.py','model.py',
         'sparse.py','prepare.py','ckpt.py','cfg/cm-cross.json','cfg/cm-v2.json','cfg/direct-cm.json',
         'cfg/cpu.json','cfg/compact0.json','evidence/prepare.log','evidence/cm-depth-data.json')
def regroup(net,opt):
    for g in opt.param_groups:
        g['params']=[v for v in net.parameters() if (v.ndim>=2)==(g['weight_decay']>0)]
    new_ids=[id(p) for g in opt.param_groups for p in g['params']]
    require(len(new_ids)==len(set(new_ids)) and set(new_ids)==set(map(id,net.parameters())),'optimizer groups')

def insert(net,opt,dev,i):
    import copy,torch
    t=time.perf_counter()
    with torch.no_grad():
        guard_input=(torch.arange(256,dtype=torch.long,device=dev).view(2,128)*3+7)%1024
        before=net(guard_input)                                  # [2,128,V]
        old=[(v,opt.state[v]['exp_avg'],opt.state[v]['exp_avg_sq']) for v in net.parameters()]
        fresh=copy.deepcopy(net.model.layers[0])
        fresh.self_attn.o_proj.weight.zero_()
        fresh.mlp.down_proj.weight.zero_()
        net.model.layers.append(fresh)
        regroup(net,opt)
        require(all(opt.state[p]['exp_avg'] is m and opt.state[p]['exp_avg_sq'] is v
                    and opt.state[p]['step'].item()==i for p,m,v in old),'lost Adam state')
        require(all(p not in opt.state for p in fresh.parameters()),'premature moments')
        delta=(net(guard_input)-before).abs().max().item()
        require(delta==0.,'nonidentity insertion')
    return dict(at=i,old_slots=len(old),new_slots=sum(1 for _ in fresh.parameters()),
                logits_max_abs=delta,seconds=time.perf_counter()-t)

def child(a):
    from safetensors.torch import save_file
    import platform,psutil
    import numpy as np,torch
    from train import setup,Stream,build,amp,schedule,event
    from cm import Count3,ppl,estimate
    from cm_policy import observed,next_distribution
    grow=a.arm=='grow'
    c=read('cfg/compact0.json' if a.arm!='shared' else 'cfg/cpu.json')
    c.update(bf16=a.device=='cuda',seed=a.seed,lr=P['shared_lr'])
    dev,world,rank=setup(c,a.device,2)
    require(c['seq']==128 and c['steps']==C['limit']==P['steps'] and
            c['micro']*c['seq']*c['accum']==C['batch'] and c['lr']==C['learning_rate'] and
            C['interval']==P['interval'] and C['confirmations']==P['confirmations'] and
            16384==V['eval_block'] and 20480==V['blind_center_start'],'recipe mismatch')
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    stream=Stream(a.data,c)
    if stream.sha!=read('evidence/prepare.log')['sha256']:raise ValueError('wrong fixture')
    net,_,_,opt=build(c,dev,world)
    if grow:
        del net.model.layers[1]
        # Start from the same sampled first block and head as the full-depth control.
        regroup(net,opt)
    phase_N=sum(p.numel() for p in net.parameters())
    phase_F=estimate(dict(c,layers=len(net.model.layers)))
    work=0
    change=None
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    sync()
    start=time.perf_counter()
    tab=Count3(stream.train,c['vocab'])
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
        z=observed(tab,x,y,neural,i,V['gate'])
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
        work+=phase_F*C['batch']
        if grow and i==C['cut']:
            opt.zero_grad(set_to_none=True)
            change=insert(net,opt,dev,i)
            phase_F=estimate(c)
        if i%P['interval']:continue
        mix,nn=score(*ends,i)
        obs=ppl(mix)
        hist.append(dict(step=i,ppl=obs,neural=ppl(nn),loss=val.item(),elapsed=time.perf_counter()-start))
        hits=hits+1 if max(obs)<=C['goal'] else 0
        if hits==P['confirmations']:
            require(not grow or change is not None,'crossed before growth; trial not comparable')
            break
    mid,_=score(*blocks([V['blind_center_start']]),i)
    center=float(np.exp(-np.log(mid.astype(np.float64)).mean()))
    if grow:
        extra=net.model.layers[1]
        change['new_clock']=int(opt.state[extra.mlp.down_proj.weight]['step'].item())
        change['updated']=bool(extra.mlp.down_proj.weight.count_nonzero() and extra.self_attn.o_proj.weight.count_nonzero())
        require(change['new_clock']==i-C['cut'] and change['updated'],'new block did not train')
    # Open external panels only AFTER a frozen terminal step. No feedback to the trainer.
    terminal=i
    require(sha(a.panels/'manifest.json')==PANEL,'unrecognized test corpus')
    endscores={}
    def summarize(q):
        l=-np.log(q.astype(np.float64)).reshape(4,-1).mean(1)     # [4] segment mean NLL
        return dict(nll=l.tolist(),ppl=float(np.exp(l.mean())))
    for key,item in read(a.panels/'manifest.json')['books'].items():
        dest=a.panels/(key+'.bin')
        require(sha(dest)==item['sha256'],'test input changed')
        raw=np.fromfile(dest,dtype='<u4').astype(np.int64).reshape(4,4097)
        xx=raw[:,:-1].reshape(-1,128).copy()                      # [128,128]
        yy=raw[:,1:].reshape(-1,128).copy()                        # [128,128]
        z,q=score(xx,yy,terminal)
        endscores[key]=dict(system=summarize(z),neural=summarize(q),
                        count=summarize(tab.score(xx,yy)))
    # Fixed-length latency sample, includes EOS positions so the two arms get exactly equal work.
    ids=[1]
    net.eval()
    t=time.perf_counter()
    with torch.inference_mode(),amp(c,dev):
        for _ in range(P['generated_ids']):
            z=torch.tensor([ids],device=dev,dtype=torch.long)
            q=net(z)[0,-1].float().softmax(-1).cpu().numpy()
            prob=next_distribution(tab,ids,q,i,V['gate'])
            ids.append(int(prob.argmax()))
    sync()
    decode_time=time.perf_counter()-t
    path=a.out/f'{a.seed}-{a.arm}.safetensors'
    save_file(net.state_dict(),str(path))
    record=dict(protocol=LOCK,panels=PANEL,books=endscores,checkpoint=sha(path),
          confirm=hits==C['confirmations'],train_sha=stream.sha,lookup_bytes=tab.nbytes(),
          parameters=sum(p.numel() for p in net.parameters()),torch_threads=torch.get_num_threads(),
          runtime=dict(python=platform.python_version(),os=platform.system(),numpy=np.__version__,cpu=platform.machine()),
          rss_endpoint=psutil.Process().memory_info().rss,
          gpu_peak=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
          gpu_reserved=torch.cuda.max_memory_reserved(dev) if dev.type=='cuda' else None,
          seed=a.seed,arm=a.arm,device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',
          torch=str(torch.__version__),cuda=torch.version.cuda,config=c,history=hist,step=i,center=center,
          index_s=build_s,train_F=work,initial_parameters=phase_N,transition=change,decode_s=decode_time,decode_steps=len(ids)-1,
          count_only=ppl(tab.score(*ends)),
          hashes={n:sha(n) for n in SOURCES})
    print(json.dumps(record,allow_nan=False))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--panels',type=Path,required=True)
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--arm',choices=list(C['arms']))
    ap.add_argument('--seed',type=int,choices=C['seeds'])
    a=ap.parse_args()
    if a.arm:
        if a.seed is None:ap.error('seed needed')
        child(a)
        return
    require(sha(a.panels/'manifest.json')==PANEL,'wrong panels')
    a.out.mkdir(exist_ok=False,parents=True)
    for seed,order in zip(C['seeds'],C['order'],strict=True):
        for arm in order:
            cmd=[sys.executable,__file__,'--out',str(a.out),'--panels',str(a.panels),
                 '--arm',arm,'--seed',str(seed),'--data',str(a.data),'--device',a.device]
            env=dict(os.environ,PYTHONHASHSEED=str(seed),OMP_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            start=time.perf_counter_ns()
            out=subprocess.check_output(cmd,env=env)
            end=time.perf_counter_ns()
            rec=json.loads(out)
            rec.update(wall_s=(end-start)/1e9,start_ns=start,end_ns=end)
            (a.out/f'{seed}-{arm}.json').write_text(json.dumps(rec,allow_nan=False,indent=2))
            print(seed,arm,'terminal',rec['step'],'confirmed',rec['confirm'],'seconds',round(rec['wall_s'],3),flush=True)
if __name__=='__main__':main()
