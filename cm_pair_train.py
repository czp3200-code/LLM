"""Same-size AdamW/Muon single-device trial, with a versioned resume format for both optimizers."""
import argparse,json,math,os,sys,time,statistics
from pathlib import Path
from cm_review import require
from cm_bare_cost import stats
from cm_direct import sha,read

def profile(scale,device):
    real=scale=='1b'
    require(real or scale=='fixture','invalid scale')
    require(not real or device=='cuda','1B trial uses the explicitly selected GPU')
    c=read('cfg/cm-1b-32k.json' if real else 'cfg/compact0.json')
    if not real:c.update(ff=192,lr=.005,seed=7350,micro=16,accum=1,save=100)
    c.update(kind='base',emb=2.,head=1.,hidden=1.5,bf16=device=='cuda')
    return c

def planner(c):
    x=stats(c,1,1)
    dense=x['params']-2*c['vocab']*c['d']-(2*c['layers']+1)*c['d']
    fraction=x['ns_matmul']/x['training_matmul']
    return dict(step=x,hidden=dense,adam_static_B=16*x['params'],mixed_static_B=16*x['params']-4*dense,
        adam_checkpoint_tensor_B=12*x['params'],mixed_checkpoint_tensor_B=12*x['params']-4*dense,
        extra_work_fraction=fraction,needed_step_reduction=1-1/(1+fraction),
        needed_step_reduction_for_2x=1-.5/(1+fraction),reserve_for_activations_unknown=True)

def make_opt(net,c,role):
    import torch
    from cm_spectral import Mixed
    require(role in ('adam','muon'),'role')
    if role=='muon':return Mixed(net,c,period=1,rate=c['hidden'])
    groups={'emb':[],'head':[],'hidden':[]}
    for k,p in net.named_parameters():
        tag='emb' if 'embed_tokens' in k else 'hidden' if p.ndim==2 and 'layers.' in k else 'head'
        groups[tag].append(p)
    return torch.optim.AdamW([dict(params=q,mult=c[t]) for t,q in groups.items()],lr=c['lr'],
         betas=(.9,.95),eps=1e-8,weight_decay=c['wd'],foreach=False,fused=False)

def source():
    return {f:sha(f) for f in ('cm_pair_train.py','cm_spectral.py','model.py','train.py','ckpt.py','cm_bare_cost.py')}
def contract(c,role,device,stream):
    import torch
    return dict(schema='cm-pair-1',config=c,role=role,source=source(),data=stream.sha,device=device,
                card=torch.cuda.get_device_name(0) if device=='cuda' else 'cpu',
                version=str(torch.__version__),cuda=torch.version.cuda)

def snapshot(out,model,opt,job,state):
    from ckpt import atomic,write
    from safetensors.torch import save_file
    import torch
    require(state['step']==state['cursor'] and state['step']>0,'nonclean boundary')
    d=out/f"step-{state['step']:07d}"
    d.mkdir(exist_ok=False)
    adam=getattr(opt,'adam',opt)
    mu=getattr(opt,'velocity',{})
    by_name={}
    files={}
    def store(name,tensors):
        f=d/name;temp=d/(name+'.tmp')
        save_file(tensors,str(temp))
        with temp.open('rb') as fd:os.fsync(fd.fileno())
        os.replace(temp,f)
        files[name]=sha_stream(f)
    for i,(n,p) in enumerate(model.named_parameters()):
        require(p.grad is None,'must save between updates')
        t={'parameter':p.detach().cpu().contiguous()}
        if p in mu:t['velocity']=mu[p].cpu().contiguous()
        else:
            for tag in ('step','exp_avg','exp_avg_sq'):
                t[tag]=adam.state[p][tag].cpu().contiguous()
            require(t['step'].item()==state['step'],'Adam time')
        require(all(torch.isfinite(z).all().item() for z in t.values()),'bad state')
        by_name[n]=f'p{i:04}.safetensors'
        store(by_name[n],t)
        del t
    rng={'cpu':torch.get_rng_state()}
    if job['device']=='cuda':rng['cuda']=torch.cuda.get_rng_state()
    store('rng.safetensors',rng)
    write(d/'index.json',dict(job=job,state=state,files=files,by_name=by_name))
    digest=sha_stream(d/'index.json')
    atomic(d/'COMMITTED',digest)
    return digest

def sha_stream(p):
    import hashlib
    with open(p,'rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def restore(d,anchor,model,opt,job):
    from safetensors.torch import load_file
    import torch
    require(anchor==sha_stream(d/'index.json')==(d/'COMMITTED').read_text().strip(),'anchor required')
    obj=read(d/'index.json')
    require(job==obj['job'],'source, runtime, model, data or optimizer changed')
    expected={n:f'p{i:04}.safetensors' for i,(n,_) in enumerate(model.named_parameters())}
    require(obj['by_name']==expected and set(obj['files'])==set(expected.values())|{'rng.safetensors'},'catalog mismatch')
    for key,h in obj['files'].items():
        p=d/key
        require(not p.is_symlink() and sha_stream(p)==h,'bad shard '+key)
    s=obj['state']
    require(0<s['step']==s['cursor']<=job['config']['steps'],'cursor mismatch')
    adam=getattr(opt,'adam',opt)
    mu=getattr(opt,'velocity',{})
    with torch.no_grad():
        for n,p in model.named_parameters():
            t=load_file(str(d/expected[n]),device='cpu')
            keys={'parameter','velocity'} if p in mu else {'parameter','step','exp_avg','exp_avg_sq'}
            require(set(t)==keys,'optimizer state missing')
            for tag,z in t.items():
                require(z.dtype==torch.float32 and z.shape==(() if tag=='step' else p.shape) and
                        torch.isfinite(z).all().item(),'invalid state')
            p.copy_(t['parameter'])
            if p in mu:mu[p].copy_(t['velocity'])
            else:
                require(t['step'].item()==s['step'],'Adam clock')
                adam.state[p]=dict(step=t['step'].clone(),exp_avg=t['exp_avg'].to(p.device,copy=True),
                                   exp_avg_sq=t['exp_avg_sq'].to(p.device,copy=True))
    if hasattr(opt,'n'):opt.n=s['step']
    rng=load_file(str(d/'rng.safetensors'))
    torch.set_rng_state(rng['cpu'])
    if job['device']=='cuda':torch.cuda.set_rng_state(rng['cuda'])
    return s

def fit(a):
    from train import Stream,setup,amp,schedule,event,evaluate
    from model import LM
    import torch
    import shutil
    start=time.perf_counter()
    c=profile(a.scale,a.device)
    require(a.until<=c['steps'] and a.until>=1,'stop outside schedule')
    if a.scale=='1b':
        from cm_machine import hardware,require_3090
        require_3090(hardware())
    dev,w,rank=setup(c,a.device,2)
    require((w,rank)==(1,0),'single device only')
    stream=Stream(a.data,c)
    need={'train.bin','valid.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json'}
    require(need.issubset(stream.sha),'incomplete input metadata')
    batch=c['seq']*c['micro']*c['accum']
    if a.scale=='1b':
        require(len(stream.train)>batch*a.until and len(stream.valid)>c['eval_batches']*c['micro']*c['seq'],'insufficient non-repeated tokens')
        require(a.output_on_disk,'1B writes resumable checkpoints, enable --output-on-disk')
    else:
        require(stream.sha==read('evidence/prepare.log')['sha256'],'wrong fixture')
    job=contract(c,a.arm,a.device,stream)
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    net=LM(c).to(device=dev,dtype=torch.float32)
    require(sum(v.numel() for v in net.parameters())==planner(c)['step']['params'],'parameter count')
    opt=make_opt(net,c,a.arm)
    state=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.)
    if a.resume:state=restore(a.resume,a.anchor,net,opt,job)
    require(state['step']<a.until,'no remaining updates')
    a.out.mkdir(parents=True,exist_ok=False)
    if a.output_on_disk:
        size=planner(c)['adam_checkpoint_tensor_B' if a.arm=='adam' else 'mixed_checkpoint_tensor_B']
        amount=math.ceil(a.until/c['save'])-state['step']//c['save']
        require(shutil.disk_usage(a.out).free>size*amount*1.08,'insufficient checkpoint space')
    def emit(**d):
        with (a.out/'events.jsonl').open('a') as fp:print(json.dumps(d,allow_nan=False),file=fp)
        if d['event']!='step':print(json.dumps(d,allow_nan=False),flush=True)
    (a.out/'contract.json').write_text(json.dumps(job,indent=2))
    first=state['step']
    initial=evaluate(net,stream,dev,c,w,rank)
    emit(event='start',step=first,nll=initial,arm=a.arm,device=a.device)
    elapsed=0.
    while state['step']<a.until:
        t=time.perf_counter()
        i=state['step']+1
        for group in opt.param_groups:group['lr']=schedule(c,i)*group['mult']
        opt.zero_grad(set_to_none=True)
        value=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(c['accum']):
            x,y=stream.batch('train',state['cursor']*c['accum']+j,0,dev)  # [micro,seq]
            with amp(c,dev):loss=net(x,y)/c['accum']
            loss.backward()
            value+=loss.detach().float()
        cap=1. if len(state['norms'])<20 else max(.25,min(1.,2*statistics.median(state['norms'])))
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        action=event(state,value.item(),grad,c)
        if action!='update':
            emit(event='invalidated',reason=action,step=i)
            raise RuntimeError('paired trial stopped on spike; no credit for skipped updates')
        opt.step()
        opt.zero_grad(set_to_none=True)
        if a.device=='cuda':torch.cuda.synchronize(dev)
        state.update(step=i,cursor=i)
        dt=time.perf_counter()-t
        elapsed+=dt
        emit(event='step',step=i,nll=value.item(),grad=grad,lr=schedule(c,i),seconds=dt)
        if i%c['eval_interval']==0 or i==a.until:
            val=evaluate(net,stream,dev,c,w,rank)
            emit(event='eval',step=i,nll=val,ppl=math.exp(val))
        if a.output_on_disk and (i%c['save']==0 or i==a.until):
            h=snapshot(a.out,net,opt,job,state)
            emit(event='snapshot',step=i,sha256=h)
    emit(event='finish',step=a.until,elapsed=time.perf_counter()-start,train_tok_s=(a.until-first)*batch/elapsed,
         peak_allocated=torch.cuda.max_memory_allocated(dev) if a.device=='cuda' else None,
         peak_reserved=torch.cuda.max_memory_reserved(dev) if a.device=='cuda' else None)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--plan',action='store_true')
    arg.add_argument('--scale',choices=['fixture','1b'],default='fixture')
    arg.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    arg.add_argument('--arm',choices=['adam','muon'],default='muon')
    arg.add_argument('--out',type=Path)
    arg.add_argument('--data',type=Path,default=Path('data'))
    arg.add_argument('--until',type=int,default=100)
    arg.add_argument('--output-on-disk',action='store_true')
    arg.add_argument('--resume',type=Path)
    arg.add_argument('--anchor')
    a=arg.parse_args()
    if a.plan:print(json.dumps(planner(profile(a.scale,'cuda' if a.scale=='1b' else a.device)),indent=2))
    elif not a.out:arg.error('--out is required')
    else:fit(a)
