import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, math, random, json, time, statistics, sys, platform, hashlib
from contextlib import nullcontext
from pathlib import Path
import numpy as np, torch, psutil
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
from safetensors.torch import save_file
from model import LM
from ckpt import save,restore,hashfile,sync,local,write

def setup(c,device,threads):
    w=int(os.environ.get('WORLD_SIZE','1'))
    rank=int(os.environ.get('RANK','0'))
    if w!=c['world']: raise ValueError('WORLD_SIZE != config.world')
    cuda=device=='cuda'
    dev=torch.device('cuda',int(os.environ.get('LOCAL_RANK','0'))) if cuda else torch.device('cpu')
    if cuda:
        torch.cuda.set_device(dev)
        if c['bf16'] and not torch.cuda.is_bf16_supported(): raise ValueError('BF16 unavailable')
    elif c['bf16']: raise ValueError('this BF16 profile requires CUDA')
    torch.set_num_threads(threads)
    det=c['deterministic']
    if det and cuda:
        os.environ['NCCL_ALGO']='Ring'
        os.environ['NCCL_PROTO']='Simple'
        if os.environ['CUBLAS_WORKSPACE_CONFIG']!=':4096:8': raise ValueError('cuBLAS workspace')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if w>1: dist.init_process_group(backend='nccl' if cuda else 'gloo')
    seed=c['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda: torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(det,warn_only=False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=det
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return dev,w,rank
def build(c,dev,w):
    base=LM(c).float()                                          # FP32 master weights
    if w>1 and dev.type=='cuda':
        mp=MixedPrecisionPolicy(param_dtype=torch.bfloat16 if c['bf16'] else torch.float32,reduce_dtype=torch.float32)
        for layer in base.model.layers:
            fully_shard(layer,mp_policy=mp,reshard_after_forward=True)
        fully_shard(base,mp_policy=mp,reshard_after_forward=True)
        net,kind=base,'fsdp2'
    else:
        base.to(device=dev,dtype=torch.float32)
        net,kind=(DistributedDataParallel(base),'ddp') if w>1 else (base,'single')
    groups=[{'params':[v for v in base.parameters() if (v.ndim>=2)==decay],
             'weight_decay':c['wd'] if decay else 0.} for decay in [True,False]]
    opt=torch.optim.AdamW(groups,lr=c['lr'],betas=(c['beta1'],c['beta2']),eps=c['adam_eps'],foreach=False,fused=False)
    return base,net,kind,opt

def schedule(c,i):
    if i<=c['warm']: return c['lr']*i/c['warm']
    z=(i-c['warm'])/(c['steps']-c['warm'])
    return c['lr']*(c['min_ratio']+(1-c['min_ratio'])*.5*(1+math.cos(math.pi*z)))
class Stream:
    def __init__(self,root,c):
        self.c=c
        meta=json.loads((root/'meta.json').read_text())
        if (meta['mode'],meta['vocab'])!=(c['mode'],c['vocab']): raise ValueError('wrong data')
        self.sha=meta['sha256']
        for n,h in self.sha.items():
            if hashfile(root/n)!=h: raise ValueError('data checksum '+n)
        self.train=np.memmap(root/'train.bin',mode='r',dtype='<u4')
        self.valid=np.memmap(root/'valid.bin',mode='r',dtype='<u4')
        self.n=(len(self.train)-1)//c['seq']
        if self.n<c['world']*c['micro']*c['accum']: raise ValueError('train < global batch')
        if len(self.valid)<=c['eval_batches']*c['world']*c['micro']*c['seq']: raise ValueError('short eval')
        self.epochs={}
    def pos(self,j):
        ep,x=divmod(j,self.n)
        if ep not in self.epochs:
            g=random.Random(self.c['seed']+ep*100003)
            a=g.randrange(1,self.n)
            while math.gcd(a,self.n)!=1: a=g.randrange(1,self.n)
            self.epochs[ep]=(a,g.randrange(self.n))
        a,b=self.epochs[ep]
        return (a*x+b)%self.n
    def batch(self,which,j,r,dev):
        m,s,w=self.c['micro'],self.c['seq'],self.c['world']
        a=getattr(self,which)                                    # [N]
        u=(j*w+r)*m
        ids=[self.pos(t) if which=='train' else t for t in range(u,u+m)]
        z=np.stack([a[i*s:i*s+s+1] for i in ids])                # [B,T+1]
        t=torch.as_tensor(z.astype(np.int64),device=dev)         # [B,T+1] int64
        return t[:,:-1],t[:,1:]                                 # [B,T],[B,T]
def avg(t,w):
    if w>1:
        dist.all_reduce(t)
        t.div_(w)
    return t.item()
def amp(c,dev):
    return torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=c['bf16'],cache_enabled=False)
@torch.no_grad()
def evaluate(net,stream,dev,c,w,rank):
    net.eval()
    z=torch.zeros((),device=dev,dtype=torch.float64)
    for j in range(c['eval_batches']):
        x,y=stream.batch('valid',j,rank,dev)                     # [B,T]
        with amp(c,dev): z.add_(net(x,y).double())                # []
    net.train()
    return avg(z/c['eval_batches'],w)
def event(s,loss,gn,c):
    hist=s['hist']
    med=statistics.median(hist) if hist else 0.
    mad=statistics.median(abs(x-med) for x in hist) if hist else 0.
    limit=med+max(.5,.2*med,8*1.4826*mad)
    bad=not math.isfinite(loss+gn) or (len(hist)>=20 and loss>limit) or gn>100*c['clip']
    s['recent']=(s['recent']+[int(bad)])[-10:]
    if bad:
        s['scale']=max(.125,s['scale']*.5)
        s['cool']=20
        return 'rollback' if sum(s['recent'])>=3 else 'skip'
    s['hist']=(hist+[loss])[-50:]
    s['norms']=(s['norms']+[gn])[-50:]
    if s['cool']>0: s['cool']-=1
    elif s['scale']<1: s['scale']=min(1.,s['scale']*1.05)
    return 'update'
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--config',default='cfg/cpu.json')
    arg.add_argument('--data',type=Path,default=Path('data'))
    arg.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    arg.add_argument('--out',type=Path,required=True)
    arg.add_argument('--resume',type=Path)
    arg.add_argument('--until',type=int)
    arg.add_argument('--threads',type=int,default=2)
    arg.add_argument('--probe',action='store_true')
    arg.add_argument('--inject',default='')
    arg.add_argument('--profile',action='store_true')
    a=arg.parse_args()
    c=json.loads(Path(a.config).read_text())
    dev,w,r=setup(c,a.device,a.threads)
    out=a.out
    if r==0: out.mkdir(exist_ok=False,parents=True)
    sync()
    stream=Stream(a.data,c)
    base,net,kind,opt=build(c,dev,w)
    nt=c['micro']*c['seq']*w*c['accum']
    if c['steps']!=math.ceil(c['budget']/nt): raise ValueError('check budget')
    stop=a.until or c['steps']
    if not 1<=stop<=c['steps']: raise ValueError('until')
    s=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.,rollbacks=0)
    if a.resume: s=restore(a.resume,base,opt,c,r,w,kind,stream.sha)
    if s['step']>=stop: raise ValueError('stop <= restored step')
    latest=a.resume
    proc=psutil.Process()
    def emit(**fields):
        if r==0:
            with (out/'trace.jsonl').open('a') as f: print(json.dumps(fields,allow_nan=False),file=f)
            if fields['event']!='train' or fields['step']%100==0: print(json.dumps(fields),flush=True)
    if a.probe and (w!=1 or c['vocab']!=1024): raise ValueError('probe for fixture only')
    if a.inject and c['mode']!='books': raise ValueError('fixture only')
    faults=set(int(t) for t in a.inject.split(',') if t)
    if r==0:
        write(out/'run.json',dict(args=sys.argv,torch=str(torch.__version__),python=sys.version,
            device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.machine(),
            threads=torch.get_num_threads(),kind=kind,world=w,config=c,sha=stream.sha,
            params=sum(v.numel() for v in base.parameters()),cuda=torch.version.cuda,
            source={n:hashfile(n) for n in ['train.py','model.py','ckpt.py']}))
    def check():
        z=evaluate(net,stream,dev,c,w,r)
        if not math.isfinite(z): raise RuntimeError('eval invalid')
        emit(event='eval',step=s['step'],val=z,ppl=math.exp(z))
    check()
    if dev.type=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tic=time.perf_counter()
    start=s['step']
    total=0.
    prof=None
    if a.profile:
        prof=torch.profiler.profile(schedule=torch.profiler.schedule(wait=2,warmup=2,active=5,repeat=1),
                 on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out/'trace'),worker_name=f'rank{r}'),record_shapes=True)
        prof.start()
    while s['step']<stop:
        t0=time.perf_counter()
        i=s['step']+1
        lr=schedule(c,i)*s['scale']
        for g in opt.param_groups: g['lr']=lr
        opt.zero_grad(set_to_none=True)
        val=torch.zeros((),device=dev,dtype=torch.float32)
        for j in range(c['accum']):
            x,y=stream.batch('train',s['cursor']*c['accum']+j,r,dev) # [B,T]
            last=j==c['accum']-1
            ctx=net.no_sync() if kind=='ddp' and not last else nullcontext()
            with ctx:
                with amp(c,dev): loss=net(x,y)/c['accum']          # []
                val.add_(loss.detach().float())                    # []
                loss.backward()
        s['cursor']+=1
        value=avg(val,w)
        if s['cursor'] in faults: value=float('inf')
        cap=c['clip']
        if len(s['norms'])>=20: cap=max(.25*cap,min(cap,2*statistics.median(s['norms'])))
        norm=torch.nn.utils.clip_grad_norm_(base.parameters(),cap,foreach=False)
        gn=float(norm.full_tensor().item() if hasattr(norm,'full_tensor') else norm.item())
        act=event(s,value,gn,c)
        if act!='update':
            opt.zero_grad(set_to_none=True)
            emit(event=act,step=i,cursor=s['cursor'],value=value if math.isfinite(value) else None,
                 norm=gn if math.isfinite(gn) else None,scale=s['scale'])
            if act=='rollback':
                if not latest or s['rollbacks']>=2: raise RuntimeError('no safe restart')
                old=s
                s=restore(latest,base,opt,c,r,w,kind,stream.sha)
                s.update(cursor=old['cursor'],rollbacks=old['rollbacks']+1,recent=[],cool=20,scale=old['scale'])
                emit(event='restored',step=s['step'],cursor=s['cursor'])
            continue
        opt.step()
        s['step']=i
        if dev.type=='cuda': torch.cuda.synchronize()
        dt=time.perf_counter()-t0
        total+=dt
        emit(event='train',step=i,cursor=s['cursor'],loss=value,lr=lr,gn=gn,clip=cap,seconds=dt,
             tok_s=nt/dt,rss=proc.memory_info().rss,allocated=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
             reserved=torch.cuda.max_memory_reserved(dev) if dev.type=='cuda' else None)
        if prof is not None: prof.step()
        if a.probe and i%20==0:
            save_file({n:p.detach().cpu().contiguous() for n,p in base.named_parameters()},str(out/f'probe{i}.safetensors'))
        if i%c['eval_interval']==0 or i==stop: check()
        if i%c['save']==0 or i==stop:
            p=out/f'step{i:07d}-at{s["cursor"]:07d}'
            save(p,base,opt,c,s,r,w,kind,stream.sha)
            if not any(s['recent']) and s['cool']==0: latest=p
    if prof is not None: prof.stop()
    elapsed=time.perf_counter()-tic
    emit(event='finish',step=stop,wall=elapsed,update_seconds=total,net_tok_s=nt*(stop-start)/total,wall_tok_s=nt*(stop-start)/elapsed)
    if w>1: dist.destroy_process_group()
if __name__=='__main__': main()

