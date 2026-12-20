"""Atomic local/shared filesystem snapshot. Validate manifest against a trusted copy before transport."""
from pathlib import Path
import json,hashlib,os,random
import torch, numpy as np
import torch.distributed as dist
from safetensors.torch import save_file,load_file

def hashfile(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def local(t):
    return t.to_local() if hasattr(t,'to_local') else t
def sync():
    if dist.is_initialized(): dist.barrier()
def atomic(p,body):
    p=Path(p)
    q=p.with_suffix(p.suffix+'.tmp')
    with q.open('wb') as f:
        f.write(body.encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(q,p)
def write(p,obj):
    atomic(p,json.dumps(obj,sort_keys=True,allow_nan=False,indent=2))
def manifest(p,verify=True):
    p=Path(p)
    if hashfile(p/'index.json')!=(p/'COMMITTED').read_text().strip(): raise ValueError('index checksum')
    d=json.loads((p/'index.json').read_text())
    if d['schema']!=1: raise ValueError('schema')
    if verify:
        for n,h in d['files'].items():
            if Path(n).name!=n or hashfile(p/n)!=h: raise ValueError('shard checksum '+n)
    return d
def save(p,model,opt,c,state,rank,world,kind,data_sha):
    p=Path(p)
    if rank==0: p.mkdir(parents=True,exist_ok=False)
    sync()
    ts={'cpu_rng':torch.get_rng_state()}
    if torch.cuda.is_available() and next(model.parameters()).is_cuda: ts['cuda_rng']=torch.cuda.get_rng_state()
    catalog={}
    for n,v in model.named_parameters():
        ts['model.'+n]=local(v.detach()).cpu().contiguous()        # [local rows,...]
        catalog[n]=dict(shape=list(v.shape),dtype=str(v.dtype))
        for k,t in opt.state.get(v,{}).items():
            ts['adam.'+k+'.'+n]=local(t.detach()).cpu().contiguous() # scalar or shard
    path=p/f'r{rank:05}.safetensors'
    save_file(ts,str(path)+'.tmp',metadata={'format':'pt'})
    os.replace(str(path)+'.tmp',path)
    rng=np.random.get_state()
    write(p/f'r{rank:05}.json',{'random':random.getstate(),'numpy':[rng[0],rng[1].tolist(),*rng[2:]],'hash':hashfile(path)})
    sync()
    if rank==0:
        files={}
        for r in range(world):
            stem=f'r{r:05}'
            q=p/(stem+'.json')
            files[q.name]=hashfile(q)
            files[stem+'.safetensors']=json.loads(q.read_text())['hash']
        idx=dict(schema=1,torch=str(torch.__version__),kind=kind,world=world,axis=0 if kind=='fsdp2' else None,
                 catalog=catalog,config=c,state=state,data=data_sha,files=files)
        write(p/'index.json',idx)
        atomic(p/'COMMITTED',hashfile(p/'index.json'))
    sync()
def tuples(x):
    return tuple(tuples(i) for i in x) if isinstance(x,list) else x
@torch.no_grad()
def restore(p,model,opt,c,rank,world,kind,data_sha):
    p=Path(p)
    idx=manifest(p,False)
    if (idx['config'],idx['world'],idx['kind'],idx['data'],idx['torch'])!=(c,world,kind,data_sha,str(torch.__version__)):
        raise ValueError('resume metadata mismatch')
    stem=f'r{rank:05}'
    for ext in ('.json','.safetensors'):
        if hashfile(p/(stem+ext))!=idx['files'][stem+ext]: raise ValueError('shard checksum')
    t=load_file(str(p/(stem+'.safetensors')),device='cpu')
    for n,v in model.named_parameters():
        dst=local(v.detach())                                    # [local rows,...]
        src=t['model.'+n]                                        # [local rows,...]
        if dst.shape!=src.shape or dst.dtype!=src.dtype: raise ValueError(n)
        dst.copy_(src)
        opt.state.pop(v,None)
        if idx['state']['step']>0:
            q=opt.state[v]
            q['step']=t['adam.step.'+n].clone()                 # [] CPU
            for k in ('exp_avg','exp_avg_sq'):
                q[k]=torch.empty_like(v)                         # DTensor or Tensor
                local(q[k]).copy_(t['adam.'+k+'.'+n])
    d=json.loads((p/(stem+'.json')).read_text())
    random.setstate(tuples(d['random']))
    z=d['numpy']
    np.random.set_state((z[0],np.array(z[1],np.uint32),*z[2:]))
    torch.set_rng_state(t['cpu_rng'])
    if 'cuda_rng' in t: torch.cuda.set_rng_state(t['cuda_rng'])
    sync()
    return idx['state']

