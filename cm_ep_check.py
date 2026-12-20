"""Two-process correctness check on a reduced MoE; no CUDA or production traffic.

Default is a CPU-only test transport using a local FileStore. It exercises the
same torch.distributed.nn.functional all_to_all_single autograd nodes as the
real reference. --backend gloo asks Torch for native Gloo and never falls back.
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cm_experts import HybridLM
from cm_plan import load, guard

LIMIT=timedelta(seconds=40)
SEED=7310
BOUND={'nll':2e-6,'gradient':2e-6,'parameter':2e-5,'logits':1e-4,'moment':2e-6}

class LocalFiles(dist.ProcessGroup):
    """Blocking split exchange and SUM for exactly two CPU test workers.

    A byte buffer is exchanged per sender/receiver, with an independent
    size and dtype header to catch disagreement. Not a performance backend.
    """
    def __init__(self,rank,folder):
        super().__init__(rank,2)
        self.files=dist.FileStore(str(folder/'shared'),2)
        self.files.set_timeout(LIMIT)
        self.seq=0
        self.a2a=0
        self.reduces=0

    def next_id(self,kind):
        self.seq+=1
        return f'{self.seq}-{kind}'

    def write(self,key,tensor):
        guard(tensor.device.type=='cpu','CPU only')
        a=tensor.detach().contiguous().numpy()
        self.files.set(key,f'{a.dtype.str} {a.shape}\n'.encode()+a.tobytes())

    def read(self,key,dst):
        header,data=self.files.get(key).split(b'\n',1)
        a=dst.detach().numpy()
        guard(header==f'{a.dtype.str} {a.shape}'.encode() and len(data)==a.nbytes,'wire shape/dtype')
        if a.nbytes:
            dst.copy_(torch.frombuffer(bytearray(data),dtype=dst.dtype).reshape_as(dst))

    @torch.no_grad()
    def alltoall_base(self,output,source,recv,send,opts):
        guard(not opts.asyncOp,'blocking mode required')
        self.a2a+=1
        tag=self.next_id('exchange')
        if not send:
            guard(len(source)%2==0,'nondivisible equal send')
            send=[len(source)//2]*2
        if not recv:
            guard(len(output)%2==0,'nondivisible equal receive')
            recv=[len(output)//2]*2
        guard(len(send)==len(recv)==2,'invalid split size')
        for j,x in enumerate(source.split(send)):
            self.write(f'{tag}-{self.rank()}-{j}',x)
        for j,y in enumerate(output.split(recv)):
            self.read(f'{tag}-{j}-{self.rank()}',y)

    @torch.no_grad()
    def allreduce(self,tensors,opts):
        guard(len(tensors)==1 and opts.reduceOp==dist.ReduceOp.SUM and not opts.asyncOp,'only blocking SUM')
        self.reduces+=1
        tag=self.next_id('sum')
        x=tensors[0]
        self.write(f'{tag}-{self.rank()}',x)
        other=torch.empty_like(x)
        self.read(f'{tag}-{1-self.rank()}',other)
        x.add_(other)

def global_name(local,rank):
    return re.sub(r'\.routed\.(\d+)\.',lambda m:f'.routed.{4*rank+int(m[1])}.',local)

def compare(a,b,kind,stats):
    guard(a.shape==b.shape and a.dtype==b.dtype,kind+' shape or dtype')
    error=(a.detach()-b.detach()).abs().max().item()
    guard(error<=BOUND[kind],f'{kind} failed {error} > {BOUND[kind]}')
    stats[kind]=max(stats.get(kind,0.),error)

def experiment(rank,group,k,empty):
    torch.manual_seed(SEED+k+100*int(empty))
    cfg=load()
    c={**cfg['common'],**cfg['conditional'],'layers':6,'d':64,'heads':4,'kv':2,
       'ff':128,'expert_ff':32,'experts':8,'top_k':k,'seq':16,'window':8,
       'tile':4,'vocab':128,'ce_chunk':16,'recompute':True}
    full=HybridLM(c).to(device='cpu',dtype=torch.float32)
    if empty:
        # A tie sends all routes to owner 0. Owner 1 still has local input.
        with torch.no_grad():
            for block in full.layers:
                if block.is_sparse:block.mlp.router.weight.zero_()
    local=HybridLM(c,group).to(device='cpu',dtype=torch.float32)
    whole=full.state_dict()
    local.load_state_dict({s:whole[global_name(s,rank)] for s in local.state_dict()})
    originals=dict(full.named_parameters())
    opt,shard_opt=[torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95),eps=1e-8,
                                   weight_decay=.1,foreach=False) for m in (full,local)]
    ids=torch.randint(c['vocab'],(3,17),dtype=torch.long,device='cpu')     # [3,T+1]
    cut=slice(0,1) if rank==0 else slice(1,3)
    shard=ids[cut]                                                         # [1 or 2,T+1]
    loss,counts=full(ids[:,:-1],ids[:,1:])                                 # [], [5,8]
    parts,partial=local(shard[:,:-1],shard[:,1:])                           # [], [5,8]
    # Unequal local batches require token weighting BEFORE backward.
    parts=parts*(shard.size(0)/ids.size(0))
    totals=partial.clone()
    dist.all_reduce(totals,group=group)
    nll=parts.detach().clone()
    dist.all_reduce(nll,group=group)
    stats={}
    compare(loss,nll,'nll',stats)
    guard(torch.equal(totals,counts) and torch.all(totals.sum(1)==3*16*k).item(),'count mismatch')
    owners=totals.reshape(5,2,4).sum((0,2)).tolist()                        # [owners]
    guard((owners[1]==0)==empty and owners[0]>0,'unexpected dispatch')
    loss.backward()
    parts.backward()
    grads=unselected=0
    for name,p in local.named_parameters():
        origin=originals[global_name(name,rank)]
        if '.routed.' not in name:
            guard(p.grad is not None,'missing replica gradient')
            dist.all_reduce(p.grad,group=group)
        guard((origin.grad is None)==(p.grad is None),'missing gradient '+name)
        if p.grad is None:
            unselected+=1
        else:
            compare(origin.grad,p.grad,'gradient',stats)
            grads+=1
    opt.step()
    shard_opt.step()
    full.update_bias(counts)
    local.update_bias(partial,group)
    for name,p in local.named_parameters():
        origin=originals[global_name(name,rank)]
        compare(origin,p,'parameter',stats)
        guard((origin in opt.state)==(p in shard_opt.state),'wrong Adam state ownership')
        if p in shard_opt.state:
            for key in ['step','exp_avg','exp_avg_sq']:
                compare(opt.state[origin][key],shard_opt.state[p][key],'moment',stats)
    for name,p in local.named_buffers():
        guard(torch.equal(p,dict(full.named_buffers())[name]),'feedback drift '+name)
    full.eval()
    local.eval()
    with torch.no_grad():
        ref,freq=full(ids[:,:-1])                                         # [3,T,V], [5,8]
        logits,check=local(shard[:,:-1])                                  # [1 or 2,T,V], [5,8]
        dist.all_reduce(check,group=group)
        guard(torch.equal(check,freq),'post-step histogram mismatch')
        compare(ref[cut],logits,'logits',stats)
    return dict(k=k,forced_empty=empty,inputs=len(shard)*16,owners=owners,gradient_tensors=grads,
                inactive_tensors=unselected,nll_full=loss.item(),nll_merged=nll.item(),max_abs=stats)

def worker(rank,backend,tmp):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=Path(tmp)
    if backend=='files':
        group=LocalFiles(rank,folder)
    else:
        dist.init_process_group('gloo',init_method=(folder/'rdv').as_uri(),world_size=2,rank=rank,timeout=LIMIT)
        group=dist.group.WORLD
    try:
        cases=[experiment(rank,group,k,empty) for k in [2,4] for empty in [False,True]]
        result=dict(rank=rank,pid=os.getpid(),cases=cases)
        if backend=='files':
            result.update(exchanges=group.a2a,sums=group.reduces)
        (folder/f'{rank}.json').write_text(json.dumps(result,allow_nan=False))
    finally:
        if backend=='gloo':dist.destroy_process_group()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',choices=['files','gloo'],default='files')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker,args=(args.backend,tmp),nprocs=2,join=True)
        ranks=[json.loads((Path(tmp)/f'{i}.json').read_text()) for i in [0,1]]
    guard(len({r['pid'] for r in ranks})==2,'processes not distinct')
    for a,b in zip(ranks[0]['cases'],ranks[1]['cases'],strict=True):
        guard(a['owners']==b['owners'] and a['inputs']+b['inputs']==48,'cross-rank disagreement')
    sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
             ['cm_ep_check.py','cm_experts.py','model.py','cfg/cm-70b.json','cm_plan.py']}
    r=dict(scope='reduced_CPU_algebra',device='cpu',dtype='float32',backend=args.backend,seed=SEED,
           torch=torch.__version__,hardware70B=False,booked_multiplier=1.,tolerance=BOUND,source=sources,ranks=ranks)
    data=json.dumps(r,allow_nan=False,indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        with args.out.open('x',encoding='utf8') as out:out.write(data+'\n')
    print(data)

if __name__=='__main__':main()
