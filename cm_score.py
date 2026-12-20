"""Measure a frozen single-rank model with and without train-only conditional lookup.
Model and optimizer states are never altered. No validation targets are stored in the index.
"""
import argparse,hashlib,json,math,time
from pathlib import Path
from time import perf_counter as now
import numpy as np
import torch
from safetensors import safe_open
from ckpt import manifest,hashfile
from train import setup,amp
from model import LM
from sparse import Sparse
from cm_policy import observed,greedy

def guard(ok,msg):
    if not ok:raise ValueError(msg)

def validate_scope(meta,permit,limit):
    if meta['mode']=='books':
        guard(meta['sha256']==json.loads(Path('evidence/prepare.log').read_text())['sha256'],'unexpected books')
        return
    guard(meta['mode']=='reviewed' and permit is not None,'separate rights for lookup required')
    scope=json.loads(permit.read_text())
    guard(scope.get('review')=='approved' and scope.get('rights_id') and scope.get('purpose')=='internal_retrieval',
          'insufficient retrieval rights metadata')
    guard(scope.get('train_sha256')==meta['sha256']['train.bin'] and scope.get('max_prefix_tokens',0)>=limit,'permit scope mismatch')
    guard(scope.get('split_verified') is True and scope.get('withdrawal_checked') is True,'lookup governance missing')
@torch.inference_mode()
def main():
    ag=argparse.ArgumentParser()
    ag.add_argument('--snapshot',type=Path,required=True)
    ag.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ag.add_argument('--data',type=Path,default=Path('data'))
    ag.add_argument('--permit',type=Path)
    ag.add_argument('--limit',type=int,default=4000000)
    ag.add_argument('--windows',type=int,default=8)
    a=ag.parse_args()
    start=now()
    doc=manifest(a.snapshot,True)
    c=doc['config']
    guard(doc['world']==1 and doc['kind']=='single' and c['world']==1,'single rank weights required')
    guard(c['d']<=2048 and c['layers']<=18 and c['vocab']<=65536,'this scorer is limited to single-device profiles')
    guard(3<=a.limit<=4000000 and 1<=a.windows<=512,'scoring extent')
    meta=json.loads((a.data/'meta.json').read_text())
    guard(meta['sha256']==doc['data'] and meta['vocab']==c['vocab'] and meta['mode']==c['mode'],'wrong corpus')
    guard(set(meta['sha256'])=={'tokenizer.json','special_tokens_map.json','tokenizer_config.json','train.bin','valid.bin'},'file set')
    for name,h in meta['sha256'].items():guard(hashfile(a.data/name)==h,'corpus hash')
    t=min(a.limit,meta['train_tokens'])
    validate_scope(meta,a.permit,t)
    dev,_,_=setup(c,a.device,2)
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    net=LM(c).eval()
    with safe_open(str(a.snapshot/'r00000.safetensors'),framework='pt',device='cpu') as f:
        guard({n[6:] for n in f.keys() if n.startswith('model.')}==set(net.state_dict()),'keys')
        for n,w in net.named_parameters():
            state=f.get_tensor('model.'+n)
            guard(w.shape==state.shape and w.dtype==state.dtype,'tensor mismatch')
            w.copy_(state)
    net.to(dev)
    def sync():
        if a.device=='cuda':torch.cuda.synchronize(dev)
    sync()
    train=np.memmap(a.data/'train.bin',dtype='<u4',mode='r')
    valid=np.memmap(a.data/'valid.bin',dtype='<u4',mode='r')
    guard(len(train)==meta['train_tokens'] and len(valid)==meta['valid_tokens'],'token count mismatch')
    N=a.windows*c['seq']
    guard(len(valid)>N,'insufficient independent validation tokens')
    tic=now()
    index=Sparse(train[:t],c['vocab'])
    build_s=now()-tic
    cfg=json.loads(Path('cfg/cm-v2.json').read_text())
    progress=doc['state']['step']/c['steps']*cfg['train_cap']
    total=np.zeros(4,np.float64)
    neural_s=lookup_s=0.
    for i in range(a.windows):
        z=valid[i*c['seq']:(i+1)*c['seq']+1].astype(np.int64)[None,:]
        x,y=z[:,:-1],z[:,1:]                                             # [1,T]
        tic=now()
        with amp(c,dev):
            h=net.model(torch.from_numpy(x).to(dev))                       # [1,T,D]
            ys=torch.from_numpy(y).to(dev)
            scores=[]
            chunk=min(256,c['seq'])
            for u,v in zip(h.split(chunk,1),ys.split(chunk,1),strict=True):
                logits=net.lm_head(u).float()                              # [1,C,V]
                scores.append(logits.softmax(-1).gather(-1,v[...,None]).squeeze(-1))
        p=torch.cat(scores,1).cpu().numpy().astype(np.float64)
        neural_s+=now()-tic
        tic=now()
        mixed=observed(index,x,y,p,progress,cfg['gate'])
        lookup_s+=now()-tic
        vals=np.stack([p,index.score(x,y),observed(index,x,y,p,progress,None),mixed])
        guard(np.isfinite(vals).all() and vals.min()>0 and vals.max()<=1,'probability failure')
        total-=np.log(vals).sum((1,2))
    tic=now()
    generated=greedy(net,index,[1],progress,cfg['gate'],16,c['seq'],dev,c['bf16'])
    sync()
    result=dict(mode='diagnostic_only',device=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu',
        snapshot_index=hashfile(a.snapshot/'index.json'),source=hashfile(__file__),progress_1000=progress,token_count=N,
        indexed_prefix=t,index_bytes=index.bytes(),build_s=build_s,neural_s=neural_s,v2_lookup_s=lookup_s,
        ppl=dict(zip(['bare','count_only','fixed','adaptive'],np.exp(total/N).tolist())),
        greedy_tokens=len(generated),greedy_s=now()-tic,elapsed_s=now()-start,
        max_allocated=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None,
        retraining_cost_claim=False)
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()

