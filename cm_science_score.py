"""Independent token-level science diagnostics; no automatic acceptance credit."""
import argparse, hashlib, json, math
from pathlib import Path

CLASSES=('math','term','prose','unclassified')
CONTEXTS=(16,32,64,128)

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def summarize(values):
    if not values:return dict(n=0,nll=None,ppl=None,sum_nll=0.,quantiles=None)
    if any(not math.isfinite(x) or x<0 for x in values):raise ValueError('invalid NLL')
    v=sorted(values);s=math.fsum(v);m=s/len(v)
    return dict(n=len(v),nll=m,ppl=math.exp(m),sum_nll=s,
        quantiles={str(q):v[max(0,math.ceil(q*len(v))-1)] for q in (.5,.9,.95,.99)})

def aggregate(losses,labels,long_range):
    if not len(losses)==len(labels)==len(long_range) or not losses:
        raise ValueError('misaligned labels')
    if any(x not in CLASSES for x in labels) or any(type(x) is not bool for x in long_range):
        raise ValueError('invalid label')
    total=summarize(losses)
    groups={k:summarize([x for x,l in zip(losses,labels) if l==k]) for k in CLASSES}
    if sum(g['n'] for g in groups.values())!=total['n'] or not math.isclose(
        math.fsum(g['sum_nll'] for g in groups.values()),total['sum_nll'],rel_tol=1e-12):
        raise ValueError('conservation failure')
    return dict(total=total,classes=groups,long_range={
        str(k):summarize([x for x,l in zip(losses,long_range) if l==k]) for k in (False,True)})

def score(spec):
    import torch
    import torch.nn.functional as F
    from model import LM
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for key in ('panel','weights','tokenizer'):
        if digest(spec[key])!=spec[key+'_sha256']:raise ValueError(key+' checksum')
    panel=json.loads(Path(spec['panel']).read_text())
    cfg=spec['config']
    if cfg['seq']<128:raise ValueError('context too short')
    ids=panel['ids'];labels=panel['labels'];lr=panel['long_range']
    if not len(ids)==len(labels)==len(lr) or len(ids)<=128:raise ValueError('panel alignment')
    if any(type(x) is not int or not 0<=x<cfg['vocab'] for x in ids):raise ValueError('token range')
    if any(x not in CLASSES for x in labels) or any(type(x) is not bool for x in lr):
        raise ValueError('invalid panel labels')
    net=LM(cfg).float().eval()
    net.load_state_dict(load_file(spec['weights'],device='cpu'),strict=True)
    targets=list(range(128,len(ids)))
    results={}
    with torch.inference_mode():
        for ctx in CONTEXTS:
            losses=[]
            for start in range(0,len(targets),16):
                batch=targets[start:start+16]
                x=torch.tensor([ids[i-ctx:i] for i in batch],dtype=torch.long)
                y=torch.tensor([ids[i] for i in batch],dtype=torch.long)
                logits=net(x)[:,-1,:]
                losses.extend(F.cross_entropy(logits,y,reduction='none').double().tolist())
            results[str(ctx)]=dict(metrics=aggregate(losses,labels[128:],lr[128:]),token_nll=losses)
    return dict(scope='diagnostic-only',independent_acceptance=False,
        hashes={k:spec[k+'_sha256'] for k in ('panel','weights','tokenizer')},
        config=cfg,targets=targets,contexts=results,booked_multiplier=1.0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('spec',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result=score(json.loads(a.spec.read_text()))
    with a.output.open('x') as f:json.dump(result,f,allow_nan=False,indent=2)
