"""Prefix-only neural/trigram interpolation with a full next-token distribution."""
import math
import numpy as np
from sparse import Sparse,search

def confidence(tab,x):
    """x [B,T] -> [B,T]. No access to the candidate or future tokens."""
    x=np.asarray(x,dtype=np.int64)
    if x.ndim!=2 or not x.size or x.min()<0 or x.max()>=tab.v:raise ValueError('prefix')
    c=x[:,:-1]*tab.v+x[:,1:]                                     # [B,T-1]
    if isinstance(tab,Sparse):
        def get(table,key):
            _,_,cx,types,totals=table
            return search(cx,totals,key),search(cx,types,key,1)
        n,t=get(tab.b,x)
        N,T=get(tab.t,c)
    else:
        n,t=tab.bs[x],tab.bt[x]
        N,T=tab.ts[c],tab.tt[c]
    p=n/(n+t+2.)                                                 # [B,T]
    p[:,1:]=.5*(p[:,1:]+N/(N+T+2.))                              # [B,T-1]
    return p

def weight(tab,x,step,policy):
    if policy is None:return .5
    if step<0 or policy['decay']<=0:raise ValueError('schedule')
    w=(policy['floor']+policy['early']*max(0.,1.-step/policy['decay'])
       +policy['confidence']*confidence(tab,x))                   # [B,T]
    if not np.isfinite(w).all() or w.min()<0 or w.max()>1:raise ValueError('invalid mixture')
    return w

def observed(tab,x,y,network,step,policy):
    w=weight(tab,x,step,policy)                                    # label-independent
    p=tab.score(x,y)                                              # normalized conditional lookup
    return (1.-w)*network+w*p                                     # [B,T]

def prior_vector(tab,prefix):
    """All V possible outcomes of the next token, exact for both index layouts."""
    v=tab.v
    last=np.asarray(prefix,dtype=np.int64)[-2:]                   # [1] or [2]
    if last.ndim!=1 or not last.size or last.min()<0 or last.max()>=v:raise ValueError('prefix ids')
    ids=np.arange(v)
    b=int(last[-1])
    if isinstance(tab,Sparse):
        def merge(tab0,key,fallback):
            keys,cnt,ctx,types,total=tab0
            t=search(ctx,types,key,1)
            n=search(ctx,total,key)
            return (search(keys,cnt,key*v+ids)+t*fallback)/(n+t)
        q=merge(tab.b,b,tab.u)
        if len(last)==2:q=merge(tab.t,int(last[0])*v+b,q)
    else:
        q=(tab.b[b]+tab.bt[b]*tab.u)/(tab.bs[b]+tab.bt[b])
        if len(last)==2:
            ctx=int(last[0])*v+b
            q=(search(tab.keys,tab.vals,ctx*v+ids)+tab.tt[ctx]*q)/(tab.ts[ctx]+tab.tt[ctx])
    if not np.isclose(q.sum(),1.,atol=1e-12,rtol=0):raise ArithmeticError('prior not normalized')
    return q

def next_distribution(tab,prefix,network,step,policy):
    if len(prefix)<1:raise ValueError('empty prefix')
    neural=np.asarray(network,dtype=np.float64)
    if neural.shape!=(tab.v,) or not np.isfinite(neural).all() or neural.min()<0 or not math.isclose(float(neural.sum()),1.,abs_tol=1e-5):
        raise ValueError('bad next-token probabilities')
    g=weight(tab,np.asarray(prefix[-2:])[None,:],step,policy)
    w=.5 if policy is None else float(g[0,-1])
    v=(1.-w)*neural+w*prior_vector(tab,prefix)                     # [V]
    return v/v.sum()

def greedy(net,tab,prefix,step,policy,limit,window,device,bf16=False):
    """Uncached reference decoding. Only generated IDs are returned."""
    import torch
    if not prefix or window<2 or limit<1:raise ValueError('decode shape')
    ids=list(prefix)
    net.eval()
    with torch.inference_mode():
        for _ in range(limit):
            recent=ids[-window:]
            x=torch.tensor([recent],device=device,dtype=torch.long) # [1,T]
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):
                z=net(x)[0,-1].float().softmax(-1).cpu().numpy()    # [V]
            token=int(next_distribution(tab,recent,z,step,policy).argmax())
            ids.append(token)
            if token==2:break
    return ids[len(prefix):]

