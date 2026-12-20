"""Held-out CM audit. Every arm uses an identical causal frame; count index never sees validation."""
import json, math, time, statistics, argparse, hashlib
from pathlib import Path
import torch, numpy as np
from safetensors.torch import load_file
from model import LM
from ckpt import hashfile
from time import perf_counter as timer

class Count3:
    """Witten-Bell-style interpolation. Only score the requested next ID; never index the held-out corpus."""
    def __init__(self,tr,v):
        x=tr.astype(np.int64)
        self.v=v
        self.u=(np.bincount(x,minlength=v)+.1)/(len(x)+v*.1)   # [V]
        self.b=np.bincount(x[:-1]*v+x[1:],minlength=v*v).reshape(v,v) # [V,V]
        self.bs=self.b.sum(1)                                    # [V]
        self.bt=np.maximum(1,(self.b!=0).sum(1))                 # [V]
        key=(x[:-2]*v+x[1:-1])*v+x[2:]                          # [N-2]
        self.keys,self.vals=np.unique(key,return_counts=True)    # [distinct triples]
        self.ts=np.bincount(key//v,minlength=v*v)                # [V*V]
        self.tt=np.maximum(1,np.bincount(self.keys//v,minlength=v*v))
    def score(self,x,y):
        v=self.v
        u=self.u[y]                                              # [B,T]
        b=(self.b[x,y]+self.bt[x]*u)/(self.bs[x]+self.bt[x])     # [B,T]
        ctx=x[:,:-1]*v+x[:,1:]                                  # [B,T-1]
        key=ctx*v+y[:,1:]                                        # [B,T-1]
        j=np.minimum(np.searchsorted(self.keys,key),len(self.keys)-1)
        n=np.where(self.keys[j]==key,self.vals[j],0)
        b[:,1:]=(n+self.tt[ctx]*b[:,1:])/(self.ts[ctx]+self.tt[ctx])
        return b
    def nbytes(self):
        return sum(t.nbytes for t in vars(self).values() if isinstance(t,np.ndarray))
def ppl(p):
    return np.exp(-np.log(p.astype(np.float64)).reshape(2,-1).mean(axis=1)).tolist()
def estimate(c):
    d,k,a,l,f,v,t=[c[x] for x in ('d','kv','heads','layers','ff','vocab','seq')]
    mat=l*(2*d*d+2*d*d*k//a+3*d*f)+v*d
    return 6*mat+6*l*d*(t+1)                                    # train matmul FLOPs/token with causal triangle
def targets(P,grid,k):
    out={}
    for goal in grid:
        count=0
        for row in P:
            count=count+1 if max(row[k])<=goal else 0
            if count==2:
                out[str(goal)]={'confirm':row['step'],'train_s':row['train_s'],'train_F':row['train_F'],
                   'neural_eval_s':row['eval_s'],'evals':row['step']//20}
                break
    return out
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pairs',type=int,default=3)
    ap.add_argument('--until',type=int,default=1000)
    ap.add_argument('--out',default='evidence/cm.json')
    ap.add_argument('--data',type=Path,default=Path('data'))
    a=ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    meta=json.loads((a.data/'meta.json').read_text())
    assert meta['mode']=='books' and meta['vocab']==1024
    for n,h in meta['sha256'].items(): assert hashfile(a.data/n)==h
    start=timer()
    tr=np.fromfile(a.data/'train.bin','<u4')
    engine=Count3(tr,1024)
    build=timer()-start
    raw=np.fromfile(a.data/'valid.bin','<u4').astype(np.int64)
    n=16384
    assert len(raw)>2*(n+1)
    q=np.stack((raw[:n+1],raw[-n-1:]))
    x=q[:,:-1].reshape(-1,128).copy()                            # [256,128]
    y=q[:,1:].reshape(-1,128).copy()                             # [256,128]
    t=timer()
    p=engine.score(x,y)
    lookup=timer()-t
    # Normalization on known and rare histories, including row starts.
    z=np.arange(1024)
    for pair in [[1,77],[178,526],[3,0]]:
        hx=np.tile(pair,(1024,1))
        yy=np.stack([z,z],axis=1)
        assert np.allclose(engine.score(hx,yy).sum(axis=0),1.,atol=1e-10)
    protocol=json.loads(Path('protocol.json').read_text())
    grid=protocol['PPL_grid']+[80,70,60,55,50,45,40,39,38,37,36,35,30]
    res=dict(index_s=build,lookup_s=lookup,bytes=engine.nbytes(),count_only=ppl(p),protocol=hashfile('protocol.json'),
             exploratory_below=100,arms={},ratios={})
    X,Y=torch.from_numpy(x),torch.from_numpy(y)
    for i in range(a.pairs):
        for arm,name in [('base','A' if i==0 else 'base'+str(i)),('compact','compact'+str(i))]:
            root=Path('runs',name)
            obj=json.loads((root/'run.json').read_text())
            c=obj['config']
            assert obj['sha']==meta['sha256'] and c['seed']==20261220+i
            model=LM(c).eval()
            log=[j for j in map(json.loads,(root/'trace.jsonl').read_text().splitlines()) if j['event']=='train']
            assert all(s['step']==s['cursor']==j+1 for j,s in enumerate(log))
            seconds=np.cumsum([j['seconds'] for j in log])
            rows=[]
            cum=0.
            for s in range(20,a.until+1,20):
                model.load_state_dict(load_file(str(root/f'probe{s}.safetensors')),strict=True)
                t=timer()
                batch=[]
                for xx,yy in zip(X.split(8),Y.split(8)):
                    z=model(xx).softmax(-1)                       # [8,128,V]
                    batch.append(z.gather(-1,yy.unsqueeze(-1)).squeeze(-1)) # [8,128]
                neural=torch.cat(batch).numpy()
                dt=timer()-t
                cum+=dt
                rows.append(dict(step=s,train_s=seconds[s-1],train_F=estimate(c)*2048*s,neural=ppl(neural),
                                 mix=ppl(.5*neural+.5*p),eval_s=cum,once_s=dt))
            res['arms'][name]=dict(seed=c['seed'],config=c,flops_token=estimate(c),neural=targets(rows,grid,'neural'),
                                   mix=targets(rows,grid,'mix'),rows=rows)
        base=res['arms']['A' if i==0 else 'base'+str(i)]
        compact=res['arms']['compact'+str(i)]
        for g,u in base['neural'].items():
            for key,other,method in [('compact',compact,'neural'),('base+count',base,'mix'),('compact+count',compact,'mix')]:
                if g not in other[method]: continue
                v=other[method][g]
                def cost(d,index,arm):
                    extra=build+(d['evals']+1)*lookup if index else 0.
                    return d['train_s']+d['neural_eval_s']+arm['rows'][d['evals']-1]['once_s']+extra
                ref=cost(u,False,base)
                alt=cost(v,method=='mix',other)
                res['ratios'].setdefault(g,{}).setdefault(key,[]).append(dict(seed=i,f=u['train_F']/v['train_F'],
                    seconds_ratio=ref/alt,ref_s=ref,alt_s=alt,base=u['confirm'],other=v['confirm']))
    Path(a.out).write_text(json.dumps(res,indent=2))
    print('count_only',res['count_only'],'index_s',build,'lookup_s',lookup,'bytes',res['bytes'])
    for goal,arms in res['ratios'].items():
        print(goal,{k:([round(j['f'],3) for j in v],[round(j['seconds_ratio'],3) for j in v]) for k,v in arms.items()})
if __name__=='__main__':main()

