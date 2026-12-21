"""Learned causal integrate-and-fire routing with a surrogate gradient."""
import time,json,sys,math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from byte4 import Net,fit,route as baseline_route
from joint_raw import plan,check,digest,stream
from five_head import panel,OUT,inputs

def batch(rows):
    y=nn.utils.rnn.pad_sequence([torch.tensor(list(r),dtype=torch.long) for r in rows],True,-100)
    return F.pad(y[:,:-1].clamp_min(0),(1,0),value=256),y

def rolling(h,n):
    t=h.size(1)
    acc=F.pad(h.cumsum(1),(0,0,1,0))
    end=torch.arange(1,t+1)
    start=(end-n).clamp_min(0)
    return (acc[:,end]-acc[:,start])/(end-start)[None,:,None]

class Router(Net):
    def __init__(self,arm):
        super().__init__('residual')
        nn.init.zeros_(self.enc.weight);nn.init.zeros_(self.enc.bias)
        self.mode=arm
        self.router=nn.Linear(32,1)
        self.scales=nn.Parameter(torch.zeros(2,32))
        self.target=.20 if arm=='route' else .125
        nn.init.constant_(self.router.bias,math.log((self.target-.04)/(.48-self.target)))
    def forward(self,x,valid):
        h=self.emb(x)                                                   # [B,T,32]
        ctx=F.pad(h,(0,0,3,0)).unfold(1,4,1).flatten(2)
        local=F.silu(self.local(ctx))
        rates=.04+.44*self.router(local).squeeze(-1).sigmoid()            # [B,T]
        units=(rates.detach()*4096).round().long()*valid
        units[:,0]=0
        ix=units.cumsum(1)//4096                                         # [B,T]
        if self.mode=='baseline':
            for k in range(x.size(0)):
                s=bytes(x[k,1:int(valid[k].sum())].tolist())+bytes([0])
                ends=baseline_route(s,'residual',self.table)
                ix[k]=torch.searchsorted(torch.tensor(ends),torch.arange(x.size(1)),right=True)-1
        fire=F.pad(ix[:,1:]!=ix[:,:-1],(1,0),value=True)
        b,j=fire.nonzero(as_tuple=True)
        B,T=x.shape
        p=int(ix.max())+1
        ends=torch.zeros(B,p,dtype=torch.long)
        ends[b,ix[b,j]]=j+1
        start=F.pad(ends[:,:-1],(1,0))
        z=h+self.enc(local)
        acc=F.pad(z.cumsum(1),(0,0,1,0))
        row=torch.arange(B)[:,None]
        chunks=(acc[row,ends]-acc[row,start])/(ends-start).clamp_min(1).unsqueeze(-1)
        chunks=chunks.masked_fill((ends==0).unsqueeze(-1),0)
        g=self.global_layer(chunks+self.pos[:p],src_mask=torch.ones(p,p,dtype=torch.bool).triu(1),is_causal=True)
        now=g[row,ix];old=g[row,(ix-1).clamp_min(0)]
        # Hard lookup in forward. Proxy gradient rewards useful updates vs the preceding state.
        context=now if self.mode=='baseline' else now+(rates-rates.detach()).unsqueeze(-1)*(now-old).detach()
        if self.mode=='multi':
            local=local+rolling(h,8)*self.scales[0]+rolling(h,32)*self.scales[1]
        return self.head(self.norm(local+context)),rates,fire,p

def run(root,seed,arm):
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    steps=plan()
    model=Router(arm)
    if arm=='baseline':model.table=fit(steps)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=False)
    trace=[];initial=model.router.weight.detach().clone()
    probe=batch([''.join(b).encode() for b in steps[0]])
    def boundaries():
        with torch.no_grad():return model(probe[0],probe[1]!=-100)[2]
    start=boundaries()
    for i,blocks in enumerate(steps,1):
        t=time.perf_counter()
        rows=[''.join(b).encode() for b in blocks]
        x,y=batch(rows);valid=y!=-100
        opt.param_groups[0]['lr']=.003*min(i/10,1)*(.55+.45*math.cos(math.pi*max(i-10,0)/90))
        opt.zero_grad(set_to_none=True)
        logits,rates,fire,p=model(x,valid)
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten())
        if i==1:lm_grad=0. if arm=='baseline' else float(torch.autograd.grad(ce,model.router.weight,retain_graph=True)[0].norm())
        loss=ce if arm=='baseline' else ce+20*(rates[valid].mean()-model.target).square()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        trace.append([i,sum(map(len,rows)),x.size(1),int(fire.sum()),p,ce.item(),float(grad),time.perf_counter()-t])
        if i%25==0:print(seed,arm,trace[-1],flush=True)
    scores=[]
    with torch.no_grad():
        data=inputs(root,False)
        for j in [0,2]:
            out={}
            for k,docs in panel(data,j).items():
                rows=[s.encode()[i:i+512] for s in docs for i in range(0,len(s.encode()),512)]
                bits=0.;patches=0
                for l in range(0,len(rows),8):
                    x,y=batch(rows[l:l+8])
                    logits,_,fire,_=model(x,y!=-100)
                    bits+=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum').item()/math.log(2)
                    patches+=int(fire.sum())
                out[k]=dict(raw=digest(stream(docs)),bytes=sum(map(len,rows)),bits=bits,patches=patches)
            scores.append(out)
    report=dict(seed=seed,arm=arm,plan=digest(stream(steps)),trace=trace,scores=scores,
        lm_grad=lm_grad,router_delta=float((initial-model.router.weight.detach()).norm()),
        boundary_delta=int((start!=boundaries()).sum()),scales=model.scales.detach().norm(dim=1).tolist())
    (OUT/(arm+str(seed)+'.json')).write_bytes(stream(report))
if __name__=='__main__':
    for a in sys.argv[3:]:run(Path(sys.argv[1]),int(sys.argv[2]),a)
