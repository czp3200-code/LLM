"""Fused residual paths plus causal syntax/number density. Same optimizer and initialization."""
import json,time,sys,math
from pathlib import Path
import torch
import torch.nn.functional as F
from five_route import Router,batch,rolling
from six_roll import Roll,lib
from five_head import inputs,panel,plan,stream,digest
OUT=Path('runs/six')

def domain_rate(x):
    # Rolling surface features only. No document label or next byte is read.
    isnum=((x>=48)&(x<=57))|(x==43)|(x==61)|(x==94)|(x==92)
    iscode=(x==95)|(x==58)|(x==40)|(x==41)|(x==91)|(x==93)|(x==123)|(x==125)|(x==9)
    frac=rolling(torch.stack([isnum,iscode],-1).float(),32)
    return .085+.09*(frac[:,:,0]*5).clamp_max(1)+.06*(frac[:,:,1]*6).clamp_max(1)

class Sparse(Router):
    def __init__(self,mode):
        super().__init__('multi')
        self.variant=mode
    def forward(self,x,valid):
        if self.variant=='original':
            logits,r,fire,p=super().forward(x,valid)
            return logits[valid],r,fire,p
        h=self.emb(x)                                              # [B,T,32]
        ctx=F.pad(h,(0,0,3,0)).unfold(1,4,1).flatten(2)
        local=F.silu(self.local(ctx))
        r=.04+.44*self.router(local).squeeze(-1).sigmoid()
        if self.variant=='domain':r=(r*domain_rate(x)/.125).clamp(.02,.48)
        units=(r.detach()*4096).round().long()*valid
        units[:,0]=0
        ix=units.cumsum(1)//4096
        fire=F.pad(ix[:,1:]!=ix[:,:-1],(1,0),value=True)
        b,j=fire.nonzero(as_tuple=True)
        B,T=x.shape;p=int(ix.max())+1
        ends=torch.zeros(B,p,dtype=torch.long)
        ends[b,ix[b,j]]=j+1
        starts=F.pad(ends[:,:-1],(1,0))
        sums=F.pad((h+self.enc(local)).cumsum(1),(0,0,1,0))
        row=torch.arange(B)[:,None]
        chunks=(sums[row,ends]-sums[row,starts])/(ends-starts).clamp_min(1).unsqueeze(-1)
        chunks=chunks.masked_fill((ends==0).unsqueeze(-1),0)
        g=self.global_layer(chunks+self.pos[:p],src_mask=torch.ones(p,p,dtype=torch.bool).triu(1),is_causal=True)
        now=g[row,ix];old=g[row,(ix-1).clamp_min(0)]
        context=now+(r-r.detach()).unsqueeze(-1)*(now-old).detach()
        if self.variant=='packed':local=local+rolling(h,8)*self.scales[0]+rolling(h,32)*self.scales[1]
        else:local=Roll.apply(h,self.scales,local)
        return self.head(self.norm((local+context)[valid])),r,fire,p

def train(root):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);lib()
    steps=plan();data=inputs(root,False)
    arms=['original','packed','fused','domain']
    for seed in [7421,7422]:
        states={}
        for a in arms:
            torch.manual_seed(seed)
            m=Sparse(a)
            states[a]=(m,torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=False),[])
        for i,blocks in enumerate(steps,1):
            off=i%4
            for a in arms[off:]+arms[:off]:
                m,opt,tr=states[a]
                t=time.perf_counter()
                x,y=batch([''.join(docs).encode() for docs in blocks]);valid=y!=-100
                opt.param_groups[0]['lr']=.003*min(i/10,1)*(.55+.45*math.cos(math.pi*max(i-10,0)/90))
                opt.zero_grad(set_to_none=True)
                logits,r,fire,p=m(x,valid)
                ce=F.cross_entropy(logits,y[valid])
                target=domain_rate(x)[valid].mean() if a=='domain' else .125
                loss=ce+20*(r[valid].mean()-target).square()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                tr.append([i,int(valid.sum()),int(fire.sum()),p,float(ce.detach()),time.perf_counter()-t])
            if i%20==0:print(seed,i,flush=True)
        with torch.no_grad():
            for a,(m,opt,tr) in states.items():
                scores=[]
                for j in [5,6]:
                    out={}
                    for k,docs in panel(data,j).items():
                        rows=[s.encode()[i:i+512] for s in docs for i in range(0,len(s.encode()),512)]
                        bits=0.;patches=0
                        for l in range(0,len(rows),8):
                            x,y=batch(rows[l:l+8]);valid=y!=-100
                            logits,_,fire,_=m(x,valid)
                            bits+=F.cross_entropy(logits,y[valid],reduction='sum').item()/math.log(2)
                            patches+=int(fire.sum())
                        out[k]=dict(raw=digest(stream(docs)),bytes=sum(map(len,rows)),bits=bits,patches=patches)
                    scores.append(out)
                (OUT/(a+str(seed)+'.json')).write_bytes(stream(dict(plan=digest(stream(steps)),seed=seed,arm=a,trace=tr,scores=scores)))
if __name__=='__main__':train(Path(sys.argv[1]))
