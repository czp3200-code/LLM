"""Causal byte hierarchy, CPU research prototype. Inputs are shifted before routing."""
import math,json,sys,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from joint_raw import plan,stream,digest,check
from vocab_fresh import inputs
ROOT=Path('runs/byte4')
ARMS=('flat','fixed','density','learn','rank','residual')
def fit(steps):
    count=torch.zeros(257,256,dtype=torch.float64)
    for blocks in steps:
        for docs in blocks:
            s=''.join(docs).encode()
            i=torch.tensor([256,*s[:-1]])
            count.index_put_((i,torch.tensor(list(s))),torch.ones(len(s),dtype=count.dtype),accumulate=True)
    return (-torch.log2((count+.1)/(count.sum(1,keepdim=True)+25.6))).tolist()

def route(s,arm,cost):
    # x[0] is BOS. To predict s[i], use at most s[:i].
    ends=[0];bits=0.;prev=256
    for i,b in enumerate(s[:-1],1):
        bits+=cost[prev][b];prev=b
        length=i-ends[-1]
        if (arm=='flat' or (arm=='fixed' and length==4) or
            (arm not in ('flat','fixed') and (length>=8 or (length>=2 and bits>=14)))):
            ends.append(i);bits=0.
    return ends

def batch(rows,arm,cost):
    ends=[route(s,arm,cost) for s in rows]
    pad=nn.utils.rnn.pad_sequence
    y=pad([torch.tensor(list(s),dtype=torch.long) for s in rows],True,-100) # [B,T]
    x=F.pad(y[:,:-1].clamp_min(0),(1,0),value=256)                      # [B,T]
    e=pad([torch.tensor(v) for v in ends],True,x.size(1))                 # [B,P]
    ix=torch.searchsorted(e,torch.arange(x.size(1)).repeat(len(rows),1),right=True)-1
    return x,y,e,ix

class Net(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.emb=nn.Embedding(257,32)
        self.local=nn.Linear(128,32)
        self.enc=nn.Linear(32,32)
        self.global_layer=nn.TransformerEncoderLayer(32,4,64,dropout=0.,batch_first=True,norm_first=True)
        self.norm=nn.LayerNorm(32)
        self.head=nn.Sequential(nn.Linear(32,16,bias=False),nn.Linear(16,256)) if arm=='rank' else nn.Linear(32,256)
        self.register_buffer('pos',torch.sin(torch.arange(4096)[:,None]/10000**(torch.arange(32)/32.)))
    def forward(self,x,e,ix):
        h=self.emb(x)                                                    # [B,T,D]
        ctx=F.pad(h,(0,0,3,0)).unfold(1,4,1).flatten(2)                 # [B,T,4D]
        local=F.silu(self.local(ctx))
        z=F.silu(self.enc(local)) if self.arm in ('learn','rank') else h
        if self.arm=='residual':z=h+self.enc(local)
        ends=(e+1).clamp_max(x.size(1))
        start=F.pad(ends[:,:-1],(1,0))
        sums=F.pad(z.cumsum(1),(0,0,1,0))
        b=torch.arange(x.size(0))[:,None]
        patches=(sums[b,ends]-sums[b,start])/(ends-start).clamp_min(1).unsqueeze(-1)
        p=e.size(1)
        mask=torch.ones(p,p,dtype=torch.bool).triu(1)
        g=self.global_layer(patches+self.pos[:p],src_mask=mask,is_causal=True) # [B,P,D]
        return self.head(self.norm(local+g[b,ix]))                       # [B,T,256]

def score(m,arm,cost,root):
    result={}
    with torch.no_grad():
        for k,v in inputs(root,False).items():
            docs=[s[6144:8192] for s in v] if k=='python' else [s[:512] for s in v[96:128]]
            rows=[s.encode()[i:i+512] for s in docs for i in range(0,len(s.encode()),512)]
            bits=0.;patches=0
            for i in range(0,len(rows),8):
                x,y,e,ix=batch(rows[i:i+8],arm,cost)
                # Keep training-mode SDPA implementation, dropout is zero.
                logits=m(x,e,ix)
                bits+=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum').item()/math.log(2)
                patches+=int((e<x.size(1)).sum())
            result[k]=dict(raw=digest(stream(docs)),bytes=sum(map(len,rows)),bits=bits,patches=patches)
    return result

def run(arm,seed,root):
    check(arm in ARMS,'arm')
    torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    steps=plan();cost=fit(steps)
    m=Net(arm).cpu().float()
    if arm=='residual':
        nn.init.zeros_(m.enc.weight);nn.init.zeros_(m.enc.bias)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=False)
    trace=[]
    initial=m.enc.weight.detach().clone()
    for step,blocks in enumerate(steps,1):
        t=time.perf_counter()
        rows=[''.join(b).encode() for b in blocks]
        x,y,e,ix=batch(rows,arm,cost)
        opt.param_groups[0]['lr']=.003*min(step/10,1)*(.55+.45*math.cos(math.pi*max(step-10,0)/90))
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x,e,ix).flatten(0,1),y.flatten())
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        trace.append([step,sum(map(len,rows)),x.size(1),int((e<x.size(1)).sum()),e.size(1),loss.item(),float(grad),time.perf_counter()-t])
        if step%20==0:print(arm,seed,step,trace[-1],flush=True)
    report=dict(arm=arm,seed=seed,torch=str(torch.__version__),plan=digest(stream(steps)),cost_sha=digest(stream(cost)),
        active_params=sum(p.numel() for p in m.parameters() if p.grad is not None),
        encoder_change=float((initial-m.enc.weight.detach()).norm()),trace=trace,panel=score(m,arm,cost,root))
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/(arm+str(seed)+'.json')).open('xb') as f:f.write(stream(report))
if __name__=='__main__':
    for arm in sys.argv[3:]:run(arm,int(sys.argv[2]),Path(sys.argv[1]))
