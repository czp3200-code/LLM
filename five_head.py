"""Normalized mixture of adaptive head and the existing tokenizer's training-only prior."""
import math,json,sys,time
from pathlib import Path
import torch
from torch import nn
from joint_raw import parent,plan,encode,stream,digest,check
from train import setup,schedule
from model import LM
from vocab_fresh import inputs
from safetensors.torch import save_file,load_file

OUT=Path('runs/five')
def prior(v):
    # Precompute conditional rows once. 0..3 stay at zero, neural branch covers them.
    uni,ctx=v.counts
    p=torch.tensor([0.]*4+[(uni.get(i,0)+.5)/(v.total+.5*len(v.table)) for i in range(4,32768)])
    tab=torch.zeros(257,32768)
    for b,h in ctx.items():
        if h:tab[b,list(h)]=torch.tensor(list(h.values()),dtype=torch.float)
    tab=.25*p+.75*(tab+64*p)/(tab.sum(1,keepdim=True)+64)
    check(torch.allclose(tab.sum(1),torch.ones(257),atol=1e-6),'prior')
    return tab,torch.tensor([256]*4+[v.table[i][-1] for i in range(4,32768)])

def mix(neural,gate,prior_prob):
    return torch.logaddexp(nn.functional.logsigmoid(-gate)+neural,
                           nn.functional.logsigmoid(gate)+prior_prob.log())

def panel(data,j):
    return {k:[x[6144+j*2048:8192+j*2048] for x in v] if k=='python' else
            [x[:512] for x in v[96+j*32:128+j*32]] for k,v in data.items()}

def run(root,seed):
    cfg=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    cfg['seed']=seed
    setup(cfg,'cpu',1)
    v=parent();steps=plan()
    packs=[encode(v,b) for b in steps]
    ids=torch.tensor([i for blocks in packs for chunk in blocks for i in chunk[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    lm=LM(cfg).float()
    init=digest(b''.join(p.detach().numpy().tobytes() for p in lm.parameters()))
    ref=json.loads(Path('evidence/byte4/adaptive'+str(seed)+'.json').read_bytes())
    check(init==ref['init'] and digest(stream(steps))==ref['plan'] and digest(stream(rank.tolist()))==ref['rank'],'paired')
    lm.lm_head=nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
    lm.gate=nn.Linear(128,1)
    nn.init.zeros_(lm.gate.weight);nn.init.constant_(lm.gate.bias,-1.)
    tab,last=prior(v)
    opt=torch.optim.AdamW([dict(params=[p for p in lm.parameters() if p.ndim>=2],weight_decay=.1),
        dict(params=[p for p in lm.parameters() if p.ndim<2],weight_decay=0.)],lr=.003,betas=(.9,.95),foreach=False)
    def loss(seqs,kind='mix'):
        z=nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs],batch_first=True)
        x,y=z[:,:-1],z[:,1:]                                # [B,T]
        h=lm.model(x)[y!=0]                                 # [N,128]
        target=y[y!=0]                                     # [N]
        if kind=='dense':return nn.functional.cross_entropy(lm.lm_head(h),target,reduction='sum')
        n=lm.lm_head(h,rank[target]).output
        if kind=='mix':n=mix(n,lm.gate(h).flatten(),tab[last[x[y!=0]],target])
        return -n.sum()
    trace=[]
    for step,seqs in enumerate(packs,1):
        t=time.perf_counter()
        for g in opt.param_groups:g['lr']=schedule(cfg,step)
        opt.zero_grad(set_to_none=True)
        n=sum(len(x)-1 for x in seqs);total=0.
        for j in (0,8):
            val=loss(seqs[j:j+8])/n
            val.backward()
            total+=val.item()
        torch.nn.utils.clip_grad_norm_(lm.parameters(),1.,error_if_nonfinite=True,foreach=False)
        opt.step()
        trace.append([step,n,total,time.perf_counter()-t])
        if step%20==0:print(seed,trace[-1],flush=True)
    save_file(lm.state_dict(),str(OUT/('mix'+str(seed)+'.safetensors')))
    data=inputs(root,False);scores={}
    gate_norm=lm.gate.weight.detach().norm().item()
    with torch.inference_mode():
        for arm in ['mix','adaptive','dense']:
            if arm=='adaptive':
                del lm.gate
                lm.load_state_dict(load_file('runs/byte4/adaptive'+str(seed)+'.safetensors'))
            if arm=='dense':
                lm=LM(cfg).float()
                lm.load_state_dict(load_file('runs/raw3/base'+str(seed)+'/model.safetensors'))
            lm.eval();scores[arm]=[]
            for j in ([0,1,2] if arm=='mix' else [2]):
                out={}
                for k,docs in panel(data,j).items():
                    seqs=[]
                    for s in docs:
                        tokens=v.encode(s)
                        check(v.decode(tokens)==s,'decode')
                        seqs.extend([1]+tokens[i:i+128] for i in range(0,len(tokens),128))
                    bits=sum(loss(seqs[i:i+4],arm).item() for i in range(0,len(seqs),4))/math.log(2)
                    out[k]=dict(raw=digest(stream(docs)),bytes=sum(len(s.encode()) for s in docs),bits=bits)
                scores[arm].append(out)
    report=dict(seed=seed,init=init,plan=ref['plan'],rank=ref['rank'],trace=trace,gate_norm=gate_norm,scores=scores)
    (OUT/('mix'+str(seed)+'.json')).write_bytes(stream(report))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
