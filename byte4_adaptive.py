"""Reuse the raw3 byte-matched model/training protocol; replace only the output head."""
import torch,json,time,sys,math
from pathlib import Path
from joint_raw import parent,plan,encode,stream,digest,check
from train import setup,schedule
from model import LM
from vocab_fresh import inputs

def run(root,seed,wide=False):
    cfg=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    cfg['seed']=seed
    setup(cfg,'cpu',1)
    steps=plan();codec=parent()
    packs=[encode(codec,b) for b in steps]
    ids=torch.tensor([i for blocks in packs for chunk in blocks for i in chunk[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    lm=LM(cfg).float().cpu()
    init=digest(b''.join(p.detach().numpy().tobytes() for p in lm.parameters()))
    ref=json.loads(Path('evidence/raw3/scores.json').read_bytes())['base']['runs'][str(seed)]['info']
    check(init==ref['init'] and digest(stream(steps))==ref['plan'],'initial state')
    lm.lm_head=torch.nn.AdaptiveLogSoftmaxWithLoss(128,32768,[8192,16384] if wide else [2048,8192],div_value=4.)
    opt=torch.optim.AdamW([dict(params=[p for p in lm.parameters() if p.ndim>=2],weight_decay=.1),
        dict(params=[p for p in lm.parameters() if p.ndim<2],weight_decay=0.)],lr=.003,betas=(.9,.95),foreach=False)
    def loss(seqs):
        z=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs],batch_first=True)
        h=lm.model(z[:,:-1])                              # [B,T,128]
        y=z[:,1:]                                         # [B,T]
        return -lm.lm_head(h[y!=0],rank[y[y!=0]]).output.sum()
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
    panel={}
    with torch.inference_mode():
        lm.eval()
        for k,v in inputs(root,False).items():
            docs=[s[6144:8192] for s in v] if k=='python' else [s[:512] for s in v[96:128]]
            seqs=[]
            for s in docs:
                tokens=codec.encode(s)
                seqs.extend([1]+tokens[i:i+128] for i in range(0,len(tokens),128))
            bits=sum(loss(seqs[i:i+4]).item() for i in range(0,len(seqs),4))/math.log(2)
            panel[k]=dict(raw=digest(stream(docs)),bytes=sum(len(s.encode()) for s in docs),bits=bits)
    from safetensors.torch import save_file
    save_file(lm.state_dict(),str(Path('runs/byte4')/(('wide' if wide else 'adaptive')+str(seed)+'.safetensors')))
    report=dict(wide=wide,seed=seed,init=init,plan=ref['plan'],rank=digest(stream(rank.tolist())),trace=trace,
        panel=panel,params=sum(p.numel() for p in lm.parameters()))
    (Path('runs/byte4')/(('wide' if wide else 'adaptive')+str(seed)+'.json')).write_bytes(stream(report))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]),'--wide' in sys.argv)
