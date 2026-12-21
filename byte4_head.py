"""Isolate 32K output arithmetic and forward/backward wall time. Not a quality test."""
import torch,json,time,statistics
from joint_raw import plan,parent,encode,stream,digest
from pathlib import Path

def bench():
    torch.manual_seed(7421);torch.set_num_threads(1)
    v=parent();steps=plan()
    ids=torch.tensor([i for blocks in steps for chunk in encode(v,blocks) for i in chunk[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    y=rank[ids];assert len(y)==190808
    dense=torch.nn.Linear(128,32768,bias=False)
    adaptive=torch.nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
    data=[]
    for j in range(10):
        x=torch.randn(512,128,requires_grad=True)
        start=j*(len(y)-512)//9
        t=y[start:start+512]
        row={}
        for name,m in ([('dense',dense),('adaptive',adaptive)][::1 if j%2 else -1]):
            m.zero_grad(set_to_none=True);x.grad=None
            begin=time.perf_counter()
            loss=m(x,t).loss if name=='adaptive' else torch.nn.functional.cross_entropy(m(x),t)
            loss.backward()
            row[name]=time.perf_counter()-begin
            assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
        if j>=2:data.append(row)
    with torch.no_grad():
        logp=adaptive.log_prob(x[:16])
        err=(logp.exp().sum(1)-1).abs().max().item()
        diff=(adaptive(x[:16],t[:16]).output-logp[torch.arange(16),t[:16]]).abs().max().item()
        assert err<1e-5 and diff<1e-5
    print(json.dumps(dict(plan=digest(stream(steps)),torch=str(torch.__version__),threads=1,seconds=data,
         tail1=int(((y>=2048)&(y<8192)).sum()),tail2=int((y>=8192).sum()),targets=len(y),
         normalization_error=err,target_error=diff),indent=2))
if __name__=='__main__':bench()
