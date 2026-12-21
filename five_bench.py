from five_guard import guard,guard_table
"""Isolated CPU train-time head comparison, not a generation benchmark."""
import torch,time,json,itertools
from five_head import prior,mix,plan,parent,encode,stream,digest

def run(static=False):
    torch.manual_seed(7421);torch.set_num_threads(1)
    v=parent();steps=plan()
    rows=[s for blocks in steps for s in encode(v,blocks)]
    prev=torch.tensor([i for s in rows for i in s[:-1]])
    y=torch.tensor([i for s in rows for i in s[1:]])
    rank=torch.bincount(y,minlength=32768).argsort(descending=True,stable=True).argsort()
    start=time.perf_counter()
    tab,last=prior(v);flag,prob=guard_table(v)
    prep=time.perf_counter()-start
    d=torch.nn.Linear(128,32768,bias=False)
    a=torch.nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
    g=torch.nn.Linear(128,1)
    data=[]
    for j,order in enumerate(list(itertools.permutations('dam'))*3):
        x=torch.randn(512,128,requires_grad=True)
        i=j*(len(y)-512)//17
        t=y[i:i+512];p=prev[i:i+512]
        row={}
        for name in order:
            for m in [d,a,g]:m.zero_grad(set_to_none=True)
            x.grad=None
            start=time.perf_counter()
            if name=='d':loss=torch.nn.functional.cross_entropy(d(x),t)
            else:
                n=a(x,rank[t]).output
                if name=='m':n=guard(mix(n,torch.zeros_like(n) if static else g(x).flatten(),tab[last[p],t]),p,t,flag,prob)
                loss=-n.mean()
            loss.backward()
            row[name]=time.perf_counter()-start
            assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
        if j>=6:data.append(row)
    with torch.no_grad():
        prob=mix(a.log_prob(x[:16])[:,rank],g(x[:16]),tab[last[p[:16]]]).exp()
        error=float((prob.sum(1)-1).abs().max())
        assert error<1e-5
    print(json.dumps(dict(timings=data,build=prep,error=error,plan=digest(stream(steps))),indent=2))
if __name__=='__main__':
    import sys
    run('--static' in sys.argv)
