"""Matched CPU four-arm runner. Synthetic smoke is not scientific evidence."""
import argparse, hashlib, json, math, time
from pathlib import Path
from cm_four_schedule import wsd

ARMS={'A':('adam','cosine'),'B':('muon','cosine'),
      'C':('adam','wsd'),'D':('muon','wsd')}
SEEDS=(7350,7351,7352)

def run(arm,seed,steps,out,data=None):
    import torch
    from cm_pair_train import profile,make_opt
    from cm_bare_cost import stats
    from train import setup,schedule,Stream,evaluate,event
    from model import LM
    from cm_direct import read
    role,policy=ARMS[arm]
    c=profile('fixture','cpu')
    c.update(seed=seed,eval_interval=20)
    if seed not in SEEDS or not 1<=steps<=c['steps']:
        raise ValueError('invalid experiment')
    if data is None and steps>4:
        raise ValueError('synthetic smoke limited to four updates')
    start=time.perf_counter()
    dev,w,rank=setup(c,'cpu',2)
    net=LM(c).float().to(dev)
    opt=make_opt(net,c,role)
    initial=hashlib.sha256()
    for name,p in net.named_parameters():
        initial.update(name.encode()+b'\0'+p.detach().numpy().tobytes())
    stream=Stream(data,c) if data is not None else None
    if stream is not None and stream.sha!=read('evidence/prepare.log')['sha256']:
        raise ValueError('wrong fixture')
    g=torch.Generator().manual_seed(seed+100000)
    val=torch.randint(c['vocab'],(c['micro'],c['seq']+1),generator=g)
    @torch.no_grad()
    def score():
        if stream is not None:return evaluate(net,stream,dev,c,w,rank)
        net.eval()
        loss=net(val[:,:-1],val[:,1:]).item()
        net.train()
        return loss
    out.mkdir(parents=True,exist_ok=False)
    state=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    elapsed=0.
    trace=hashlib.sha256()
    records=[]
    def record(i):
        nll=score()
        work=stats(c,int(role=='muon'),i)
        records.append(dict(step=i,nll=nll,ppl=math.exp(nll),tokens=work['tokens'],
            estimated_matmul_flops=work['combined_matmul'],train_seconds=elapsed,
            wall_seconds=time.perf_counter()-start,data_order_sha256=trace.hexdigest()))
        (out/'result.json').write_text(json.dumps(dict(arm=arm,seed=seed,config=c,
            scope='synthetic-smoke' if stream is None else 'historical-fixture',
            initial_sha256=initial.hexdigest(),data_sha256=stream.sha if stream else None,
            records=records,complete=i==steps,booked_multiplier=1.0),allow_nan=False,indent=2))
    record(0)
    for i in range(1,steps+1):
        t=time.perf_counter()
        lr=(wsd if policy=='wsd' else schedule)(c,i)
        for group in opt.param_groups:group['lr']=lr*group['mult']
        opt.zero_grad(set_to_none=True)
        if stream is None:
            z=torch.randint(c['vocab'],(c['micro'],c['seq']+1),generator=g)
            x,y=z[:,:-1],z[:,1:]
        else:x,y=stream.batch('train',i-1,0,dev)
        trace.update(x.contiguous().numpy().tobytes())
        trace.update(y.contiguous().numpy().tobytes())
        loss=net(x,y)
        loss.backward()
        import statistics
        cap=1. if len(state['norms'])<20 else max(.25,min(1.,2*statistics.median(state['norms'])))
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),cap,foreach=False))
        if event(state,loss.item(),grad,c)!='update':raise RuntimeError('invalid update')
        opt.step()
        elapsed+=time.perf_counter()-t
        if i%c['eval_interval']==0 or i==steps:record(i)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path)
    a=p.parse_args()
    run(a.arm,a.seed,a.steps,a.out,a.data)
