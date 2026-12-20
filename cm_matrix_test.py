"""Native two-rank Gloo optimizer tests. Synthetic gradients only, never a 70B training run."""
import hashlib, tempfile, json, os, statistics, time
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cm_spectral import polar
from cm_matrix_plan import block,accounting
from cm_matrix import owned,replicated,segmented_gram
from cm_plan import guard

def error(x,y):
    delta=x-y
    return [float(delta.abs().max()),float(delta.norm()/y.norm().clamp_min(1e-10))]
def synchronized_millis(fn):
    dist.barrier()
    t=time.perf_counter_ns()
    result=fn()
    d=torch.tensor((time.perf_counter_ns()-t)/1e6,dtype=torch.float64)
    dist.all_reduce(d,op=dist.ReduceOp.MAX)
    return float(d),result
def worker(r,temp):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7341)
    root=Path(temp)
    dist.init_process_group('gloo',rank=r,world_size=2,init_method=(root/'init').as_uri(),timeout=timedelta(seconds=90))
    try:
        g=dist.group.WORLD
        def local(full,axes):
            return [x.chunk(2,a)[r].contiguous() for x,a in zip(full,axes,strict=True)]
        def verify(full,axes):
            sent=local(full,axes)
            ref=local([polar(x) for x in full],axes)
            for fn in (replicated,owned):
                got=fn(sent,axes,g)
                guard(all(torch.equal(x,y) for x,y in zip(ref,got,strict=True)),fn.__name__+' changed the update')
        cases=[]
        # Two orientations, a K/V short-axis split, and a worker receiving no matrix.
        for shapes in [[(64,256,1)],[(96,96,0),(48,96,0),(96,304,1),(320,96,0)],block(128,32,448)]:
            full=[torch.randn(m,n,dtype=torch.float32) for m,n,_ in shapes]
            axes=[a for m,n,a in shapes]
            verify(full,axes)
            cases.append(dict(n=len(full),shape=shapes,bitwise=True))
        # Check momentum, shape calibration and weight decay over consecutive updates.
        shapes=block(64,16,224)
        axes=[a for m,n,a in shapes]
        full=[torch.randn(m,n) for m,n,_ in shapes]
        part=local(full,axes)
        full_buf=[torch.zeros_like(x) for x in full]
        local_buf=[torch.zeros_like(x) for x in part]
        for step in range(4):
            grad=[torch.randn_like(x) if step!=2 else torch.zeros_like(x) for x in full]
            u=[x+.95*m.mul_(.95).add_(x) for x,m in zip(grad,full_buf)]
            v=[x+.95*m.mul_(.95).add_(x) for x,m in zip(local(grad,axes),local_buf)]
            changes=owned(v,axes,g)
            for w,h,all_v,own in zip(full,part,u,changes):
                k=-.004*.2*max(w.shape)**.5
                w.mul_(.9996).add_(polar(all_v),alpha=k)
                h.mul_(.9996).add_(own,alpha=k)
            guard(all(torch.equal(x,y) for x,y in zip(local(full,axes),part)),'weight divergence')
        rejected=0
        for arg in [([2,1],0),([2,3],0)]:
            try:segmented_gram(torch.randn(16,96),arg[1],arg[0],g)
            except ValueError:rejected+=1
        guard(rejected==2,'missing split guard')
        # Do not abort on a numerical miss; the rejected polynomial must remain visible.
        results=[]
        for m,n,axis in [(96,96,0),(64,512,1),(512,64,0),(192,768,1)]:
            for kind in ['random','low_rank','rank_one','zero']:
                if kind=='random':x=torch.randn(m,n)
                elif kind=='zero':x=torch.zeros(m,n)
                else:
                    h=1 if kind=='rank_one' else 4
                    x=torch.randn(m,h)@torch.randn(h,n)
                original=x.chunk(2,axis)[r].contiguous()
                target=polar(x).chunk(2,axis)[r]
                for cut in [[1,1,1,1,1],[2,3],[5]]:
                    got=segmented_gram(original,axis,cut,g)
                    a,b=error(got,target)
                    good=bool(torch.isfinite(got).all() and a<=.00005 and b<=.0001)
                    results.append(dict(dims=[m,n,axis],case=kind,segments=cut,max_abs=a,rel=b,ok=good))
        bench=[]
        for d in [64,192,384]:
            items=block(d,d//4,7*d//2)
            axes=[a for _,_,a in items]
            x=[torch.randn(m,n) for m,n,a in items]
            verify(x,axes)
            data=local(x,axes)
            rows=[]
            for i in range(12):
                row={}
                for fn in ((owned,replicated) if i%2 else (replicated,owned)):
                    row[fn.__name__],_=synchronized_millis(lambda:fn(data,axes,g))
                if i>=2:rows.append(row)
            bench.append(dict(d=d,raw=rows,ratio_of_medians=statistics.median(j['replicated'] for j in rows)/
                  statistics.median(j['owned'] for j in rows),volume=accounting(items,2)))
        record=dict(rank=r,cases=cases,guards=rejected,exact_updates=4,gram=results,times=bench)
        (root/str(r)).write_text(json.dumps(record,allow_nan=False))
    finally:dist.destroy_process_group()

def main():
    with tempfile.TemporaryDirectory() as t:
        mp.spawn(worker,args=(t,),nprocs=2,join=True)
        r=[json.loads((Path(t)/str(j)).read_text()) for j in range(2)]
    guard(r[0]['times']==r[1]['times'],'timings must be reduced across ranks')
    sections=[]
    for count in [5,2,1]:
        data=[z for x in r for z in x['gram'] if len(z['segments'])==count]
        sections.append(dict(reductions=count,compared=len(data),failed=sum(not j['ok'] for j in data),
          worst_abs=max(j['max_abs'] for j in data),worst_rel=max(j['rel'] for j in data)))
    envelope=dict(scope='CPU Gloo 2 ranks, synthetic gradients',torch=str(torch.__version__),hardware70B=False,
          booked_multiplier=1.,sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in
          ['cm_matrix.py','cm_matrix_plan.py','cm_matrix_test.py','cm_spectral.py']},ranks=r,summary=sections)
    print('MATRIX_EVIDENCE_BEGIN')
    print(json.dumps(envelope,allow_nan=False,indent=2))
    print('MATRIX_EVIDENCE_END')
if __name__=='__main__':main()
