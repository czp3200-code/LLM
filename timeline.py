"""Kineto GPU kernel interval union. Single rank, no double counting concurrent streams."""
import json, sys, collections
from pathlib import Path
def union(xs):
    out=[]
    for a,b in sorted(xs):
        if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(b,out[-1][1]))
        else: out.append((a,b))
    return out
def length(xs):return sum(b-a for a,b in union(xs))
def report(events):
    kinds=collections.defaultdict(list)
    for e in events:
        if e.get('cat')!='kernel' or not e.get('dur'): continue
        name=e['name'].lower().replace('_','').replace(' ','')
        if 'nccl' not in name:k='other_kernel'
        else:k=next((x for x in ['allgather','reducescatter','allreduce','alltoall','sendrecv','broadcast'] if x in name),'unclassified_nccl')
        kinds[k].append((e['ts'],e['ts']+e['dur']))
    if not kinds:return {'measured':False,'reason':'no GPU kernel events'}
    c=kinds.pop('other_kernel',[])
    p=[t for z in kinds.values() for t in z]
    total=max(b for a,b in c+p)-min(a for a,b in c+p)
    overlap=length(p)+length(c)-length(p+c)
    return dict(measured=True,kernel_span_us=total,nccl_us=length(p),other_us=length(c),
        overlap_us=overlap,exposed_fraction=(length(p)-overlap)/total,
        idle_fraction=1-length(p+c)/total,primitive_fractions={k:length(v)/total for k,v in kinds.items()})
if __name__=='__main__':
    if sys.argv[1]=='test':
        rows=[dict(cat='kernel',name=n,ts=s,dur=d) for n,s,d in [('gemm',0,10),('ncclAllGather',5,10),('ncclReduceScatter',14,6)]]
        r=report(rows)
        assert r['overlap_us']==5 and r['exposed_fraction']==.5
        print('synthetic only',r)
    else:
        for p in sys.argv[1:]:
            print(p,json.dumps(report(json.loads(Path(p).read_text())['traceEvents'])))

