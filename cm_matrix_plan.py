"""Optimizer-only, ideal ring-volume accounting. Counting a TP group, not a whole cluster step."""
from cm_plan import load,guard
from cm_bare_cost import exposure70
import math,json

def dims(item):
    x,y,axis=item
    guard(axis in (0,1) and 0<min(x,y),'invalid matrix')
    return (min(x,y),max(x,y))

def work(item):
    m,n=dims(item)
    return 5*(4*m*m*n+2*m**3)

def owners(shapes,size):
    guard(size>=1 and len(shapes)>0,'empty mesh')
    owners0=[None]*len(shapes)
    costs=[0]*size;elems=[0]*size
    for i in sorted(range(len(shapes)),key=lambda j:(-work(shapes[j]),j)):
        x,y,t=shapes[i]
        guard(shapes[i][t]%size==0,'uneven shard')
        k=min(range(size),key=lambda j:(costs[j],elems[j],j))
        owners0[i]=k
        costs[k]+=work(shapes[i])
        elems[k]+=x*y
    return owners0,costs,elems

def block(d,kv,ff):
    # Tuple denotes global output rows, input columns, TP split dimension.
    return [(d,d,0),(kv,d,0),(kv,d,0),(d,d,1),(ff,d,0),(ff,d,0),(d,ff,1)]

def accounting(shapes,size):
    assignment,local,allocation=owners(shapes,size)
    total_elems=sum(allocation)
    remote=sum(local)
    # Each owner receives missing pieces; each source transmits every shard owned elsewhere.
    owner_send=[4*((total_elems-r)//size+r*(size-1)//size) for r in allocation]
    ref=4*total_elems*(size-1)//size
    guards=[]
    for r in range(size):
        outgoing=sum(4*x*y//size for (x,y,a),k in zip(shapes,assignment,strict=True) if k!=r)
        returned=sum(4*x*y//size*(size-1) for (x,y,a),k in zip(shapes,assignment,strict=True) if k==r)
        guards.append(outgoing+returned)
    guard(guards==owner_send and sum(owner_send)==2*ref,'A2A bytes')
    # Narrow-axis splits cannot assemble the small Gram matrix with a local XX^T sum.
    compatible=[x for x in shapes if x[x[2]]>=x[1-x[2]]]
    fallback=[x for x in shapes if x[x[2]]<x[1-x[2]]]
    ag_fallback=sum(4*x*y*(size-1)//size for x,y,_ in fallback)
    gram={}
    for seg in (5,2,1):
        flops=sum(work(x) for x in fallback)
        traffic=ag_fallback
        for row in compatible:
            m,n=dims(row)
            flops+=4*seg*m*m*(n//size)+(40-6*seg)*m**3
            traffic+=seg*2*4*m*m*(size-1)//size
        gram[str(seg)]=dict(worst_rank_F=flops,rank_send_B=traffic,fallback_matrices=len(fallback))
    return dict(matrices=len(shapes),tp=size,allgather_per_rank_B=ref,replicated_per_rank_F=remote,
                owner_peak_F=max(local),owner_mean_F=sum(local)/size,owner_peak_B=max(owner_send),
                owner_mean_B=sum(owner_send)/size,owner_peak_matrix_payload_B=4*max(allocation),
                assigned_count=[assignment.count(j) for j in range(size)],gram_segments=gram)

def full_report():
    cfg=load()
    guard(not cfg['hardware_acceptance'] and cfg['booked_multiplier']==1,'locked')
    c=cfg['dense']
    rpt=dict(scope='structural only, no launch',hardware_accepted=False,booked_multiplier=1.,dense_stages=[])
    for layers in [40,80]:
        n=layers//c['topology']['pp']
        mats=block(c['d'],c['d']*c['kv']//c['heads'],c['ff'])
        full=accounting(mats*n,8)
        # Restrict a work packet to one layer. Rotate owners by layer to spread the largest FFN jobs.
        one=accounting(mats,8)
        full['layers']=layers
        full['stage_layers']=n
        full['one_layer_packet']=one
        full['serialized_packet_peak_F_sum']=one['owner_peak_F']*n
        full['serialized_packet_peak_B_sum']=one['owner_peak_B']*n
        guard(full['replicated_per_rank_F']*8==next(j['ns_per_step'] for j in exposure70()['items'] if
              j['stack']=='dense' and j['layers']==layers),'architecture mismatch')
        rpt['dense_stages'].append(full)
    rpt['conditional']=dict(tp=cfg['conditional']['topology']['tp'],extra_tp_collectives=0,
        note='No tensor-parallel speedup in TP1. Expert communication is separate. DP layout is not simulated.')
    return rpt

if __name__=='__main__':print(json.dumps(full_report(),indent=2))
