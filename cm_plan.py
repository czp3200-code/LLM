"""Meta-only 70B architecture checks and scenario arithmetic. Pure arithmetic with --no-meta."""
import argparse,itertools,json,math
from pathlib import Path
from functools import reduce
from operator import mul

def guard(ok,reason):
    if not ok:raise ValueError(reason)
def load():
    return json.loads(Path('cfg/cm-70b.json').read_text())
def pairs(seq,window):
    w=min(seq,window)
    return w*(w+1)//2+(seq-w)*w
def tiled_pairs(seq,window,tile):
    if window>=seq:return pairs(seq,seq)
    return sum(min(tile,seq-i)*(min(seq,i+tile)-max(0,i-window+1)) for i in range(0,seq,tile))

def topology(c,moe):
    t=c['topology']
    tp,pp,ep,r=[t[k] for k in ('tp','pp','ep','replicas')]
    g=math.prod((tp,pp,ep,r))
    guard(g==512 and tp*ep==8,'one stage per 8-GPU node')
    guard(c['heads']%tp==0 and c['kv']%tp==0 and c['ff']%tp==0,'nonintegral TP split')
    guard(c['layers']%pp==0 and (not moe or c['experts']%ep==0),'uneven partitions')
    guard(moe or ep==1,'dense model has no expert group')
    # EP ranks process disjoint input batches. They replicate nonexpert tensors.
    dp=ep*r
    per_micro=dp*c['seq']*c['micro']
    guard(c['global_tokens']%per_micro==0,'microbatch divisibility')
    m=c['global_tokens']//per_micro
    return dict(gpus=g,nodes=g//8,mesh=t,attention_dp=dp,expert_dp=r,
                microbatches=m,pp_bubble=(pp-1)/(m+pp-1),
                stage_ranges=[[i*c['layers']//pp,(i+1)*c['layers']//pp-1] for i in range(pp)])
def ranks(c):
    t=c['topology']
    ids={}
    groups={s:{} for s in ('tp','ep','pp','nonexpert_dp','expert_dp')}
    for r,p,e,k in itertools.product(range(t['replicas']),range(t['pp']),range(t['ep']),range(t['tp'])):
        rank=((r*t['pp']+p)*t['ep']+e)*t['tp']+k
        ids[rank]=dict(replica=r,stage=p,ep=e,tp=k,node=rank//8)
        for name,key in (('tp',(r,p,e)),('ep',(r,p,k)),('pp',(r,e,k)),('nonexpert_dp',(p,k)),('expert_dp',(p,e,k))):
            groups[name].setdefault('/'.join(map(str,key)),[]).append(rank)
    for name,m in groups.items():
        guard(sorted(x for group in m.values() for x in group)==list(range(512)),'incomplete '+name)
    return ids,groups
def count(c,moe=False):
    d,l,v,a,k,s=c['d'],c['layers'],c['vocab'],c['heads'],c['kv'],c['seq']
    guard(d%a==0 and a%k==0 and (d//a)%2==0,'head shape')
    net=topology(c,moe)
    layers=[]
    proj=2*d*d+2*d*d*k//a
    ffn=3*d*c['ff']
    if moe:
        guard(0<c['top_k']<=c['experts'] and c['shared']==1,'expert shape')
        guard(c['period']==l//c['topology']['pp'] and 0<=c['dense_offset']<c['period'] and
              0<=c['global_offset']<c['period'],'one dense and one global per stage')
    total=active=2*v*d+d
    work=6*v*d
    tiles=work
    for i in range(l):
        sparse=moe and i%c['period']!=c['dense_offset']
        local=moe and i%c['period']!=c['global_offset']
        window=c['window'] if local else s
        shared=proj+2*d
        owned=0
        if sparse:
            unit=3*d*c['expert_ff']
            owned=c['experts']*unit
            shared+=d*c['experts']+c['shared']*unit
            selected=c['top_k']*unit
        else:
            shared+=ffn
            selected=0
        total+=shared+owned
        active+=shared+selected
        matrix=6*(shared+selected-2*d)
        q=matrix+12*d*pairs(s,window)//s
        work+=q
        tiles+=matrix+12*d*tiled_pairs(s,window,c.get('tile',s))//s
        layers.append(dict(i=i,sparse=sparse,local=local,shared=shared,owned=owned,work=q))
    # Capacity of both embedding matrices counts for N, only the output GEMM counts in FLOPs.
    return dict(parameters=total,active_including_embeddings=active,training_F_token=work,
                tile_F_token=tiles,topology=net,sparse_layers=sum(m['sparse'] for m in layers),
                local_layers=sum(m['local'] for m in layers),layers=layers)
def comm(c,metrics):
    """Payload counts per GPU in the heaviest stage. Decimal GB. No topology speed claim."""
    z=metrics['topology']
    stages=[]
    pp=c['topology']['pp']
    ep=c['topology']['ep']
    T=c['seq']*c['micro']
    m=z['microbatches']
    d=c['d']
    k=c['top_k']
    b=T*d*2
    for p,(lo,hi) in enumerate(z['stage_ranges']):
        ls=metrics['layers'][lo:hi+1]
        shared=sum(row['shared'] for row in ls)+(p in (0,pp-1))*c['vocab']*d+(p==pp-1)*d
        owned=sum(row['owned'] for row in ls)//ep
        sparse=sum(row['sparse'] for row in ls)
        # 2 forward transfers, 2 backward, plus forward replay under activation recomputation.
        # Plus int64 expert labels sent for each dispatch. Assumes BF16 features on the wire.
        features=b*k*sparse*m*(4+2*int(c['recompute']))*(ep-1)/ep
        labels=8*T*k*sparse*m*(1+int(c['recompute']))*(ep-1)/ep
        pp_send=b*m*((p>0)+(p+1<pp))
        # Assumes DP sharded optimizer: FP32 gradient RS + BF16 parameter AG.
        dp_send=6*(shared*(1-1/z['attention_dp'])+owned*(1-1/z['expert_dp']))
        stages.append(dict(stage=p,shared=shared,owned=owned,ep_GB=(features+labels)/1e9,
                           pp_GB=pp_send/1e9,dp_GB=dp_send/1e9,offnode_GB=(dp_send+pp_send)/1e9,
                           replicated_state_GiB=16*(shared+owned)/2**30,
                           live_boundary_GiB=2*T*d*(hi-lo+2)*min(m,pp-p)/2**30))
    return stages
def meta_parameters(c,sparse):
    import torch
    from model import LM
    from cm_experts import HybridLM
    with torch.device('meta'):
        m=(HybridLM if sparse else LM)(c)
    guard(all(v.is_meta for v in itertools.chain(m.parameters(),m.buffers())),'allocated model storage')
    return sum(p.numel() for p in m.parameters())

def scenario(c,m,net,reference_s,ep_bw,external_bw,compute_mfu,load,more):
    # Optimistic lower time bound (overlap) and illustrative additive service time.
    # These omit control traffic and checkpoint I/O; they do not bound observed runtime above.
    k=c['global_tokens']
    gpu=m['topology']['gpus']
    bubble=m['topology']['pp_bubble']
    crit=max(sum(r['work'] for r in m['layers'][lo:hi+1])+(6*c['vocab']*c['d'] if i==len(net)-1 else 0)
             for i,(lo,hi) in enumerate(m['topology']['stage_ranges']))
    skew=crit*len(net)/m['training_F_token']
    effective=m['tile_F_token']*skew*k/(gpu*compute_mfu*c['peak_tflops']*1e12)
    routed=6*m['sparse_layers']*3*c['d']*c['expert_ff']*c['top_k']/m['tile_F_token']
    compute=effective*(1+routed*(load-1))/(1-bubble)
    local=max(n['ep_GB'] for n in net)*load/ep_bw
    remote=max(n['offnode_GB'] for n in net)/external_bw
    overlap=max(compute,local,remote)
    serial=compute+local+remote
    return dict(ep_BW=ep_bw,external_BW=external_bw,pre_idle_mfu=compute_mfu,peak_load=load,
        tokens_relative=more,compute_s=compute,ep_s=local,offnode_s=remote,overlap_s=overlap,additive_s=serial,
        overlap_ratio=reference_s/(overlap*more),additive_ratio=reference_s/(serial*more),
        max_relative_tokens_for_10x_additive=reference_s/(10*serial))
def plan(meta=True):
    q=load()
    guard(q['scope']=='structural_only' and not q['hardware_acceptance'] and q['booked_multiplier']==1,'70B credit is locked')
    out=dict(status='NOT_HARDWARE_TESTED',allow_launch=False,booking=1.0,meta_verified=meta,profiles=[])
    for profile in q['profiles']:
        main={**q['common'],**profile}
        dense={**main,**q['dense']}
        d=count(dense)
        young={**dense,'layers':dense['initial_layers']}
        early=count(young)
        fraction=dense['transition_fraction']
        total_steps=math.ceil(main['budget']/main['global_tokens'])
        cut=math.floor(total_steps*fraction)
        scaled=(cut*early['training_F_token']+(total_steps-cut)*d['training_F_token'])/total_steps
        sec=d['training_F_token']*main['global_tokens']/(512*main['peak_tflops']*1e12*dense['reference_mfu'])
        if meta:
            for c0,x in [(dense,d),(young,early)]:
                guard(x['parameters']==meta_parameters(c0,False),'dense count drift')
                ranks(c0)
        item=dict(profile=profile,dense_N=d['parameters'],dense_F=d['training_F_token'],reference_step_s=sec,
                  dense_topology=d['topology'],steps=total_steps,growth_after=cut,early_N=early['parameters'],
                  growth_proxy=d['training_F_token']/scaled,alternatives=[])
        for k in q['stress']['shortlist']:
            c={**main,**q['conditional'],'top_k':k}
            m=count(c,True)
            if meta:
                guard(m['parameters']==meta_parameters(c,True),'hybrid count drift')
                ranks(c)
            guard(abs(m['parameters']/d['parameters']-1)<.01,'unmatched parameter capacity')
            net=comm(c,m)
            stress=q['stress']
            grid=[scenario(c,m,net,sec,*args) for args in itertools.product(stress['ep_GBps_per_gpu'],
                 stress['external_GBps_per_gpu'],stress['compute_mfu_before_idle'],stress['imbalance'],stress['extra_token_ratio'])]
            fixed=[r for r in grid if r['tokens_relative']==1]
            selected=[scenario(c,m,net,sec,*args) for args in
                [(200,40,.35,1.2,1),(40,20,.2,1.5,1),(450,80,.5,1.,1),(200,40,.35,1.2,.25)]]
            a={key:v for key,v in m.items() if key!='layers'}
            a.update(top_k=k,work_proxy=d['training_F_token']/m['training_F_token'],
                     tiled_proxy=d['training_F_token']/m['tile_F_token'],stage_costs=net,
                     grid_size=len(grid),equal_token_cells=len(fixed),
                     equal_token_10x_additive=sum(r['additive_ratio']>=10 for r in fixed),
                     equal_token_10x_overlap=sum(r['overlap_ratio']>=10 for r in fixed),
                     equal_token_4x_additive=sum(r['additive_ratio']>=4 for r in fixed),
                     equal_token_best_additive=max(r['additive_ratio'] for r in fixed),
                     equal_token_worst_additive=min(r['additive_ratio'] for r in fixed),
                     scenarios=selected)
            item['alternatives'].append(a)
        out['profiles'].append(item)
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-meta',action='store_true')
    parser.add_argument('--mesh',choices=['dense','conditional'])
    p=parser.parse_args()
    if p.mesh:
        ids,groups=ranks(load()[p.mesh])
        result=dict(ids=ids,groups=groups)
    else:result=plan(not p.no_meta)
    print(json.dumps(result,indent=2,allow_nan=False))

