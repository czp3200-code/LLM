"""Conditional depth growth and joint accounting. Never instantiates real 70B weights."""
from pathlib import Path
import copy,math,itertools,json,argparse
from cm_plan import load,count,comm,scenario,ranks,guard,meta_parameters

def expand_periods(model,optimizer=None):
    """Single-process, between updates. Insert a residual identity period after each trained period.
    Reuse original Parameter objects and Adam history. New Parameters receive fresh Adam clocks.
    No tensor or process-group redistribution is attempted here.
    """
    import torch
    from torch import nn
    from cm_experts import HybridLM
    if not isinstance(model,HybridLM):raise TypeError('requires HybridLM')
    p=model.config['period']
    old=list(model.layers)
    if len(old)%p or any(b.is_sparse and b.mlp.group is not None for b in old):
        raise ValueError('requires complete, locally owned periods')
    if any(v.grad is not None for v in model.parameters()):raise ValueError('outstanding gradients')
    membership={}
    if optimizer is not None:
        if not isinstance(optimizer,torch.optim.AdamW):raise ValueError('tested with AdamW only')
        for idx,group in enumerate(optimizer.param_groups):
            for param in group['params']:
                if id(param) in membership:raise ValueError('overlapping optimizer groups')
                membership[id(param)]=idx
        if set(membership)!=set(map(id,model.parameters())):raise ValueError('unmatched optimizer')
    grown=[]
    with torch.no_grad():
        for start in range(0,len(old),p):
            source=old[start:start+p]
            grown.extend(source)
            for block in source:
                fresh=copy.deepcopy(block)
                for name,param in fresh.named_parameters():
                    if name.endswith(('o_proj.weight','down_proj.weight')):param.zero_()
                if fresh.is_sparse:fresh.mlp.correction.zero_()
                if optimizer is not None:
                    for v,w in zip(block.parameters(),fresh.parameters(),strict=True):
                        membership[id(w)]=membership[id(v)]
                grown.append(fresh)
    model.layers=nn.ModuleList(grown)
    model.config={**model.config,'layers':len(grown)}
    if optimizer is not None:
        groups=[[] for _ in optimizer.param_groups]
        for param in model.parameters():groups[membership[id(param)]].append(param)
        for group,params in zip(optimizer.param_groups,groups,strict=True):group['params']=params
    return model

def plan_joint(meta=True):
    q=load()
    guard(q['scope']=='structural_only' and q['hardware_acceptance'] is False,'locked')
    results=[]
    for spec in q['profiles']:
        common={**q['common'],**spec}
        dense={**common,**q['dense']}
        ref=count(dense)
        gpu=ref['topology']['gpus']
        sec=ref['training_F_token']*common['global_tokens']/(gpu*common['peak_tflops']*1e12*dense['reference_mfu'])
        steps=math.ceil(common['budget']/common['global_tokens'])
        for k in (2,4):
            full={**common,**q['conditional'],'top_k':k}
            mesh=full['topology']
            half={**full,'layers':full['layers']//2,
                  'topology':{**mesh,'pp':mesh['pp']//2,'replicas':mesh['replicas']*2}}
            early,late=[count(c,True) for c in [half,full]]
            if meta:
                guard(meta_parameters(half,True)==early['parameters'],'early phase count')
                ranks(half)
            wires=[comm(half,early),comm(full,late)]
            stats=[]
            for cfg,m,n in zip([half,full],[early,late],wires):
                stats.append(dict(depth=cfg['layers'],total=m['parameters'],active=m['active_including_embeddings'],
                    useful_F=m['training_F_token'],tiled_F=m['tile_F_token'],mesh=cfg['topology'],
                    microbatches=m['topology']['microbatches'],bubble=m['topology']['pp_bubble'],
                    payload_ep_GB=max(a['ep_GB'] for a in n),payload_external_GB=max(a['offnode_GB'] for a in n)))
            # At transition: read a 12 B/parameter half checkpoint, write the full generation.
            # Effective aggregate bandwidth and job restart are explicit scenario inputs.
            transfer=(early['parameters']+late['parameters'])*12
            migration=transfer/(2*1e9)+300.
            stage_times=[]
            for bw,inter,util,skew in [(200,40,.35,1.2),(40,20,.20,1.5),(450,80,.5,1.)]:
                t=[scenario(c,m,n,sec,bw,inter,util,skew,1.) for c,m,n in zip([half,full],[early,late],wires)]
                z=dict(ep_GBps=bw,external_GBps=inter,util_before_idle=util,load=skew,
                       phase_s=[v['additive_s'] for v in t],grids=[])
                for frac in (.25,.5,.75):
                    for relative in (1.,.75,.5,.25):
                        trained=math.ceil(common['budget']*relative/common['global_tokens'])
                        a=math.floor(trained*frac)
                        b=trained-a
                        seconds=migration+a*t[0]['additive_s']+b*t[1]['additive_s']
                        matrix=a*early['training_F_token']+b*late['training_F_token']
                        proxy=steps*ref['training_F_token']/matrix
                        # 10% extra candidate time for periodic evaluation, storage and restart.
                        # Explicit stress, not a measured overhead. No prior CM scalar is an input.
                        stressed=seconds*1.10
                        z['grids'].append(dict(early_fraction=frac,token_ratio=relative,phase_updates=[a,b],
                            matrix_proxy=proxy,schedule_ratio=sec*steps/seconds,with_overhead_ratio=sec*steps/stressed,
                            candidate_gpu_h=stressed*gpu/3600,baseline_gpu_h=sec*steps*gpu/3600))
                stage_times.append(z)
            results.append(dict(profile=spec['id'],top_k=k,baseline_step_s=sec,stages=stats,
                           migration_bytes=transfer,migration_s=migration,scenarios=stage_times))
    return dict(kind='STRUCTURAL_SCENARIOS_ONLY',meta_phase_checked=meta,quality_observed=False,
                hardware_launch=False,budget_multiplier=1.,rows=results)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--no-meta',action='store_true')
    p=a.parse_args()
    print(json.dumps(plan_joint(not p.no_meta),indent=2,allow_nan=False))

