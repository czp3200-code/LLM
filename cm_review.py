"""Recompute trial decisions using Python's standard library. No use of a result's own passed flag."""
import argparse,hashlib,json,statistics,math
from pathlib import Path

def require(flag,reason):
    if not flag:raise ValueError(reason)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def positive(v):return type(v) in (float,int) and math.isfinite(v) and v>0
def first(rows,limit,consecutive):
    streak=0
    for t in rows:
        streak=streak+1 if max(t['ppl'])<=limit else 0
        if streak==consecutive:return t['step']
    return None
def review(path):
    path=Path(path)
    p=read('cfg/cm-v2.json')
    require(hashlib.sha256(Path('cfg/cm-v2.json').read_bytes()).hexdigest()=='9c17660d2aedcdd055e139cdba3cdc55cea09d905a76ba74d082b4a47c3a1c5c','protocol changed')
    base=read('cfg/compact0.json')
    names=list(p['design'])
    expected={f'{seed}-{name}.json' for seed in p['seeds'] for name in names}
    require({f.name for f in path.glob('*.json')}==expected,'missing/extra trial')
    data={}
    common=None
    rejected=[]
    for seed in p['seeds']:
        pair={}
        for name,(factor,gated) in p['design'].items():
            r=read(path/f'{seed}-{name}.json')
            require((r['arm'],r['seed'])==(name,seed),'mislabelled arm')
            expected_config=dict(base,seed=seed,lr=base['lr']*factor,bf16=r['device']!='cpu')
            require(r['config']==expected_config,'configuration changed')
            expected_sources={'cfg/cm-v2.json','cm_policy.py','cm_trial.py','train.py','cm.py','model.py','sparse.py'}
            require(set(r['sources'])==expected_sources,'missing source')
            for f,h in r['sources'].items():
                require(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,'code drift '+f)
            hardware=(r['device'],r['cuda'],r['torch'],r['index_bytes'],r['count_only'],r['center_count'])
            if common is None:common=hardware
            require(hardware==common,'hardware, build, or control mismatch')
            require(len(r['count_only'])==2 and all(positive(v) for v in r['count_only']),'bad count control')
            if max(r['count_only'])<=p['primary_ppl']: rejected.append('trivial count-only control')
            require(all(positive(r[k]) for k in ['wall_s','index_s','train_s','center_ppl','center_neural','center_count','decode_s']),'invalid number')
            require(1<=r['generated']<=16 and r['wall_s']>=r['train_s']+r['index_s']+r['decode_s'],'time ledger')
            require(20<=r['step']<=p['train_cap'] and r['train_F']==r['step']*2048*1954944,'training FLOPs')
            hist=r['history']
            require([t['step'] for t in hist]==list(range(p['eval_every'],r['step']+1,p['eval_every'])),'cadence')
            prev=0.
            for t in hist:
                require(len(t['ppl'])==len(t['neural'])==2 and all(positive(z) for z in t['ppl']+t['neural']+[t['loss']]),'invalid likelihood')
                require(prev<t['elapsed']<r['wall_s'],'bad timeline')
                prev=t['elapsed']
            reached=first(hist,p['primary_ppl'],p['stop_after'])
            require((reached is not None)==r['confirmed'] and (reached or p['train_cap'])==r['step'],'stopping decision')
            if not reached:rejected.append(f'{seed}-{name}: right censored')
            pair[name]=r
        for k,z in [('v1','gate'),('lr','joint')]:
            aa,bb=pair[k]['history'],pair[z]['history']
            require(all((i['loss'],i['neural'])==(j['loss'],j['neural']) for i,j in zip(aa,bb)),'retrieval changed training')
        data[seed]=pair
    stats={'device':common[0],'n_pairs':len(data),'primary_ppl':p['primary_ppl'],'arms':{},'comparison':{}}
    for name in names:
        runs=[pair[name] for pair in data.values()]
        stats['arms'][name]=dict(steps=[r['step'] for r in runs],
            at37=[first(r['history'],p['legacy_ppl'],p['stop_after']) for r in runs],
            center=[r['center_ppl'] for r in runs],wall_s=[r['wall_s'] for r in runs],
            decode_tokens=[r['generated'] for r in runs])
    if not rejected:
        for name in ('lr','gate','joint'):
            runs=[(d['v1'],d[name]) for d in data.values()]
            wall=[b['wall_s']/t['wall_s'] for b,t in runs]
            f=[b['train_F']/t['train_F'] for b,t in runs]
            center=[t['center_ppl']/b['center_ppl'] for b,t in runs]
            stats['comparison'][name]=dict(wall=wall,median=statistics.median(wall),flops=f,
                median_flops=statistics.median(f),center_rel=center,within_center=max(center)<=p['center_max_relative_ppl'])
        for seed,r in data.items():
            joint=r['joint']
            if r['v1']['wall_s']/joint['wall_s']<p['budget_gate']: rejected.append(f'{seed}: gain below floor')
            if joint['center_ppl']>p['center_max_relative_ppl']*r['v1']['center_ppl']: rejected.append(f'{seed}: center regression')
            if joint['wall_s']>=min(r[k]['wall_s'] for k in ('lr','gate')):rejected.append(f'{seed}: stronger single arm')
    stats.update(promote_fixture_only=not rejected,rejected=rejected,production_credit=1.0)
    return stats
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',nargs='?',default='evidence/cm-v2')
    print(json.dumps(review(Path(parser.parse_args().directory)),indent=2,allow_nan=False))

