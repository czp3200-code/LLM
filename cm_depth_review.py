"""Rebuild all stopping times and individual quality/cost gates from the nine frozen logs."""
import math,statistics,argparse,json,re
from pathlib import Path
from cm_review import positive,first,require
from cm_cross_review import parse,check_score
from cm_depth import C,LOCK,PANEL,SOURCES,sha

def model_size(c,n):
    d=c['d']
    x=2*d*d+2*d*d*c['kv']//c['heads']+3*d*c['ff']
    return (n*(x+2*d)+2*d*c['vocab']+d,6*(n*x+d*c['vocab'])+6*n*d*(c['seq']+1))

def check_runs(directory,weights=False):
    directory=Path(directory)
    current={f:sha(f) for f in SOURCES}
    require({f.name for f in directory.glob('*.json')}=={f'{s}-{a}.json' for s in C['seeds'] for a in C['arms']},'missing or extra run')
    keys={e['book'] for e in C['inputs']}
    require(len(keys)==4 and not keys.intersection(x['book'] for x in parse('cfg/cm-cross.json')['inputs']),'reused book')
    asset=parse('evidence/cm-depth-data.json')
    require(sha('evidence/cm-depth-data.json')==PANEL and asset['protocol']==LOCK,'panel mismatch')
    require(all(asset['books'][e['book']]['raw']==e['sha256'] and asset['books'][e['book']]['targets']==16384 for e in C['inputs']),'external coverage')
    runs={}
    common=None
    last=-1
    for seed,arms in zip(C['seeds'],C['order'],strict=True):
        runs[seed]={}
        for arm in arms:
            base=directory/f'{seed}-{arm}'
            r=parse(base.with_suffix('.json'))
            require((seed,arm)==(r['seed'],r['arm']),'swapped run')
            require(r['protocol']==LOCK and r['train_sha']==asset['original'] and r['panels']==PANEL and r['hashes']==current,'source drift')
            cfg=parse('cfg/cpu.json' if arm=='shared' else 'cfg/compact0.json')
            require(r['config']==dict(cfg,bf16=r['device']!='cpu',seed=seed,lr=C['learning_rate']),'recipe mismatch')
            require(r['torch_threads']==2 and positive(r['rss_endpoint']) and positive(r['lookup_bytes']),'missing telemetry')
            if r['device']=='cpu':require(r['cuda'] is None and r['gpu_peak'] is None,'GPU mismatch')
            else:require(r['cuda'] and 0<r['gpu_peak']<=r['gpu_reserved'],'no GPU peak')
            require(re.fullmatch('[0-9a-f]{64}',r['checkpoint']) is not None,'checkpoint ID')
            if weights:require(r['checkpoint']==sha(base.with_suffix('.safetensors')),'checkpoint corrupted')
            rows=r['history']
            require(rows and [j['step'] for j in rows]==list(range(20,r['step']+1,20)) and r['step']<=C['limit'],'missing interval')
            prev=r['index_s']
            require(positive(prev) and positive(r['decode_s']) and positive(r['center']) and r['decode_steps']==16,'invalid cost/quality')
            for j in rows:
                require(len(j['neural'])==len(j['ppl'])==2 and all(positive(z) for z in j['ppl']+j['neural']+[j['loss']]),'bad validation data')
                require(prev<j['elapsed']<r['wall_s']-r['decode_s'],'clock')
                prev=j['elapsed']
            stop=first(rows,C['goal'],C['confirmations'])
            require((stop or C['limit'])==r['step'] and r['confirm'] is bool(stop),'early stop')
            require(type(r['start_ns']) is type(r['end_ns']) is int and last<r['start_ns']<r['end_ns'] and
                    r['wall_s']==(r['end_ns']-r['start_ns'])/1e9,'invalid serial timing')
            last=r['end_ns']
            n,f=model_size(cfg,cfg['layers'])
            ns,fs=model_size(cfg,1)
            nt=C['cut'] if arm=='grow' else 0
            require(r['initial_parameters']==(ns if nt else n) and r['parameters']==n,'incorrect size')
            require(r['train_F']==C['batch']*(nt*fs+(r['step']-nt)*f),'wrong two-stage accounting')
            t=r['transition']
            if nt:
                require(t['at']==nt and t['new_clock']==r['step']-nt>0 and t['old_slots']==12 and t['new_slots']==9,'invalid Adam clock')
                require(t['logits_max_abs']==0 and t['updated'] is True and 0<t['seconds']<r['wall_s'],'growth integrity')
            else:require(t is None,'control grew')
            require(set(r['books'])==keys and len(r['count_only'])==2 and all(positive(z) for z in r['count_only']),'unmatched books')
            for x in r['books'].values():
                require(set(x)=={'neural','system','count'},'missing ablation')
                for q in x.values():check_score(q)
            state=[r[k] for k in ('device','runtime','torch','cuda','count_only','lookup_bytes')]+[{k:q['count'] for k,q in r['books'].items()}]
            if common is None:common=state
            require(common==state,'lookup or environment drift')
            runs[seed][arm]=r
    return runs

def compare(runs,arm,base,common):
    guard=C['requirements']
    obs=[]
    reject=[]
    for s in C['seeds']:
        a,b=runs[s][arm],runs[s][base]
        if not (a['confirm'] and b['confirm']):reject.append(f'{s}/censored')
        if max(a['count_only'])<=guard['count_limit']:reject.append(f'{s}/count')
        ratios={k:q['system']['ppl']/b['books'][k]['system']['ppl'] for k,q in a['books'].items()}
        ratios['center']=a['center']/b['center']
        for k,v in ratios.items():
            if v>guard['each_max_ppl']:reject.append(f'{s}/quality/{k}')
        speed=b['wall_s']/a['wall_s']
        total=(b['wall_s']+common)/(a['wall_s']+common)
        if speed<guard['min_time_ratio']:reject.append(f'{s}/wall')
        if total<guard['min_time_ratio']:reject.append(f'{s}/with_preparation')
        obs.append(dict(seed=s,ppl_ratios=ratios,wall=speed,with_preparation=total,train_F=b['train_F']/a['train_F']))
    res=dict(candidate=arm,baseline=base,passed=not reject,rejected=reject,observations=obs)
    if not reject:res['eligible_medians']={k:statistics.median(q[k] for q in obs) for k in ('train_F','wall','with_preparation')}
    return res

def common_cost():
    p=parse('evidence/cm-depth-prep.json')
    require(p['manifest']==PANEL,'wrong panels')
    return float(Path('evidence/prepare_seconds.txt').read_text())+p['seconds_after_input_verification']

def review(folder,prep,weights=False):
    require(positive(prep),'missing preprocessing')
    runs=check_runs(folder,weights)
    results={k:compare(runs,a,b,prep) for k,a,b in [('primary','grow','shared'),('incremental','grow','joint'),('control','joint','shared')]}
    return dict(common_s=prep,verdict=results,promote_fixture_growth=results['primary']['passed'] and results['incremental']['passed'],
                scope='English only, no cost booking',hardware70B=False,booked_multiplier=1.)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('evidence/cm-depth'))
    p.add_argument('--prep-seconds',type=float)
    p.add_argument('--verify-weights',action='store_true')
    a=p.parse_args()
    if a.prep_seconds is None:require(a.folder==Path('evidence/cm-depth'),'supply local common cost')
    print(json.dumps(review(a.folder,common_cost() if a.prep_seconds is None else a.prep_seconds,a.verify_weights),indent=2,allow_nan=False))
