"""Recompute direct paired results. Censor incomplete runs, fail closed on drift."""
import argparse,math,statistics,json
from pathlib import Path
from cm_review import first,require,positive
from cm_direct import P,read,sha

def compare(directory,margin=False):
    extra=read("cfg/cm-margin.json") if margin else None
    seeds=extra["seeds"] if margin else P["seeds"]
    goals=extra["goals"] if margin else dict(dense=P["goal"],joint=P["goal"])
    if margin:
        require(goals==dict(dense=37,joint=35) and extra["center_max"]==P["center_ratio_limit"] and
                extra["shared_lr"]==P["shared_lr"] and extra["static_horizon"]==P["steps"] and
                extra["confirmations"]==P["confirmations"] and not set(seeds).intersection(P["seeds"]),"margin protocol")
    d=Path(directory)
    prep=float(Path(P['shared_preparation']).read_text())
    require(positive(prep),'preparation timing')
    require({f.name for f in d.glob('*.json')}=={f'{i}-{j}.json' for i in seeds for j in ['dense','joint']},'trial coverage')
    summary=dict(pairs=[],booked_multiplier=1.0,all_pairs_pass=False,shared_preparation_s=prep,rejections=[])
    hardware=None
    for seed in seeds:
        pair=[]
        for arm in ('dense','joint'):
            r=read(d/f'{seed}-{arm}.json')
            require((r['seed'],r['arm'])==(seed,arm),'identity')
            ff=read('cfg/cpu.json' if arm=='dense' else 'cfg/compact0.json')
            require(r['config']==dict(ff,seed=seed,bf16=r['device']!='cpu',lr=P['shared_lr']),'recipe')
            required={'cm_direct.py','cfg/direct-cm.json','cfg/cm-v2.json','cm_policy.py','train.py','model.py','cm.py'}
            require(set(r['hashes'])==required and all(sha(k)==v for k,v in r['hashes'].items()),'source drift')
            environment=(r['torch'],r['device'],r['cuda'])
            if hardware is None:hardware=environment
            require(hardware==environment,'mixed environments')
            require(all(positive(r[k]) for k in ['wall_s','center','decode_s']) and r['decode_steps']==P['generated_ids'],'timing')
            rows=r['history']
            require(len(rows)>0 and [j['step'] for j in rows]==list(range(P['interval'],r['step']+1,P['interval'])),'missing eval')
            prev=0.
            for j in rows:
                require(len(j['ppl'])==len(j['neural'])==2 and all(positive(x) for x in j['ppl']+j['neural']+[j['loss']]),'bad score')
                require(prev<j['elapsed']<r['wall_s'],'time reversal')
                prev=j['elapsed']
                if arm=='dense':require(j['ppl']==j['neural'],'dense arm contaminated')
            if arm=='joint':
                require(len(r['count_only'])==2 and all(positive(t) for t in r['count_only']),'count ablation')
                if max(r['count_only'])<=P['goal']:summary['rejections'].append('count-only suffices')
            if margin:
                require(r['stop_limit']==goals[arm] and r['margin_hash']==sha('cfg/cm-margin.json') and
                        r['followup_hash']==sha('cm_margin.py'),'wrong follow-up')
            stop=first(rows,goals[arm],P['confirmations'])
            require(r['step']==(stop or P['steps']) and r['step']<=P['steps'],'invalid stop')
            require(r['train_F']==r['step']*2048*(4401408 if arm=='dense' else 1954944),'work estimate')
            if not stop:summary['rejections'].append(f'{seed}/{arm}: censored')
            pair.append((r,stop))
        (b,u),(a,v)=pair
        rec=dict(seed=seed,dense_step=u,joint_step=v,dense_s=b['wall_s'],joint_s=a['wall_s'],
                 center_ratio=a['center']/b['center'],dense_center=b['center'],joint_center=a['center'])
        if u and v:
            rec.update(wall=b['wall_s']/a['wall_s'],with_preparation=(b['wall_s']+prep)/(a['wall_s']+prep),
                       training_F=b['train_F']/a['train_F'])
            if rec['center_ratio']>P['center_ratio_limit']:summary['rejections'].append(f'{seed}: center regression')
            if rec['wall']<P['min_incremental_wall_ratio']:summary['rejections'].append(f'{seed}: low CM')
        summary['pairs'].append(rec)
    summary['hardware']=list(hardware)
    summary['goals']=goals
    if not summary['rejections']:
        summary['all_pairs_pass']=True
        summary['medians']={k:statistics.median(z[k] for z in summary['pairs']) for k in ('wall','with_preparation','training_F')}
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',default='evidence/cm-direct',nargs='?')
    p.add_argument('--margin',action='store_true')
    a=p.parse_args()
    print(json.dumps(compare(a.directory,a.margin),indent=2,allow_nan=False))

