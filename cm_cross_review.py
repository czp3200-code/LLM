"""Validate the frozen three-arm crossover and recompute all gates, standard library only."""
import math,json,re,statistics,argparse
from pathlib import Path
from cm_cross import C,LOCK,PANEL,SOURCES,sha
from cm_review import require,first,positive

def parse(path):
    def reject_dups(items):
        d=dict(items)
        require(len(d)==len(items),'duplicate JSON key')
        return d
    def bad(s):raise ValueError('nonfinite JSON '+s)
    return json.loads(Path(path).read_text(encoding='utf8'),object_pairs_hook=reject_dups,parse_constant=bad)

def check_score(score):
    require(set(score)=={'nll','ppl'} and len(score['nll'])==4 and all(positive(z) for z in score['nll']),'external NLL invalid')
    require(positive(score['ppl']) and math.isclose(math.exp(statistics.mean(score['nll'])),score['ppl'],rel_tol=1e-11),'external PPL invalid')

def load_runs(folder,verify_weights=False):
    folder=Path(folder)
    require({p.name for p in folder.glob('*.json')}=={f'{s}-{a}.json' for s in C['seeds'] for a in C['stop']},'trial coverage')
    rows={}
    env=counts=None
    expected={p:sha(p) for p in SOURCES}
    assets=parse('evidence/cm-cross-data.json')
    require(expected['evidence/cm-cross-data.json']==PANEL and assets['protocol']==LOCK,'external samples changed')
    keys={q['book'] for q in C['inputs']}
    require(set(assets['books'])==keys and len(keys)==6,'missing title')
    for q in C['inputs']:
        k=assets['books'][q['book']]
        require(k['raw']==q['sha256'] and k['targets']==16384 and len(k['offsets'])==4,'test corpus')
    last=-1
    for s,order in zip(C['seeds'],C['order'],strict=True):
        runs={}
        for a in order:
            tag=f'{s}-{a}'
            r=parse(folder/(tag+'.json'))
            cfg=parse('cfg/compact0.json' if a=='joint' else 'cfg/cpu.json')
            gpu=r['device']!='cpu'
            require((r['seed'],r['arm'])==(s,a) and r['config']==dict(cfg,seed=s,lr=C['lr'],bf16=gpu),'wrong arm or recipe')
            require(r['protocol']==LOCK and r['panels']==PANEL and r['hashes']==expected and r['train_sha']==assets['original'],'source changed')
            require(r['parameters']==(399840 if a=='joint' else 816000) and r['torch_threads']==2,'wrong compute profile')
            if verify_weights:require(sha(folder/(tag+'.safetensors'))==r['checkpoint'],'wrong checkpoint')
            require(re.fullmatch(r'[a-f0-9]{64}',r['checkpoint']) is not None,'bad checkpoint digest')
            machine=[r[k] for k in ('torch','runtime','cuda','device')]
            if env is None:env=machine
            require(env==machine,'different environments')
            if gpu: require(r['cuda'] and 0<r['gpu_peak']<=r['gpu_reserved'],'GPU evidence missing')
            else:require(r['gpu_peak'] is None and r['gpu_reserved'] is None,'false GPU credit')
            require(type(r['start_ns']) is type(r['end_ns']) is int and last<r['start_ns']<r['end_ns'],'order or overlap')
            last=r['end_ns']
            require(r['wall_s']==(last-r['start_ns'])/1e9 and positive(r['decode_s']) and r['decode_steps']==16,'invalid timing')
            require(positive(r['center']) and positive(r['rss_endpoint']) and 0<=r['index_s']<r['wall_s'],'missing measurement')
            h=r['history']
            require(h and [j['step'] for j in h]==list(range(20,r['step']+1,20)) and r['step']<=1000,'invalid cadence')
            prev=r['index_s']
            for j in h:
                require(prev<j['elapsed']<r['wall_s']-r['decode_s'],'bad timeline')
                prev=j['elapsed']
                require(len(j['ppl'])==len(j['neural'])==2 and all(positive(z) for z in j['neural']+j['ppl']+[j['loss']]),'bad trajectory')
                if a=='dense':require(j['ppl']==j['neural'],'unexpected lookup')
            stop=first(h,C['stop'][a],C['consecutive'])
            require((stop or C['steps'])==r['step'] and r['confirm'] is (stop is not None),'early stop drift')
            require(r['train_F']==(1954944 if a=='joint' else 4401408)*2048*r['step'],'FLOPs proxy mismatch')
            require(set(r['books'])==keys,'missing external title')
            for k,z in r['books'].items():
                require(set(z)=={'neural','system','count'},'ablation omission')
                check_score(z['neural'])
                check_score(z['system'])
                if a=='dense':require(z['count'] is None and z['neural']==z['system'],'dense control compromised')
                else:check_score(z['count'])
            if a!='dense':
                require(len(r['count_only'])==2 and all(positive(v) for v in r['count_only']) and positive(r['lookup_bytes']),'bad lookup')
                ctl=[r['count_only'],r['lookup_bytes'],{k:q['count'] for k,q in r['books'].items()}]
                if counts is None:counts=ctl
                require(counts==ctl,'different retrieval tables')
            else:require(r['count_only'] is None and r['lookup_bytes']==0,'unexpected retrieval control')
            runs[a]=r
        for i,j in zip(runs['dense']['history'],runs['shared']['history']):
            require(i['loss']==j['loss'] and i['neural']==j['neural'],'lookup changed training')
        rows[s]=runs
    return rows

def compare(rows,opponent,prep):
    require(opponent in ('dense','shared') and positive(prep),'missing cost or invalid comparator')
    criteria=C['guard']
    min_ratio=criteria['each_wall_ratio' if opponent=='dense' else 'matched_wall_ratio']
    defects=[]
    results=[]
    for s in C['seeds']:
        x=rows[s]['joint']
        y=rows[s][opponent]
        quality={k:x['books'][k]['system']['ppl']/v['system']['ppl'] for k,v in y['books'].items()}
        bare={k:x['books'][k]['neural']['ppl']/v['neural']['ppl'] for k,v in y['books'].items()}
        center=x['center']/y['center']
        t=y['wall_s']/x['wall_s']
        t0=(y['wall_s']+prep)/(x['wall_s']+prep)
        if not (x['confirm'] and y['confirm']): defects.append(f'{s}/censored')
        if max(x['count_only'])<=criteria['count_cannot_meet_both_validation_windows']:defects.append(f'{s}/count')
        if center>criteria['each_center_ppl_ratio']:defects.append(f'{s}/center')
        for k,r in quality.items():
            if r>criteria['every_book_ppl_ratio']:defects.append(f'{s}/book/{k}')
        if t<min_ratio: defects.append(f'{s}/time')
        if t0<min_ratio: defects.append(f'{s}/with_preparation')
        results.append(dict(seed=s,opponent_step=y['step'],candidate_step=x['step'],system_ppl_ratio=quality,
                        bare_ppl_ratio=bare,center_ratio=center,wall=t,with_preparation=t0,train_F=y['train_F']/x['train_F']))
    result=dict(benchmark=opponent,accepted=not defects,failed=defects,observations=results)
    if not defects:result['eligible_medians']={k:statistics.median(r[k] for r in results) for k in ('wall','with_preparation','train_F')}
    return result

def summarize(folder,prep,weights=False):
    rows=load_runs(folder,weights)
    versus={k:compare(rows,k,prep) for k in ('dense','shared')}
    metrics={}
    for book in C['inputs']:
        k=book['book']
        def median(arm,side):
            return statistics.median(rows[s][arm]['books'][k][side]['ppl'] for s in C['seeds'])
        metrics[k]=dict(dense=median('dense','system'),joint=median('joint','system'),shared=median('shared','system'),
                    compact_bare=median('joint','neural'),count=median('joint','count'))
    return dict(scope='frozen_English_panels_only',shared_preparation_seconds=prep,per_title_median_ppl=metrics,
            comparisons=versus,passes_both=all(row['accepted'] for row in versus.values()),
            external_ability_proven=False,booked_multiplier=1.,hardware70B=False)

def archived_cost():
    a=parse('evidence/cm-cross-prep.json')
    require(a['manifest']==PANEL,'wrong preparation')
    return float(Path('evidence/prepare_seconds.txt').read_text())+a['seconds_after_input_verification']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('evidence/cm-cross'))
    p.add_argument('--prep-seconds',type=float)
    p.add_argument('--verify-weights',action='store_true')
    a=p.parse_args()
    prep=a.prep_seconds
    if prep is None:
        require(a.folder==Path('evidence/cm-cross'),'provide a matching preparation cost for new runs')
        prep=archived_cost()
    print(json.dumps(summarize(a.folder,prep,a.verify_weights),indent=2,allow_nan=False))
