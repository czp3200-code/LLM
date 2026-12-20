"""Recompute every cross-book and cost check from the preserved records, no PyTorch required."""
import math,statistics,argparse,json
from pathlib import Path
from cm_tail import Q,SOURCES,TEST,tags,average_work
from cm_bare import protocol,BOOKS,sha
from cm_bare_audit import digest,parse,require,positive,validate_score,first
from cm_audit import verify_result

def panels():
    ids={x['book'] for x in TEST['inputs']}
    old={x['book'] for x in BOOKS['inputs']}
    others=set(parse('books.json'))|{t['book'] for n in ['depth','cross'] for t in parse('cfg/cm-'+n+'.json')['inputs']}
    require(len(ids)==len(old)==6 and ids.isdisjoint(others|old),'test contamination')
    man='evidence/cm-tail-panels.json'
    info=parse(man)
    prep=parse('evidence/cm-tail-prep.json')
    require(sha(man)==prep['manifest']==Q['panel'] and positive(prep['seconds_after_input_verification']),'new data')
    require(info['protocol']==sha('cfg/cm-tail-books.json') and set(info['books'])==ids,'panel coverage')
    require(info['original']==parse('evidence/prepare.log')['sha256'],'stream mismatch')
    for item in TEST['inputs']:
        x=info['books'][item['book']]
        offs=[x['usable_ids']*i//8-2048 for i in [1,3,5,7]]
        require(x['offsets']==offs and offs[0]>=0 and offs[-1]+4096<x['usable_ids'] and
                all(v-u>4096 for u,v in zip(offs,offs[1:])) and x['raw']==item['sha256'] and x['targets']==16384,'bad windows')
    return sorted(old),sorted(ids)

def ordering():
    names=Q['order'][0]
    require(set(names)=={'adam','full','lean'} and len(set(Q['seeds']))==3 and
            set(Q['seeds']).isdisjoint([7330]+protocol()['seeds']),'seed reuse')
    for row in Q['order']+list(zip(*Q['order'])):
        require(sorted(row)==sorted(names),'unbalanced crossover')
    return [(seed,arm) for row in Q['order'] for seed,arm in zip(Q['seeds'],row,strict=True)]

def load(folder,weights=False,serial_host=None):
    folder=Path(folder)
    old,new=panels()
    paths=ordering()
    require({p.name for p in folder.glob('*.json')}=={f'{s}-{a}.json' for s,a in paths}|{'replay.json'},'trial inventory')
    sources={p:sha(p) for p in SOURCES}
    if serial_host is not None:
        from cm_machine import require_3090
        from cm_tail_gpu import GPU_SOURCES
        require_3090(serial_host)
        sources.update({p:sha(p) for p in GPU_SOURCES})
    cfg=protocol()
    runs={};seen=set();host=set()
    for s,a in paths:
        r=parse(folder/f'{s}-{a}.json')
        require(r['source']==sources and r['train_sha']==parse('evidence/prepare.log')['sha256'],'integrity')
        gpu=serial_host is not None
        require((r['seed'],r['arm'],r['device'],r['threads'])==(s,a,'cuda:0' if gpu else 'cpu',2),'wrong worker')
        if gpu:
            require(all(r[k]==serial_host[k] for k in ('cuda','torch')) and r['card']==serial_host['device']
                and 0<r['peak']<=r['reserved']<=serial_host['vram'],'incompatible GPU result')
        host.add(r['torch'])
        k,d,l,f,m,w,lr,e,h,period,factor=cfg['arms'][a]
        c=dict(parse('cfg/cpu.json'),kind=k,d=d,layers=l,ff=f,mix=m,widths=w,lr=lr,emb=e,head=h,
               seed=s,bf16=gpu,micro=16,accum=1)
        require(c==r['config'],'changed profile')
        require(0<r['start_ns']<r['end_ns'] and r['wall_s']==(r['end_ns']-r['start_ns'])/1e9,'duration')
        n=r['step'];history=r['history']
        require(len(r['losses'])==n and 100<=n<=cfg['cap'] and all(positive(t) for t in r['losses']),'bad loss')
        require([h['step'] for h in history]==list(range(20,n+1,20)),'check spacing')
        for point in history:
            require(len(point['ppl'])==2 and all(positive(z) for z in point['ppl']+[point['grad']])
                   and point['loss']==r['losses'][point['step']-1],'training history')
        require(len(r['ema_val'])==2 and all(positive(t) for t in r['ema_val']),'ema validation')
        at=first(history,Q['target'],Q['consecutive'])
        require(n==(Q['lean_steps'] if a=='lean' else (at or cfg['cap'])),'stopping rule')
        require(r['work']==average_work(c,period,n),'cost omitted')
        require(set(r['files'])=={'ema','raw'},'paired weights')
        for v,h in r['files'].items():
            require(len(h)==64 and all(z in 'abcdef0123456789' for z in h) and h not in seen,'invalid weight identity')
            if weights:require(sha(folder/f'{s}-{a}-{v}.safetensors')==h,'weight bytes')
            seen.add(h)
        r['qualified']=max(max(t['ppl']) for t in history[-2:])<=Q['target'] and max(r['ema_val'])<=Q['target']
        runs[s,a]=r
    require(len(host)==1,'torch mismatch')
    last=0
    for i in range(0,len(paths),3):
        row=[runs[k] for k in paths[i:i+3]]
        if serial_host is None:
            require(last<min(x['start_ns'] for x in row) and max(x['start_ns'] for x in row)<min(x['end_ns'] for x in row),'bad round schedule')
        else:
            for x in row:
                require(x['start_ns']>last,'not serial')
                last=x['end_ns']
        last=max(x['end_ns'] for x in row)
    obj=parse(folder/'replay.json')
    expected={'cm_tail_score.py','cm_clean_replay.py','model.py','jobs.json','valid.bin'}|{k+'.bin' for k in old+new}
    expected.update(f'{s}-{a}-{v}.safetensors' for s,a,v in tags())
    require(obj['inventory']==sorted(expected) and obj['source']==sha('cm_tail.py') and obj['books']==old+new,'clean input set')
    for (s,a,v),item in zip(tags(),obj['records'],strict=True):
        r=runs[s,a]
        require(item['seed']==s and item['arm']==a+'-'+v and item['sha']==r['files'][v]
                and item['tensor_count']==3+9*r['config']['layers'],'replay identity')
        scores=item['scores']
        require(set(scores)==set(new+old+['center']),'test coverage')
        for score in scores.values():validate_score(score)
        require(digest(scores)==item['scores_sha'],'rescore mismatch')
        r[v]=scores
    return runs

def compare(runs,base,v):
    old,new=panels()
    failures=[];cost=[];pairs=[]
    for s in Q['seeds']:
        a=runs[s,base];b=runs[s,'lean']
        if not a['qualified'] or not b['qualified']:failures.append(str(s)+'/validation')
        rel={k:b[v][k]['ppl']/a[v][k]['ppl'] for k in new+old+['center']}
        for k,x in rel.items():
            if x>Q['limit']:failures.append(f'{s}/{k}')
        ratio=a['work']['proxy']/b['work']['proxy']
        if ratio<Q['work']:cost.append(s)
        pairs.append(dict(seed=s,steps=[a['step'],b['step']],ppl_ratios=rel,with_optimizer=ratio,
            matmuls_only=a['work']['combined_matmul']/b['work']['combined_matmul'],
            worst_new=max(rel[k] for k in new),worst_previous=max(rel[k] for k in old),
            seconds_concurrent=[a['wall_s'],b['wall_s']]))
    ok=not (failures or cost)
    result=dict(version=v,base=base,quality_failures=failures,cost_failures=cost,passed=ok,pairs=pairs,
                strong=ok and all(z['with_optimizer']>=Q['strong'] for z in pairs))
    if ok:
        result['median_work_ratio']=statistics.median(z['with_optimizer'] for z in pairs)
        result['floor']=min(z['with_optimizer'] for z in pairs)
    return result

def report(folder,weights=False):
    data=load(folder,weights)
    ratios={f'{s}-{a}':{k:r['ema'][k]['ppl']/x['ppl'] for k,x in r['raw'].items()} for (s,a),r in data.items()}
    return dict(comparisons={f'{v}_vs_{k}':compare(data,k,v) for v in ['ema','raw'] for k in ['adam','full']},
        ema_over_raw=ratios,first100={f'{s}-{a}':statistics.mean(r['losses'][80:100])/statistics.mean(r['losses'][:20]) for (s,a),r in data.items()},
        estimated_ops=sum(r['work']['proxy'] for r in data.values()),
        block_wall_s=(max(r['end_ns'] for r in data.values())-min(r['start_ns'] for r in data.values()))/1e9,
        no_wall_credit=True,booked_multiplier=1.,deployment=False)

def main():
    obj=report('evidence/cm-tail')
    verify_result(obj,parse('evidence/cm-tail-summary.json'),'follow-up')
    for k,v in obj['comparisons'].items():print(k,'pass',v['passed'],'strong',v['strong'],'quality misses',len(v['quality_failures']))
    print('No single-device time or production credit.')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path,default=Path('evidence/cm-tail'))
    cli.add_argument('--weights',action='store_true')
    a=cli.parse_args()
    print(json.dumps(report(a.folder,a.weights),indent=2,allow_nan=False))
