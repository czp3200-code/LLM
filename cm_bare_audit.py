"""Rebuild CPU or single-GPU comparison decisions without importing PyTorch or trusting flags."""
import argparse,hashlib,json,math,re,statistics
from pathlib import Path
from cm_bare import protocol,sha,FILES,PANEL,BOOKS
from cm_review import require,first,positive
from cm_cross_review import parse
from cm_bare_cost import stats,exposure70
from cm_audit import verify_result

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def pilot_cost(folder):
    folder=Path(folder)
    groups={'probe':(8,600),'s':(6,1000),'g':(4,800),'w':(8,1000),'r':(8,800),'b':(6,800)}
    names={a+str(i) for a,(m,_) in groups.items() for i in range(m)}
    require(set(x.stem for x in folder.glob('*.json'))==names,'all development runs, including weak results, required')
    scores={}
    for name in sorted(names):
        prefix=name[:-1]
        r=parse(folder/(name+'.json'))
        c=r['config']
        p=r['preset']
        require(r['screen_only'] is True and c['seed']==r['seed']==7330,'improper development data')
        n=groups[prefix][1]
        require([x['step'] for x in r['rows']]==list(range(0 if prefix=='g' else 100,n+1,100)),'screen cadence')
        for point in r['rows']:
            require(len(point['ppl'])==2 and all(positive(v) for v in point['ppl']+[point['loss']]),'screen reading')
        period=p[9] if prefix in ('s','b','w','r') else 0
        costs=stats(c,period,n)
        extra=6*c['vocab']*c['d']*p[6]*2048 if prefix=='g' else 0
        require(positive(r['elapsed']),'missing screen duration')
        scores[name]=dict(steps=n,end_max=max(r['rows'][-1]['ppl']),params=costs['params'],
            first_observed_37=first(r['rows'],37,1),elapsed=r['elapsed'],
            training_and_ns=costs['combined_matmul']+extra,extra_prefix_head=extra)
    return dict(n=len(scores),arms=scores,overlapping_process_s=sum(t['elapsed'] for t in scores.values()),
                training_and_ns=sum(t['training_and_ns'] for t in scores.values()),used_as_acceptance=False)

def validate_score(row):
    require(set(row)=={'nll','ppl','n','correct'} and row['n']==16384 and
            type(row['correct'])==int and 0<=row['correct']<=row['n'],'invalid counts')
    require(len(row['nll'])==4 and all(positive(k) for k in row['nll']) and
            math.isclose(math.exp(statistics.mean(row['nll'])),row['ppl'],rel_tol=1e-10),'inconsistent probability')

BOUNDARY='c701741910515c71925501a1ee74eff5303e2114e15e914a22533d8e2e7138b7'

def interrupted_prefix(folder,boundary):
    require(sha(boundary)==BOUNDARY,'unregistered clock boundary')
    meta=parse(boundary)
    q=protocol()
    labels=[f'{s}-{a}' for s,names in zip(q['seeds'],q['order']) for a in names]
    require(meta['resume_code']==sha('cm_resume_block.py') and meta['protocol']==sha('cfg/cm-bare.json') and
            meta['first_fresh_seed']==7333 and meta['retained']==sorted(labels[:8]) and meta['rerun']==sorted(labels[8:10])
            and set(meta['before'])==set(labels[:10]),'partial seed not rerun in full')
    prior={}
    prev=-1
    for i,name in enumerate(labels[:10]):
        root=folder if i<8 else Path(boundary).parent/'cm-bare-prior'
        file=root/(name+'.json')
        require(sha(file)==meta['before'][name],'old evidence changed')
        r=parse(file)
        require(prev<r['start_ns']<r['end_ns'] and (r['end_ns']-r['start_ns'])/1e9==r['wall_s'],'pre-reset order')
        prev=r['end_ns']
        if i>=8:prior[r['arm']]=r
    return prior

def repeat_drift(folder,runs,boundary):
    records={}
    for arm,old in interrupted_prefix(folder,boundary).items():
        new=runs[7333][arm]
        check_fields=['hashes','seed','arm','device','threads','train_sha','config','torch','work','step','confirmed']
        require(all(old[k]==new[k] for k in check_fields),'incomparable repeated arm')
        x,y=[statistics.mean(q['training_losses'][-100:]) for q in [old,new]]
        drift=abs(x-y)/x
        require(drift<=.01,'repeated block drift')
        records[arm]=dict(relative_last100=drift,same_loss_path=old['training_losses']==new['training_losses'],
                same_weight_bytes=old['weights_sha256']==new['weights_sha256'],same_scores=old['scores']==new['scores'],
                discarded_s=old['wall_s'],discarded_work=old['work']['combined_matmul'])
    return records

def load_runs(folder,proof=None,weights=False,boundary=None):
    folder=Path(folder)
    p=protocol()
    six={q['book'] for q in BOOKS['inputs']}
    used=set(parse('books.json'))|{x['book'] for n in ['cross','depth'] for x in parse('cfg/cm-'+n+'.json')['inputs']}
    manifest=parse('evidence/cm-bare-panels.json')
    require(sha('evidence/cm-bare-panels.json')==PANEL and set(manifest['books'])==six and len(six)==6
            and six.isdisjoint(used) and manifest['protocol']==p['book_lock'],'reused development title')
    for source in BOOKS['inputs']:
        item=manifest['books'][source['book']]
        off=item['offsets']
        require(item['raw']==source['sha256'] and item['targets']==16384 and len(off)==4 and
                off[0]>=0 and off[-1]+4096<item['usable_ids'] and all(v-u>4096 for u,v in zip(off,off[1:])),'external coverage')
    expected={f'{s}-{a}.json' for s in p['seeds'] for a in p['arms']}
    require(set(q.name for q in folder.glob('*.json'))==expected,'missing or extra run')
    require(len(set(p['seeds']))==3 and 7330 not in p['seeds'],'bad protocol')
    src={k:sha(k) for k in FILES}
    environment=None
    seen=set()
    last=-1
    validated={}
    if boundary:interrupted_prefix(folder,boundary)
    for s,order in zip(p['seeds'],p['order'],strict=True):
        require(sorted(order)==sorted(p['arms']),'invalid order')
        if boundary and s==7333:last=-1
        validated[s]={}
        for a in order:
            title=f'{s}-{a}'
            r=parse(folder/(title+'.json'))
            require((r['seed'],r['arm'])==(s,a) and r['hashes']==src,'code or run identity')
            require(r['train_sha']==manifest['original']==parse('evidence/prepare.log')['sha256'],'wrong train stream')
            k,d,l,f,m,w,lr,e,h,period,factor=p['arms'][a]
            c=dict(parse('cfg/cpu.json'),kind=k,d=d,layers=l,ff=f,mix=m,widths=w,lr=lr,emb=e,head=h,seed=s,
                   bf16=r['device']!='cpu',micro=16,accum=1)
            require(c==r['config'] and r['optimizer_period']==period and r['factor']==factor,'wrong optimizer')
            require(r['external_index_bytes']==0 and r['format']=='safetensors/FP32','unexpected inference dependency')
            current=[r[x] for x in ('device','cuda','os','machine','torch','threads')]
            if environment is None:environment=current
            require(current==environment and r['threads']==p['threads'],'mixed environments')
            if c['bf16']:
                require(r['cuda'] and 0<r['gpu_peak']<=r['gpu_reserved'],'unmeasured GPU')
            else:require(r['gpu_peak'] is None and r['gpu_reserved'] is None,'unexpected GPU')
            require(positive(r['rss_at_end']) and positive(r['elapsed_decode']),'missing runtime')
            require(type(r['start_ns']) is type(r['end_ns']) is int and last<r['start_ns']<r['end_ns'] and
                 r['wall_s']==(r['end_ns']-r['start_ns'])/1e9,'wrong order, time or overlap')
            last=r['end_ns']
            loss=r['training_losses']
            require(100<=len(loss)==r['step']<=p['cap'] and all(positive(v) for v in loss),'bad loss')
            history=r['history']
            require([z['step'] for z in history]==list(range(p['interval'],r['step']+1,p['interval'])),'missing measurements')
            before=0.
            for z in history:
                require(before<z['elapsed']<r['wall_s']-r['elapsed_decode'],'bad time')
                require(len(z['ppl'])==2 and all(positive(v) for v in z['ppl']+[z['grad']]) and
                        z['loss']==loss[z['step']-1],'bad validation or training')
                before=z['elapsed']
            hit=first(history,p['stops'][a],p['consecutive'])
            require(r['confirmed'] is (hit is not None) and r['step']==(hit or p['cap']),'invalid early stop')
            require(r['work']==stats(c,period,r['step']),'omitted optimizer or training work')
            require(4*r['work']['params']<r['weight_bytes']<=4*r['work']['params']+65536,'unexplained storage')
            require(set(r['scores'])==six|{'center'},'missing external score')
            for score in r['scores'].values():validate_score(score)
            for hsh in [r['weights_sha256'],r['decoded_sha256']]:require(re.fullmatch(r'[a-f0-9]{64}',hsh),'hash format')
            require(r['weights_sha256'] not in seen,'reused weights')
            seen.add(r['weights_sha256'])
            if weights:require(sha(folder/(title+'.safetensors'))==r['weights_sha256'],'weight corruption')
            validated[s][a]=r
    if proof:
        obj=parse(proof)
        inventory={'model.py','cm_clean_replay.py','jobs.json','valid.bin'}|{k+'.bin' for k in six}|{k[:-5]+'.safetensors' for k in expected}
        require(obj['files']==sorted(inventory) and obj['program']==sha('cm_clean_replay.py') and
                obj['architecture']==sha('model.py'),'replay not isolated')
        require(obj['all_exact'] is True and len(obj['records'])==len(expected),'incomplete rescore')
        found=set()
        for x in obj['records']:
            tag=(x['seed'],x['arm'])
            r=validated[tag[0]][tag[1]]
            require(tag not in found and x['sha']==r['weights_sha256'] and x['tensor_count']==3+9*r['config']['layers'] and
                    x['scores_sha']==digest(r['scores']) and x['decoded']==r['decoded_sha256'],'rescore mismatch')
            found.add(tag)
    return validated

def common_cost(path):
    r=parse(path)
    require(r['panels']==PANEL and r['data']==parse('evidence/prepare.log')['sha256'] and
            r['raw_inputs']==25 and not r['download_included'] and r['source']==sha('cm_bare_prepare.py'),'bad preparation')
    require(positive(r['train_s']) and positive(r['panels_s']) and r['total']==r['train_s']+r['panels_s'],'shared cost')
    return r['total']

def compare(runs,base,candidate,prep):
    p=protocol()
    records=[];quality=[];cost=[]
    for s in p['seeds']:
        a=runs[s][base];b=runs[s][candidate]
        if not (a['confirmed'] and b['confirmed']):quality.append(str(s)+'/censored')
        rel={k:q['ppl']/a['scores'][k]['ppl'] for k,q in b['scores'].items()}
        for k,n in rel.items():
            if n>p['book_and_center_limit']:quality.append(f'{s}/{k}')
        wall=a['wall_s']/b['wall_s']
        total=(a['wall_s']+prep)/(b['wall_s']+prep)
        raw=a['work']['training_matmul']/b['work']['training_matmul']
        work=a['work']['combined_matmul']/b['work']['combined_matmul']
        if min(wall,total)<p['minimum_time']:cost.append(str(s)+'/time')
        if work<p['minimum_work']:cost.append(str(s)+'/work')
        records.append(dict(seed=s,steps=[a['step'],b['step']],time=wall,with_prep=total,model_only=raw,
               with_optimizer=work,ppl_ratios=rel))
    passed=not (quality or cost)
    r=dict(base=base,candidate=candidate,quality_failures=quality,cost_failures=cost,passed=passed,pairs=records,
           work_2x=passed and all(t['with_optimizer']>=p['strong_work'] for t in records),
           wall_2x=passed and all(min(t['time'],t['with_prep'])>=p['stretch_wall'] for t in records))
    if passed:
        r['medians']={k:statistics.median(x[k] for x in records) for k in ('time','with_prep','model_only','with_optimizer')}
    return r

def review(folder,prep_path,proof,weights=False,boundary=None):
    require(proof is not None,'independent forward replay required')
    runs=load_runs(folder,proof,weights,boundary)
    prep=common_cost(prep_path)
    comparisons=[('adam','lean'),('full','lean'),('adam','full'),('adam','solo'),('full','solo'),('lean','solo')]
    parts={candidate+'_vs_'+base:compare(runs,base,candidate,prep) for base,candidate in comparisons}
    accum=[r for runs0 in runs.values() for r in runs0.values()]
    t1={str(r['seed'])+'-'+r['arm']:statistics.mean(r['training_losses'][80:100])/statistics.mean(r['training_losses'][:20]) for r in accum}
    again=repeat_drift(Path(folder),runs,boundary) if boundary else {}
    return dict(common_s=prep,comparisons=parts,t1ratios=t1,weights_only_replayed=True,repeats=again,
        total_child_s=sum(r['wall_s'] for r in accum),total_training_and_ns=sum(r['work']['combined_matmul'] for r in accum),
        hardware70B=False,booked_multiplier=1.0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('evidence/cm-bare'))
    p.add_argument('--prep',type=Path,default=Path('evidence/cm-bare-prep.json'))
    p.add_argument('--proof',type=Path,default=Path('evidence/cm-bare-replay.json'))
    p.add_argument('--weights',action='store_true')
    p.add_argument('--boundary',type=Path)
    a=p.parse_args()
    if a.folder==Path('evidence/cm-bare') and not a.boundary:a.boundary=Path('evidence/cm-bare-boundary.json')
    print(json.dumps(review(a.folder,a.prep,a.proof,a.weights,a.boundary),indent=2,allow_nan=False))
