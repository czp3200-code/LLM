"""Standard-library audit: compare against both controls, keep every failed condition visible."""
import math,statistics,json
from pathlib import Path
from cm_bare_audit import review,parse,pilot_cost,require,verify_result,positive,sha,exposure70
from cm_matrix_plan import full_report,accounting,block
from cm_pair_train import planner,profile

def locked_rerun():
    return review(Path('evidence/cm-bare'),'evidence/cm-bare-prep.json','evidence/cm-bare-replay.json',
                  boundary=Path('evidence/cm-bare-boundary.json'))

def validate_matrix(env):
    require((env['run'],env['job'],env['commit'])==(50621419875,156199719598,'bf5684089335ef414033ddfc61514d6dff6822a4'),'wrong CI record')
    obj=env['measurement']
    require(obj['sources']=={p:sha(p) for p in ['cm_matrix.py','cm_matrix_plan.py','cm_matrix_test.py','cm_spectral.py']},'matrix source')
    require(obj['booked_multiplier']==1 and obj['hardware70B'] is False,'unearned scale credit')
    ranks=obj['ranks']
    require([r['rank'] for r in ranks]==[0,1],'ranks')
    require(ranks[0]['times']==ranks[1]['times'] and [x['d'] for x in ranks[0]['times']]==[64,192,384],'timing coverage')
    for t in ranks[0]['times']:
        d=t['d']
        verify_result(accounting(block(d,d//4,7*d//2),2),t['volume'],'TP volume')
        require(len(t['raw'])==10 and all(positive(x[r]) for x in t['raw'] for r in ['replicated','owned']),'sample')
        ratio=statistics.median(z['replicated'] for z in t['raw'])/statistics.median(z['owned'] for z in t['raw'])
        require(math.isclose(ratio,t['ratio_of_medians'],rel_tol=1e-12),'speed estimate')
    for r in ranks:
        require(r['guards']==2 and r['exact_updates']==4 and [x['n'] for x in r['cases']]==[1,4,7]
                and all(x['bitwise'] for x in r['cases']),'missing ownership check')
        seen=set()
        for x in r['gram']:
            require(x['segments'] in [[1]*5,[2,3],[5]] and x['case'] in ['random','low_rank','rank_one','zero'],'unknown test')
            require(all(math.isfinite(z) and z>=0 for z in [x['max_abs'],x['rel']]),'bad error')
            require(x['ok'] is (x['max_abs']<=5e-5 and x['rel']<=1e-4),'numerical gate')
            seen.add((tuple(x['dims']),x['case'],len(x['segments'])))
        require(len(seen)==len(r['gram'])==48,'missing stress case')
    for k,item in zip([5,2,1],obj['summary'],strict=True):
        rows=[x for r in ranks for x in r['gram'] if len(x['segments'])==k]
        expected=dict(reductions=k,compared=32,failed=sum(not x['ok'] for x in rows),
                      worst_abs=max(x['max_abs'] for x in rows),worst_rel=max(x['rel'] for x in rows))
        verify_result(expected,item,'numeric control')
        require(item['failed']>0,'numerical misses removed')
    return [x['ratio_of_medians'] for x in ranks[0]['times']]

def validate_restart(env):
    require((env['run'],env['job'],env['commit'])==(50621716377,156200648865,'d43fa8ee1c9c3ba41cd0fbf6a5183296fc780514'),'wrong restart proof')
    r=env['measurement']
    require(r['test']==sha('cm_pair_check.py') and r['source']=={k:sha(k) for k in
            ['cm_pair_train.py','cm_spectral.py','model.py','train.py','ckpt.py','cm_bare_cost.py']},'restart code')
    require(r['hardware_1b'] is False and r['booked_multiplier']==1,'unearned 1B')
    for k,n in [('adam',85),('muon',57)]:
        a=r['results'][k]
        require([z['step'] for z in a['resumed']]==[5,6,7,8] and a['reference']==a['resumed'] and a['tensors']==n,'resume drift')
        require(a['rejected']==['wrong optimizer','wrong anchor','wrong data','corrupt shard'],'missing negative control')
    require([x['lr'] for x in r['results']['adam']['resumed']]==[x['lr'] for x in r['results']['muon']['resumed']],'rates')

def main():
    verify_result(pilot_cost('evidence/cm-screen'),parse('evidence/cm-screen-work.json'),'screen')
    verify_result(exposure70(),parse('evidence/cm-spectral-70b.json'),'scale')
    verify_result(full_report(),parse('evidence/cm-owner-scale.json'),'owner map')
    verify_result(planner(profile('1b','cuda')),parse('evidence/cm-1b-optimizer.json'),'1b')
    print('Owner: synthetic CPU, ratios for isolated operations',validate_matrix(parse('evidence/cm-matrix-gloo.json')))
    validate_restart(parse('evidence/cm-pair-restart.json'))
    print('Matched AdamW and Muon restart, fixture only.')
    report=locked_rerun()
    verify_result(report,parse('evidence/cm-bare-summary.json'),'weight-only')
    for name,v in report['comparisons'].items():
        print(name,v['passed'],v.get('medians',v['quality_failures']+v['cost_failures']))
    print('No deployment or hardware budget credit.')
if __name__=='__main__':main()
