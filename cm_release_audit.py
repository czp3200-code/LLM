"""Replay both native transport and logical repartition evidence without torch."""
from pathlib import Path
import hashlib
from cm_cross_review import summarize,archived_cost,parse
from cm_review import require
from cm_audit import verify_result

def digest(filename):return hashlib.sha256(Path(filename).read_bytes()).hexdigest()
def native():
    envelope=parse('evidence/cm-ep-gloo-ci.json')
    obj=envelope['native']
    require(envelope['commit']=='f062cefef44b70de8072d8b7bf296acd04924a73' and envelope['run_id']==50590143257
            and envelope['job_id']==156102083807 and envelope['run_status']=='success','unrecognized run')
    for k in ('native_step','tests_step'):
        require(envelope[k]['status']=='completed' and envelope[k]['conclusion']=='success','failed CI step')
    ref=parse('evidence/cm-ep-1.json')
    for f in ['source','tolerance','seed','scope','device','dtype','torch','hardware70B','booked_multiplier']:
        require(ref[f]==obj[f],'Gloo reference mismatch '+f)
    require(obj['backend']=='gloo' and len(obj['ranks'])==2 and len(set(z['pid'] for z in obj['ranks']))==2,'two Gloo processes')
    maxima={k:0. for k in ref['tolerance']}
    for i,row in enumerate(obj['ranks']):
        require(row['rank']==i,'missing rank')
        for actual,expected in zip(row['cases'],ref['ranks'][i]['cases'],strict=True):
            for k in ('k','forced_empty','inputs','owners','gradient_tensors','inactive_tensors'):
                require(actual[k]==expected[k],'case mismatch '+k)
            require(set(actual['max_abs'])==set(maxima),'metric omission')
            require(abs(actual['nll_merged']-actual['nll_full'])==actual['max_abs']['nll'],'merged loss')
            for metric,bound in ref['tolerance'].items():
                err=actual['max_abs'][metric]
                require(0<=err<=bound,'native Gloo discrepancy')
                maxima[metric]=max(maxima[metric],err)
    print('Native CPU Gloo CI',envelope['run_id'],'worst absolute errors',maxima)

def transition():
    r=parse('evidence/cm-transition.json')
    paths=['cm_transition_check.py','cm_transition.py','cm_joint.py','cm_experts.py','cm_plan.py','model.py','ckpt.py','cfg/cm-70b.json']
    require(r['sources']=={n:digest(n) for n in paths},'migration source')
    require(not r['hardware70B'] and r['booked_multiplier']==1. and r['immediate_logits_max_abs']==0.,'migration scope')
    require((r['old_shards'],r['new_shards'])==(3,10),'wrong shard count')
    require(r['from_mesh']==dict(pp=1,ep=2,tp=1,replicas=4) and r['to_mesh']==dict(pp=2,ep=4,tp=1,replicas=1),'wrong mesh')
    require(r['reference']==r['resumed'] and [x['step'] for x in r['before']+r['resumed']]==[1,2,3,4,5],'continuation diverged')
    require(r['initial']['empty']>0 and r['initial']['live']==r['before'][-1]['after']['live'] and
            r['resumed'][-1]['after']['live']>r['initial']['live'],'new branch state')
    require([x['dispatch'] for x in r['before']+r['resumed']]==[480]*2+[960]*3,'incomplete expert dispatch')
    require(r['negative_controls']==['wrong_data','wrong_model','wrong_anchor','no_commit','corrupt_expert','change_router'],'negative controls')
    plan=r['plan']
    require(not plan['hardware_accepted'] and plan['booked_multiplier']==1.,'production budget')
    profiles=plan['profiles']
    require([j['k'] for j in profiles]==[2,4],'coverage')
    require({k:v for k,v in profiles[0].items() if k!='k'}=={k:v for k,v in profiles[1].items() if k!='k'},'K changed tensor mapping')
    for j in profiles:
        require(j['late_params']==69233676288 and (j['old_files'],j['new_files'])==(36,72),'scale plan drift')
        require(j['all_moments_bytes']-j['new_bytes']==j['lazy_omitted_bytes']>0,'Adam accounting error')
    print('Cold restart and logical PP/EP migration: three resumed updates match. 70B meta only.')

def main():
    native()
    transition()
    report=summarize(Path('evidence/cm-cross'),archived_cost())
    verify_result(report,parse('evidence/cm-cross-summary.json'),'transfer')
    print('Six books, three seeds, three arms. Comparison gates:',{k:v['accepted'] for k,v in report['comparisons'].items()})
    from cm_depth_review import review,common_cost
    follow=review(Path('evidence/cm-depth'),common_cost())
    verify_result(follow,parse('evidence/cm-depth-summary.json'),'staged depth')
    require(report['comparisons']['shared']['failed']==['7312/with_preparation'] and
            not report['passes_both'] and not follow['promote_fixture_growth'],'prior failures must stay visible')
    print('Four more books, staged depth:',{k:v['passed'] for k,v in follow['verdict'].items()})
    print('No transfer of CPU ratios to the 3090 or 70B.')
if __name__=='__main__':main()
