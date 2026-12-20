"""Recompute all stage costs and rejection decisions using the Python standard library."""
import hashlib,json,math,statistics
from pathlib import Path
from cm_review import review,require
from direct_review import compare
from cm_plan import plan
from cm_joint import plan_joint

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def verify_result(actual,expected,scope):
    if isinstance(actual,dict):
        require(type(expected) is dict and set(actual)==set(expected),scope+' keys')
        for k in actual: verify_result(actual[k],expected[k],scope+'/'+k)
    elif isinstance(actual,list):
        require(type(expected) is list and len(actual)==len(expected),scope+' length')
        for v,w in zip(actual,expected,strict=True):verify_result(v,w,scope+'/item')
    elif type(actual)==float:
        require(type(expected) in (int,float) and math.isfinite(expected) and math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-11),scope)
    else:require(type(actual)==type(expected) and actual==expected,scope)
def check_ep(first,second):
    bounds={'nll':2e-6,'gradient':2e-6,'parameter':2e-5,'logits':1e-4,'moment':2e-6}
    files=['cm_ep_check.py','cm_experts.py','model.py','cfg/cm-70b.json','cm_plan.py']
    digest={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in files}
    for test in [first,second]:
        require(test['source']==digest and test['scope']=='reduced_CPU_algebra','EP scope or code drift')
        require(test['hardware70B'] is False and test['booked_multiplier']==1.,'invalid credit')
        require((test['backend'],test['device'],test['dtype'],test['seed'])==('files','cpu','float32',7310),'wrong EP runtime')
        require(test['tolerance']==bounds,'changed EP bounds')
        runs=test['ranks']
        require(len(runs)==len({r['pid'] for r in runs})==2,'missing EP worker')
        for i,r in enumerate(runs):
            require((r['rank'],r['exchanges'],r['sums'])==(i,280,264),'missing collective')
            cases=r['cases']
            require([(a['k'],a['forced_empty']) for a in cases]==[(2,False),(2,True),(4,False),(4,True)],'EP cases')
            for j,a in enumerate(cases):
                other=runs[1-i]['cases'][j]
                require(a['owners']==other['owners'] and a['inputs']==16*(i+1),'ownership disagreement')
                x,y=a['owners']
                require(x+y==48*5*a['k'] and x>0 and y>=0 and (y==0)==a['forced_empty'],'lost top-k routes')
                require(a['gradient_tensors']+a['inactive_tensors']==122 and a['gradient_tensors']>0,'parameter count')
                if a['forced_empty'] and i==1:require(a['inactive_tensors']==60,'idle owner got gradients')
                require(a['nll_full']==other['nll_full'] and a['nll_merged']==other['nll_merged'],'NLL disagreement')
                require(abs(a['nll_full']-a['nll_merged'])==a['max_abs']['nll'],'wrong NLL error')
                require(set(a['max_abs'])==set(bounds),'missing error')
                for k,v in a['max_abs'].items():require(0<=v<=bounds[k],'EP discrepancy '+k)
    for run in [first,second]:
        for r in run['ranks']:del r['pid']
    require(first==second,'two CPU EP replays diverged')
    print('EP2 file transport, two process launches and four cases each. Separate from native Gloo. No NCCL credit.')

def main():
    root=Path('evidence')
    trial=review(root/'cm-v2')
    verify_result(trial,read(root/'cm-v2-summary.json'),'factorial')
    r=trial['comparison']['joint']
    print('V2 paired at 35',round(r['median'],5),'fixture:',trial['promote_fixture_only'])
    for path,did in [('cm-direct',False),('cm-margin',True)]:
        run=compare(root/path,margin=did)
        verify_result(run,read(root/(path+'-summary.json')),path)
        require(run['booked_multiplier']==1.,path+' credit')
        if not did:require(not run['all_pairs_pass'] and len(run['rejections'])==2,'failed runs must stay visible')
        print(path,run['all_pairs_pass'],run.get('medians',run['rejections']))
    scale=read(root/'cm-70b-plan.json')
    joint=read(root/'cm-70b-joint.json')
    require(scale['meta_verified'] and joint['meta_phase_checked'],'missing stored meta verification')
    # Recompute pure arithmetic only. Meta allocation is rechecked by cm_plan.py and cm_joint.py.
    verify_result(plan(False),{**scale,'meta_verified':False},'70b')
    verify_result(plan_joint(False),{**joint,'meta_phase_checked':False},'70b-joint')
    n=sum(a['grid_size'] for d in scale['profiles'] for a in d['alternatives'])
    m=sum(len(stage['grids']) for row in joint['rows'] for stage in row['scenarios'])
    require(n==3888 and m==216,'scenario count')
    print('70B scenario calculations',n,m,'no hardware credit',joint['budget_multiplier'])
    check_ep(read(root/'cm-ep-1.json'),read(root/'cm-ep-2.json'))
    grow=read(root/'cm-growth-audit.json')
    require(grow['source']==hashlib.sha256(Path('cm_check_growth.py').read_bytes()).hexdigest(),'growth source')
    require(grow['dense']['logits_max_abs']==0 and grow['reduced_experts']['post_reload_max_abs']==0 and
            grow['dense']['new_branches_updated'] and not grow['hardware70B'],'growth evidence')
    t1,t2=([json.loads(s) for s in (root/(k+'.jsonl')).read_text().splitlines()] for k in ['growth-before','growth-after'])
    before,after=([x for x in rows if x['event']=='eval'] for rows in [t1,t2])
    require(before[-1]==after[0] and before[-1]['step']==60 and after[-1]['step']==120,'checkpoint transition')
    require([x['cursor'] for x in t1+t2 if x['event']=='train']==list(range(1,121)),'skipped sample')
    require(read(root/'cm-score.json')['mode']=='diagnostic_only','score must stay separate')
    print('Growth transition, cursor and diagnostic scope OK. Hardware acceptance remains disabled for 70B.')
if __name__=='__main__':main()

