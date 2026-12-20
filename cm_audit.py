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

