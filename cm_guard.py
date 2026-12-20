"""Offline rejection gate. No cluster launch and no automatic 70B cost credit."""
import math,json,hashlib,re,statistics,argparse
from pathlib import Path
from cm_plan import load
COMPONENTS=('data','synthetic','search','index','training','communication_extra','storage','recovery','eval','service','review')
DIGEST=re.compile(r'[0-9a-f]{64}')
def check(ok,msg):
    if not ok:raise ValueError(msg)
def number(v,lo=0,hi=math.inf):
    check(type(v) in (int,float) and math.isfinite(v) and lo<=v<=hi,'invalid measurement')
    return v
def hex64(s):
    check(isinstance(s,str) and DIGEST.fullmatch(s),'digest')
def cost(row):
    items=row['cost_usd']
    check(set(items)==set(COMPONENTS),'incomplete or double counted cost')
    total=sum(number(v) for v in items.values())
    check(items['training']>0 and items['eval']>0 and items['service']>0,'empty operating costs')
    for k in ['kwh','gpu_seconds','processed_tokens','unique_tokens','read_bytes','checkpoint_bytes','wall_seconds']:
        check(number(row[k])>0,'missing telemetry '+k)
    check(row['processed_tokens']>=row['unique_tokens'],'impossible exposure')
    check(row['gpu_seconds']<=row['wall_seconds']*512*1.00001,'invalid GPU accounting')
    return total

def evaluate(bundle):
    contract=load()
    q=contract['requirements']
    check(contract['hardware_acceptance'] is False and contract['booked_multiplier']==1,'scope changed')
    check(bundle['schema']==1 and bundle['scope']=='offline_review','protocol')
    fixed=bundle['protocol']
    for k in ('data_hash','tokenizer_hash','split_hash','pricing_hash','workload_hash','baseline_commit_hash','candidate_commit_hash'):
        hex64(fixed[k])
    check(fixed['baseline_commit_hash']!=fixed['candidate_commit_hash'],'unidentified comparator')
    check(fixed['n_requests']>0 and fixed['tokens_per_request']>0,'missing workload')
    check(fixed['vocab']==32768 and fixed['columns']=='model_only','retained model quality must be isolated')
    check(fixed['paired_seeds']==sorted(set(fixed['paired_seeds'])) and len(fixed['paired_seeds'])==5,'predeclared seeds')
    check(all(type(k)==int and k>=0 for k in fixed['paired_seeds']),'seed')
    check(sorted(fixed['thresholds'])==sorted(q['domains']),'incomplete capability suite')
    check(len(bundle['pairs'])==q['seeds'],'unpaired seeds')
    ratios=[]
    seen=set()
    reasons=set()
    for expected,pair in zip(fixed['paired_seeds'],bundle['pairs'],strict=True):
        check(pair['seed']==expected,'seed drift')
        base,test=pair['base'],pair['candidate']
        for key,record in [('baseline_commit_hash',base),('candidate_commit_hash',test)]:
            check(record['commit_hash']==fixed[key] and record['seed']==expected,'wrong source')
            for k in ('data_hash','tokenizer_hash','split_hash','pricing_hash','workload_hash','n_requests','tokens_per_request','vocab','columns'):
                check(fixed[k]==record[k],'unmatched '+k)
            hex64(record['trace_hash'])
            check(record['trace_hash'] not in seen,'reused trace')
            seen.add(record['trace_hash'])
            check(record['completed'] is True and record['checkpoint_verified'] is True,'recovery unverified')
            check(record['safety_reviewed'] is True and record['decontaminated'] is True,'unreviewed data')
            check(record['topology_ranks']==512 and record['declared_cost_coverage']=='all_in','accounting')
            check(68e9<=number(record['total_params'])<=71e9,'capacity mismatch')
            check(0<number(record['active_params'])<=record['total_params'],'active params')
            if record is base:check(record['active_params']==record['total_params'],'dense control required')
            if number(record['safety_failures'])>q['safety_failures']:reasons.add('safety')
            if number(record['memory_margin'],0,1)<q['memory_margin']:reasons.add('headroom')
            if number(record['dropped_routes'])>q['allowed_drops']:reasons.add('dropped routes')
            if number(record['expert_ratio_p99'],1)>q['max_expert_ratio_p99']:reasons.add('load skew')
            check(number(record['p99_ms'])>0,'latency')
            check(set(record['quality'])==set(q['domains']),'domain omission')
        b=cost(base)
        c=cost(test)
        ratios.append(b/c)
        if test['p99_ms']>q['max_p99_latency_ratio']*base['p99_ms']:reasons.add('p99 latency')
        for domain in q['domains']:
            ab,ac=base['quality'][domain],test['quality'][domain]
            lengths={str(k) for k in q['required_contexts']}
            check(set(ab)==set(ac)==lengths and set(fixed['thresholds'][domain])==lengths,'context omission')
            for ctx in lengths:
                left,right=ab[ctx],ac[ctx]
                target=fixed['thresholds'][domain][ctx]
                check(left['examples']==right['examples'] and number(left['examples'])>=1000,'unmatched domain sample')
                hex64(left['sample_hash'])
                check(left['sample_hash']==right['sample_hash']==target['sample_hash'],'selection drift')
                # Conservative confidence bounds, not just the point estimates.
                for x in (left,right):
                    if number(x['nll_upper'])>number(target['max_nll'],1e-9) or number(x['accuracy_lower_pp'],0,100)<number(target['min_acc_pp'],1e-9,100):
                        reasons.add('absolute '+domain+'/'+ctx)
                if number(right['paired_delta_nll_upper'],-100,100)>math.log(q['max_domain_ppl_ratio']):
                    reasons.add('PPL '+domain+'/'+ctx)
                if number(right['paired_delta_accuracy_lower_pp'],-100,100)<q['min_task_delta_pp']:
                    reasons.add('accuracy '+domain+'/'+ctx)
    # n=5 only, one-sided 95% Student-t on paired log costs. No per-step pseudo-replication.
    check(len(ratios)==5,'needs DF=4')
    logs=[math.log(r) for r in ratios]
    lcb=math.exp(statistics.mean(logs)-2.131846786*statistics.stdev(logs)/math.sqrt(5))
    if min(ratios)<q['worst_pair']:reasons.add('weak pair')
    if lcb<q['cost_ratio_lcb']:reasons.add('cost lower bound')
    return dict(eligible_for_independent_review=not reasons,reasons=sorted(reasons),point_ratios=ratios,
                cost_geomean=math.exp(statistics.mean(logs)),cost_lcb95=lcb,
                stretch_numeric_only=not reasons and lcb>=q['stretch_ratio'],
                hardware_accepted=False,booked_multiplier=1.,auto_promote=False)

def sealed(path,protocol_hash):
    hex64(protocol_hash)
    def exact(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    bundle=json.loads(Path(path).read_text(encoding='utf-8'))
    check(exact(bundle['protocol'])==protocol_hash,'predeclared protocol digest mismatch')
    return evaluate(bundle)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--bundle',type=Path)
    cli.add_argument('--protocol-sha256')
    a=cli.parse_args()
    if a.bundle is None:
        print(json.dumps(dict(status='NO_EXTERNAL_EVIDENCE',hardware_accepted=False,booked_multiplier=1.,auto_promote=False)))
    else:
        d=sealed(a.bundle,a.protocol_sha256)
        print(json.dumps(d,indent=2))
        if not d['eligible_for_independent_review']:raise SystemExit(2)

