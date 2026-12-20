"""Recompute the fixed decision using the standard library."""
from vocab32 import P
from token_reference import digest,check,stream
from pathlib import Path
import json
def select(record):
    cost={};valid=[];relative={}
    for k,v in record['results'].items():
        r=v['domains']
        cost[k]=sum(r[d]['tokens']/record['inputs'][d]['bytes'] for d in P['domains'])/4
        relative[k]={d:r[d]['tokens']/record['results']['standard']['domains'][d]['tokens'] for d in P['domains']}
        if max(relative[k].values())<=P['raw_limit'] and relative[k]['math']<=1:valid.append(k)
    winner=min(valid,key=lambda k:cost[k])
    return dict(winner=winner,admissible=valid,ratios={k:cost['standard']/c for k,c in cost.items()},
        best_native=min((k for k in valid if '-dp' not in k),key=lambda k:cost[k]),production_credit=1)

def read(p):return json.loads(Path(p).read_bytes())
def summary(d):
    names=P['domains']
    r=d['results']
    ratios={k:{i:v['domains'][i]['tokens']/r['standard']['domains'][i]['tokens'] for i in names} for k,v in r.items()}
    cost=select(d)
    a=r['balanced'];b=r['balanced-mix']
    bits=lambda row:sum(row['domains'][k]['ideal_bits'] for k in names)
    check(bits(a)>0 and 0<bits(b)<=bits(a)+.01,'invalid probability cost')
    for k in names:
        check(a['domains'][k]['counts_sha']==b['domains'][k]['counts_sha'] and
              a['domains'][k]['tokens']==b['domains'][k]['tokens'],'changed segmentation lengths')
        check(b['domains'][k]['ideal_bits']<=a['domains'][k]['ideal_bits']+.01,'cost increased')
    ratio=cost['ratios']['balanced']
    ok='balanced' in cost['admissible']
    return dict(domain_savings={i:1-ratios['balanced'][i] for i in names},ratios=cost['ratios'],
        verified_compression=ok,goal=ok and ratio>=P['ratio_goal'],stretch=ok and ratio>=P['stretch'],
        ideal_cost_drop=1-bits(b)/bits(a),ids_zstd_drop=1-b['ids_zstd']/a['ids_zstd'],
        combined_bytes={k:v['table_zstd']+v['ids_zstd'] for k,v in r.items()},
        raw_zstd=d['raw_zstd'],production_credit=1.0)
def main():
    from vocab_eval import probes
    from token_reference import CFG
    file=Path('evidence/vocab32-dev.json')
    dev=read(file)
    held=read('evidence/vocab32-reserved.json')
    fresh=read('evidence/vocab32-fresh.json')
    ctx=read('evidence/vocab32-context-index.json')
    sets=read('cfg/vocab32-context.json')
    idx=dev['index']
    check(idx['manifest']==digest(CFG.read_bytes()) and idx['config']==digest(Path('cfg/vocab32.json').read_bytes()) and
          idx['source']==digest(Path('vocab32.py').read_bytes()),'source drift')
    check(dev['evaluator']==held['evaluator']==digest(Path('vocab_eval.py').read_bytes()),'eval drift')
    check(held['index']==idx and held['freeze']==digest(file.read_bytes()),'changed holdout contract')
    check(ctx['parent']==idx['models']['phrase24']['sha256'] and ctx['corpus']==idx['corpus']['rows_sha'],'parent drift')
    check(fresh['contract']==digest(stream(sets)) and fresh['manifest']==digest(stream(read('cfg/vocab32-fresh.json'))),'fresh contract')
    arms=[list(P['plans'])+[x+'-dp' for x in list(P['plans'])[1:]],['standard',dev['decision']['winner']],sets['arms']]
    counts=[[997,997,5,1000],[1012,1012,5,1319],[848,2067,5,500]]
    for obj,expected,sizes in zip([dev,held,fresh],arms,counts,strict=True):
        check(list(obj['results'])==expected,'arms')
        check([obj['inputs'][d]['count'] for d in P['domains']]==sizes,'missing examples')
        check(select(obj)==obj.get('decision',obj.get('diagnostic')),'decision drift')
        for x in obj['results'].values():
            check(x['probe_count']==len(probes()),'missing probes')
            for k in P['domains']:
                y=x['domains'][k]
                check(y['checks']==obj['inputs'][k]['count'] and y['tokens']>0 and len(y['counts_sha'])==64,'coverage')
    report=summary(fresh)
    check(report==read('evidence/vocab32-summary.json'),'cost drift')
    transfer=read('evidence/vocab32-transfer.json')
    check(transfer['balanced']==transfer['balanced-mix'],'token counts changed')
    print('32K tokenizer accounting',report['ratios']['balanced'],report['goal'])
if __name__=='__main__':main()
