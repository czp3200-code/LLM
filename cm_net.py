"""Marginal proxy versus research-inclusive work. Never amortize rejected comparisons."""
from cm_tail_audit import report,load,parse
from cm_gain import locked_rerun
from cm_bare_audit import pilot_cost
from cm_audit import verify_result
import math,json

def ledger():
    old=locked_rerun()
    x=report('evidence/cm-tail')
    runs=load('evidence/cm-tail')
    total=dict(screen=pilot_cost('evidence/cm-screen')['training_and_ns'],first=old['total_training_and_ns'],
               interrupted=sum(a['discarded_work'] for a in old['repeats'].values()),
               followup=x['estimated_ops'])
    spent=sum(total.values())
    items={}
    for key,comparison in x['comparisons'].items():
        base=comparison['base']
        a=sum(r['work']['proxy'] for (s,k),r in runs.items() if k==base)/3
        b=sum(r['work']['proxy'] for (s,k),r in runs.items() if k=='lean')/3
        row=dict(passed=comparison['passed'],mean_base=a,mean_candidate=b,
                 first_net_saving_at=None,first_net_double_at=None)
        if comparison['passed'] and a>b:
            row['first_net_saving_at']=math.floor(spent/(a-b))+1
            if a>2*b:row['first_net_double_at']=math.ceil(2*spent/(a-2*b))
        items[key]=row
    return dict(costs=total,work=spent,comparisons=items,credit=1.,scope='This phase only. Modelled operations, not elapsed time.')
def main():
    result=ledger()
    verify_result(result,parse('evidence/cm-net.json'),'cost recovery')
    print('Research spend, estimated ops',result['work'])
if __name__=='__main__':print(json.dumps(ledger(),indent=2,allow_nan=False))
