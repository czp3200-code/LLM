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
