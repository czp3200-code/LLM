"""Dependency-free validation and domain vetoes for raw3."""
from pathlib import Path
from statistics import mean
import math,json
from token_reference import check
D=Path('evidence/raw3')
def read(p):return json.loads(Path(p).read_bytes())

def gate(lengths,pairs,domains):
    failures=[]
    base=lengths['base'];both=lengths['both']
    if sum(both[d]['tokens']-base[d]['tokens'] for d in domains)>=0:failures.append('overall length')
    for d in domains:
        if both[d]['tokens']>base[d]['tokens']:failures.append('length '+d)
    for seed,(old,new) in pairs.items():
        for d in domains:
            check(all(math.isfinite(a[d]) and a[d]>0 for a in [old,new]),'BPB')
            if new[d]>old[d]:failures.append('BPB '+seed+' '+d)
        if mean(new.values())>=mean(old.values()):failures.append('mean '+seed)
    return failures

def paired(a,b):
    check(len(a)==len(b)==100,'steps')
    for i,(x,y) in enumerate(zip(a,b,strict=True),1):
        check(x['step']==y['step']==i and x['raw']==y['raw'] and len(x['raw'])==64 and x['bytes']==y['bytes']>0 and x['lr']==y['lr'],'step drift')
        for s in [x,y]:
            check(s['tokens']>0 and all(math.isfinite(s[key]) for key in ['loss','grad','lr']),'trace')

def main():
    cfg=read('cfg/raw3.json')
    domains=cfg['domains']
    r=read(D/'scores.json')
    sizes=read(D/'lengths.json')
    f=read(D/'feedback.json')
    check(f['teacher']==read('evidence/vocab32-bpb.json')['arms']['balanced-mix']['checkpoint'],'teacher')
    check(len(set(c['slot'] for c in f['changes']))==len(f['changes'])>0,'duplicate')
    for c in f['changes']:
        check(c['old_bits']>c['split_bits'] and c['gain']>0 and c['pair_bits']>c['estimate'],'loss decision')
    ref=read('evidence/vocab32-fresh.json')
    for d in domains:
        for arm in ['base','multi','swap','both']:
            x=sizes[arm][d]
            check(x['raw']==ref['inputs'][d]['sha256'] and x['tokens']>0,'wrong text')
        check(sizes['base'][d]['tokens']==ref['results']['balanced-mix']['domains'][d]['tokens']==sizes['multi'][d]['tokens'],'context changed length')
        check(sizes['both'][d]['tokens']==sizes['swap'][d]['tokens'],'context changed length')
        check(all(r['base']['panel'][d][k]==r['both']['panel'][d][k] for k in ['raw','bytes']),'panel mismatch')
    pairs={};plans=set();reference=None
    for seed in map(str,cfg['seeds']):
        traces=[];inits=set();scores=[]
        for arm in ['base','both']:
            run=r[arm]['runs'][seed]
            info=run['info']
            check(info['arm']==arm and info['seed']==int(seed),'seed')
            inits.add(info['init']);plans.add(info['plan'])
            traces.append([json.loads(x) for x in (D/(arm+seed+'.jsonl')).read_bytes().splitlines()])
            scores.append({k:run['bits'][k]/r[arm]['panel'][k]['bytes'] for k in domains})
        check(len(inits)==1,'unpaired initialization')
        paired(*traces)
        if reference is not None:paired(reference,traces[0])
        reference=traces[0]
        pairs[seed]=scores
        print('raw3',seed,'bytes',sum(t['bytes'] for t in traces[0]),'tokens',[sum(t['tokens'] for t in ts) for ts in traces])
        for row in scores:print(row,mean(row.values()))
    check(len(plans)==1,'order')
    print('raw3 vetoes',gate(sizes,pairs,domains))
if __name__=='__main__':main()
