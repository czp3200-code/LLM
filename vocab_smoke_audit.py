"""Recompute metrics without requiring training dependencies."""
import math,json,hashlib,statistics
from pathlib import Path

def check(ok):
    if not ok:raise ValueError('inconsistent 32K smoke evidence')

def main():
    def read(p):return json.loads(Path(p).read_bytes())
    cfg=read('cfg/byte32-smoke.json')
    result=read('evidence/vocab32-bpb.json')
    identities=set()
    for arm in ['standard','balanced','balanced-mix']:
        path='evidence/vocab32-traces/'+arm
        run,pack=read(path+'.json'),read(path+'.meta.json')
        check(run['config']==cfg and cfg['seed']==7421 and run['params']==8942464)
        check(run['sha']==pack['sha256'] and pack['arm']==arm)
        for name,h in run['source'].items():check(hashlib.sha256(Path(name).read_bytes()).hexdigest()==h)
        identities.add(tuple(pack['counts'][k]['raw'] for k in ['train','valid']))
        trace=list(map(json.loads,Path(path+'.jsonl').read_bytes().splitlines()))
        train=[r for r in trace if r['event']=='train']
        check([r['step'] for r in train]==list(range(1,101)) and trace[-1]['event']=='finish')
        loss=[r['loss'] for r in train]
        check(all(math.isfinite(x) and x>0 for x in loss))
        first,last=map(statistics.mean,[loss[:20],loss[-20:]])
        val={r['step']:r['val'] for r in trace if r['event']=='eval'}
        scores=result['arms'][arm]['scores']
        check(len(scores)==4 and scores.keys()==result['raw'].keys())
        bits=[]
        for k,r in scores.items():
            x=r['nll']/math.log(2)/result['raw'][k]['bytes']
            check(math.isfinite(x) and x>0 and math.isclose(x,r['bpb']))
            bits.append(x)
        print(arm,'first last ratio val0 val100 meanBPB',first,last,last/first,val[0],val[100],statistics.mean(bits))
    check(len(identities)==1)
if __name__=='__main__':main()
