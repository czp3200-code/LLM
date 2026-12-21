"""Pure Python, reports failures as outcomes rather than discarding runs."""
from pathlib import Path
import json,statistics,math,hashlib

def check(x):
    if not x:raise ValueError('inconsistent MDL experiment')

def read(p):return json.loads(Path(p).read_bytes())

def audit(data,full):
    old=read('evidence/vocab32-fresh.json')
    base=data['balanced-mix'];candidate=data['mdl']
    check(base['meta']==read('evidence/vocab32-traces/balanced-mix.meta.json'))
    check(full['dictionary']==candidate['meta']['sha256']['dictionary.json'])
    for split in ['train','valid']:
        check(candidate['meta']['counts'][split]['raw']==base['meta']['counts'][split]['raw'])
    totals=[0.,0.,0.]
    check(full['domains'].keys()==old['inputs'].keys()==base['domains'].keys()==candidate['domains'].keys())
    for k,v in full['domains'].items():
        expected=old['inputs'][k]
        check((v['raw'],v['checks'],v['bytes'])==(expected['sha256'],expected['count'],expected['bytes']))
        a,b=base['domains'][k],candidate['domains'][k]
        check(all(a[x]==b[x] for x in ['bytes','records','raw']) and v['tokens']>0)
        counts=[old['results'][m]['domains'][k]['tokens'] for m in ['standard','balanced-mix']]+[v['tokens']]
        print(k,'full',counts,'panel',a['tokens'],b['tokens'])
        for i,n in enumerate(counts):totals[i]+=n/v['bytes']
    print('equal-byte vs standard, vs mix',totals[0]/totals[2],totals[1]/totals[2])
    for seed,names in [('7421',['balanced-mix','mdl1']),('7422',['control2','mdl2'])]:
        config=read('cfg/byte32-smoke.json')
        config['seed']=int(seed)
        bpbs=[]
        for arm,name in zip([base,candidate],names,strict=True):
            p='evidence/vocab32-traces/'+name
            meta=read(p+'.json')
            check(meta['config']==config and meta['sha']==arm['meta']['sha256'] and meta['params']==8942464)
            for f,h in meta['source'].items():check(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h)
            trace=list(map(json.loads,Path(p+'.jsonl').read_bytes().splitlines()))
            tr=[r for r in trace if r['event']=='train']
            check([x['step'] for x in tr]==list(range(1,101)) and trace[-1]['event']=='finish')
            loss=[x['loss'] for x in tr]
            check(all(math.isfinite(x) and x>0 for x in loss))
            scores=arm['runs'][seed]
            check(len(scores['checkpoint'])==64 and scores['bits'].keys()==full['domains'].keys())
            if name=='balanced-mix':check(scores['checkpoint']==read('evidence/vocab32-bpb.json')['arms'][name]['checkpoint'])
            bpb=[scores['bits'][k]/arm['domains'][k]['bytes'] for k in full['domains']]
            check(all(math.isfinite(x) and x>0 for x in bpb))
            bpbs.append(bpb)
            print(seed,name,'loss ratio',sum(loss[-20:])/sum(loss[:20]),'BPB',statistics.mean(bpb),bpb)
        print('relative BPB change',statistics.mean(bpbs[1])/statistics.mean(bpbs[0])-1)
def main():audit(read('evidence/vocab32-mdl.json'),read('evidence/vocab32-mdl-full.json'))
if __name__=='__main__':main()
