"""Recompute joint metrics without torch. Reject token budget drift."""
import json,math
from pathlib import Path

def main():
    def read(k):return json.loads(Path('evidence/vocab32-'+k+'.json').read_bytes())
    def require(x):
        if not x:raise ValueError('joint evidence inconsistent')
    r=read('joint')
    old=read('bpb')['arms']
    require(r['production_credit']==1 and set(r['domains'])=={'zh','en','python','math'})
    require(r['checkpoints']=={a:old[a]['checkpoint'] for a in ('balanced','balanced-mix')})
    for a in r['checkpoints']:
        for k in ['0','0.5','1']:
            vals=[]
            for name,d in r['domains'].items():
                b=d['arms']['0']
                s=d['arms'][k]
                require(s['tokens']==b['tokens']>0 and b['changed']==0)
                require(0<=s['changed']<=(5 if name=='python' else 32))
                require((s['sha']==b['sha'])==(s['changed']==0))
                x=s['bits'][a]/d['bytes']
                require(math.isfinite(x) and x>0 and math.isclose(x,s['bpb'][a]))
                vals.append(x)
            print(a,k,'macro',round(sum(vals)/4,6),'domain BPB',*[round(x,6) for x in vals])
if __name__=='__main__':main()
