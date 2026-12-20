"""Descriptive check on the original, already public development inputs. No selection."""
from pathlib import Path
import argparse,json
from byte_vocab import ByteVocab
from token_reference import digest,stream,check,samples,SOURCES

def run(a):
    for name,c in SOURCES.items():
        if c['role']=='development':check(digest((a.root/name).read_bytes())==c['sha256'],'input drift')
    reference=json.loads(Path('evidence/token-reference.json').read_bytes())
    obj={}
    for key in ('balanced','balanced-mix'):
        p=a.models/(key+'.json')
        check(digest(p.read_bytes())==json.loads(Path('evidence/vocab32-context-index.json').read_bytes())['models'][key]['sha256'],'model')
        codec=ByteVocab.load(p)
        obj[key]={}
        for k,rows in samples(a.root).items():
            check(digest(stream(rows))==reference['domains'][k]['sha'],'not same examples')
            totals=[]
            for x in rows:
                ids=codec.encode(x)
                check(codec.decode(ids)==x,'roundtrip')
                totals.append(len(ids))
            obj[key][k]=dict(tokens=sum(totals),counts_sha=digest(stream(totals)))
    check(obj['balanced']==obj['balanced-mix'],'secondary cost changed token count')
    print(json.dumps(obj,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','models']:p.add_argument('--'+n,required=True,type=Path)
    run(p.parse_args())
