"""Fit context costs on the training split; fixed ID budget; never consult benchmark strings."""
from collections import Counter,defaultdict
from vocab_eval import Codec
from vocab32 import P,texts,stream,check,digest
from byte_vocab import ByteVocab
from pathlib import Path
import argparse,json

def required(with_numbers):
    # GB2312 first-level characters. Five unassigned positions at end of final row.
    han={bytes([h,b]).decode('gb2312').encode() for h in range(176,216) for b in range(161,255) if h!=215 or b<=249}
    check(len(han)==3755,'character count')
    if with_numbers:han.update(f'{k:0{n}d}'.encode() for n in [2,3] for k in range(10**n))
    return han
def fit(rows,codec):
    uni=Counter();ctx=defaultdict(Counter)
    for kind,line in rows:
        w=P['weights'][kind];prev=256
        for t in codec.encode(line):
            uni[t]+=w;ctx[prev][t]+=w
            prev=codec.table[t][-1]
    return [dict(uni),{k:dict(v) for k,v in ctx.items()}]
def build(a):
    records,meta=texts(a.root)
    frozen=json.loads(Path('evidence/vocab32-dev.json').read_bytes())['index']
    check(meta==frozen['corpus'] and digest(a.model.read_bytes())==frozen['models']['phrase24']['sha256'],'parent mismatch')
    raw=Codec(a.model,True).by_id
    base=ByteVocab(raw)
    u,_=fit(records,base)
    a.out.mkdir(parents=True,exist_ok=False)
    report=dict(parent=digest(a.model.read_bytes()),corpus=meta['rows_sha'],models={})
    for name in ['original','han','balanced']:
        table=dict(raw)
        if name!='original':
            keep=required(name=='balanced')
            missing=sorted(keep-set(raw.values()))
            slots=[k for k,v in raw.items() if len(v)>1 and v not in keep]
            slots.sort(key=lambda k:(u.get(k,0)*(len(raw[k])-1),u.get(k,0),k))
            for i,b in zip(slots[:len(missing)],missing,strict=True):table[i]=b
        for mixed in ([False,True] if name=='balanced' else [False]):
            model=ByteVocab(table,fit(records,ByteVocab(table)) if mixed else None)
            key=name+('-mix' if mixed else '')
            dest=a.out/(key+'.json')
            model.save(dest)
            info=dict(sha256=digest(dest.read_bytes()),bytes=dest.stat().st_size,
                replaced=sum(table[i]!=raw[i] for i in table),coverage=len(set(table.values())&required(False)))
            report['models'][key]=info
            print(key,info,flush=True)
    (a.out/'index.json').write_bytes(stream(report))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','model','out']:p.add_argument('--'+k,required=True,type=Path)
    build(p.parse_args())
