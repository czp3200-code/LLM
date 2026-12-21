"""Fixed capacity MDL surrogate. Fit only to the 24k training pack."""
from pathlib import Path
from collections import Counter
import json
from vocab_context import required
from byte_vocab import ByteVocab,BREAK
from token_reference import check,digest,stream

BASE=Path('runs/pack-balanced-mix')
OUT=Path('runs/pack-mdl')

def unpack(parent,split):
    import numpy as np
    raw=(BASE/(split+'.bin')).read_bytes()
    meta=json.loads(Path('evidence/vocab32-traces/balanced-mix.meta.json').read_bytes())
    check(digest(raw)==meta['sha256'][split+'.bin'],'data drift')
    rows=[];buf=[]
    for i in np.frombuffer(raw,dtype='<u4').tolist():
        if i==2:
            check(buf[0]==1,'bos')
            rows.append(parent.decode(buf[1:]))
            buf=[]
        else:buf.append(i)
    check(not buf and digest(stream(rows))==meta['counts'][split]['raw'],'raw')
    return rows

def fit(parent,rows):
    table=parent.table.copy()
    protect=required(True)
    existing=set(table.values())
    freq=Counter()
    pairs=Counter()
    for s in rows:
        prev=256
        for part in BREAK.split(s):
            if not part:continue
            raw=part.encode()
            ids=list(parent.block(raw,prev))
            freq.update(ids)
            if not BREAK.fullmatch(part):
                pairs.update(zip(ids,ids[1:]))
            prev=raw[-1]
    slots=[i for i,b in table.items() if not freq[i] and len(b)>1 and b not in protect]
    slots.sort(key=lambda i:(parent.counts[0].get(i,0),i))
    ranks=[]
    for (a,b),n in pairs.items():
        word=table[a]+table[b]
        if word in existing or len(word)>32 or n<12:continue
        try:word.decode()
        except UnicodeDecodeError:continue
        # Conservative half-count for repeated identical adjacent tokens.
        gain=15*(n//2 if a==b else n)-8*len(word)-32
        if gain>0:ranks.append((-gain,word,a,b,n))
    uni,ctx=parent.counts
    uni=uni.copy()
    slots=set(slots[:512])
    ordered=sorted(slots,key=lambda i:(uni.get(i,0),i))
    used=set()
    for _,word,a,b,n in sorted(ranks):
        if not ordered:break
        if word in existing:continue
        i=ordered.pop(0)
        used.add(i);table[i]=word;existing.add(word);uni[i]=n
    check(used and protect<=set(table.values()),'protection')
    # Never inherit conditional counts from an evicted spelling.
    ctx={b:{i:n for i,n in hist.items() if i not in used} for b,hist in ctx.items()}
    return ByteVocab(table,[uni,ctx]),len(used)

def main():
    import numpy as np
    p=BASE/'dictionary.json'
    check(digest(p.read_bytes())==json.loads(Path('evidence/vocab32-context-index.json').read_bytes())['models']['balanced-mix']['sha256'],'parent')
    parent=ByteVocab.load(p)
    train=unpack(parent,'train')
    codec,n=fit(parent,train)
    OUT.mkdir(exist_ok=False)
    codec.save(OUT/'dictionary.json')
    counts={}
    for k,rows in [('train',train),('valid',unpack(parent,'valid'))]:
        with (OUT/(k+'.bin')).open('xb') as f:
            for s in rows:
                ids=codec.encode(s)
                check(codec.decode(ids)==s and min(ids)>=4,'identity')
                f.write(np.asarray([1,*ids,2],dtype='<u4').tobytes())
        counts[k]=dict(records=len(rows),raw=digest(stream(rows)),ids=(OUT/(k+'.bin')).stat().st_size//4)
    hashes={p.name:digest(p.read_bytes()) for p in OUT.iterdir()}
    meta=dict(mode='byte32',vocab=32768,arm='mdl',counts=counts,replaced=n,sha256=hashes)
    (OUT/'meta.json').write_bytes(stream(meta))
    print(meta)
if __name__=='__main__':main()
