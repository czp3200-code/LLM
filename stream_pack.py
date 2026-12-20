"""Reference streaming packer for approved shards. Reuses exactly one trained tokenizer.
Global semantic near-dedup and licensing review happen upstream. Local storage required for the SQLite index."""
from pathlib import Path
import argparse,hashlib,json,sqlite3,shutil,re,os
import numpy as np
from tokenizers import Tokenizer
from mix import parse,shingles
from prepare import special,sha,grams,norm

def fifty(ids):
    buf=memoryview(np.asarray(ids,dtype='<u4')).cast('B')
    for i in range(len(ids)-49):
        yield hashlib.blake2b(buf[4*i:4*(i+50)],digest_size=16).digest()
def pack(vocab,root,out,bottom):
    base=json.loads((vocab/'meta.json').read_text())
    if base['mode']!='reviewed': raise ValueError('vocabulary requires reviewed training documents')
    out.mkdir(exist_ok=False,parents=True)
    names=['tokenizer.json','tokenizer_config.json','special_tokens_map.json']
    for name in names:
        if sha(vocab/name)!=base['sha256'][name]: raise ValueError('bad tokenizer')
        shutil.copyfile(vocab/name,out/name)
    tok=Tokenizer.from_file(str(out/'tokenizer.json'))
    v=tok.get_vocab_size()
    if [tok.token_to_id(t) for t in special]!=list(range(4)):raise ValueError('control token mapping')
    db=sqlite3.connect(out/'seen.sqlite')
    db.execute('CREATE TABLE seen (k BLOB PRIMARY KEY) WITHOUT ROWID')
    stats={'mode':'reviewed','vocab':v,'drops':0,'domains':{},'domain_tokens':{}}
    denied=set()
    d13,d32,d50=set(),set(),set()
    for split in ('valid','train'):
        n=0
        rows=0
        srcs=[root/(split+'.jsonl')]
        if split=='train' and not srcs[0].exists():srcs=sorted(root.glob('train-*.jsonl'))
        if not srcs: raise ValueError('missing split')
        with (out/(split+'.bin')).open('xb') as f:
            for src in srcs:
                with src.open(encoding='utf8') as g:
                    for line in g:
                        r,lower=parse(line)
                        text=norm(r['text'])
                        key=hashlib.sha256(lower.encode()).digest()
                        if split=='valid': denied.add(r['source_id'])
                        bad=(not text or any(x in text for x in special) or re.search(r'[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{10,19}(?!\d)',text))
                        if bad or db.execute('INSERT OR IGNORE INTO seen VALUES (?)',(key,)).rowcount==0:
                            stats['drops']+=1
                            continue
                        a=tok.encode(text).ids
                        if 3 in a: raise ValueError('unknown')
                        if split=='valid':
                            d13.update(grams(text))
                            d32.update(shingles(lower))
                            d50.update(fifty(a))
                        elif (r['source_id'] in denied or any(k in d13 for k in grams(text)) or
                              any(k in d32 for k in shingles(lower)) or any(k in d50 for k in fifty(a))):
                            stats['drops']+=1
                            continue
                        ids=np.asarray([1,*a,2],dtype='<u4')
                        ids.tofile(f)
                        if split=='train':
                            domain=r['domain']
                            for kind,num in [('domains',len(lower.encode())),('domain_tokens',len(ids))]:
                                stats[kind][domain]=stats[kind].get(domain,0)+num
                        n+=len(ids)
                        rows+=1
                        if rows%10000==0: db.commit()
        db.commit()
        stats[split+'_tokens']=n
        stats[split+'_rows']=rows
    db.close()
    if stats['train_tokens']<bottom or not stats['valid_tokens']:raise ValueError('insufficient clean tokens')
    stats['sha256']={k:sha(out/k) for k in names+['train.bin','valid.bin']}
    (out/'meta.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--vocab-dir',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--min-tokens',type=int,required=True)
    a=p.parse_args()
    pack(a.vocab_dir,a.root,a.out,a.min_tokens)

