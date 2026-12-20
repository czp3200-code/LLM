"""Train byte BPE controls and a second stage of phrase merges. No reserved examples in training."""
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['RAYON_NUM_THREADS']='1'
import re, json, argparse, hashlib, unicodedata, time, sys
from pathlib import Path
from collections import Counter
from token_reference import SOURCES,CFG,digest,check,stream
P=json.loads(Path('cfg/vocab32.json').read_bytes())
# Keep indentation, tabs, line endings and numbers separate. No Unicode normalization.
BARRIER=r'\r\n|[\r\n\t]| {2,}|[0-9]{1,3}'
def texts(root):
    import polib
    seen=set()
    kept=[];counts=Counter();raw=Counter();suppressed=Counter()
    for name,doc in sorted(SOURCES.items()):
        if doc['role']!='candidate':continue
        kind=name.split('-')[0]
        blob=(root/name).read_bytes()
        check(digest(blob)==doc['sha256'],name)
        t=blob.decode('utf-8-sig')
        if kind=='zh':
            parts=[e.msgstr for e in polib.pofile(t) if e.translated() and not e.obsolete and e.msgstr]
        else:
            if kind=='en':
                m=re.search(r'(?ims)^\*\*\* START OF .*?\*\*\*\s*(.*?)^\*\*\* END OF ',t)
                check(m is not None,'header '+name)
                t=m[1]
            parts=t.splitlines(keepends=True)
        for line in parts:
            if not line.strip():continue
            if re.search(r'[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{10,19}(?!\d)',line) or any(x in line for x in P['special']):
                suppressed['unsafe']+=1;continue
            key=' '.join(unicodedata.normalize('NFKC',line).casefold().split())
            if key in seen:
                suppressed['duplicate']+=1;continue
            seen.add(key)
            raw[kind]+=len(line.encode())
            counts[kind]+=1
            kept.append((kind,line))
    check(len(counts)==4,'missing domain')
    return kept,dict(counts=dict(counts),input_bytes=dict(raw),dropped=dict(suppressed),rows_sha=digest(stream(kept)))

def split(boundary):
    from tokenizers import pre_tokenizers as pre,Regex
    return pre.Sequence([pre.Split(Regex(BARRIER),behavior='isolated'),
        pre.ByteLevel(add_prefix_space=False,use_regex=boundary)])
def train(rows,transition,standard):
    from tokenizers import Tokenizer,pre_tokenizers as pre,models,trainers,decoders
    t=Tokenizer(models.BPE(unk_token='<unk>'))
    t.pre_tokenizer=pre.ByteLevel(add_prefix_space=False) if standard else split(True)
    t.decoder=decoders.ByteLevel()
    spec=trainers.BpeTrainer(vocab_size=transition,min_frequency=2,initial_alphabet=pre.ByteLevel.alphabet(),
           special_tokens=P['special'],show_progress=False,max_token_length=32)
    def iterator():
        for kind,row in rows:
            for _ in range(P['weights'][kind]):yield row
    t.train_from_iterator(iterator(),trainer=spec)
    check(t.get_vocab_size()==transition,'incomplete first stage')
    if transition==P['size']:return t,{}
    # Relax word boundaries, never cross a hard delimiter or a record.
    t.pre_tokenizer=split(False)
    m=json.loads(t.to_str())['model']
    vocab=m['vocab']
    rank=[tuple(p) for p in m['merges']]
    pieces=[None]*len(vocab)
    for text,i in vocab.items():pieces[i]=text
    groups=Counter()
    for kind,line in rows:
        for block in re.split(BARRIER,line):
            if len(block)>1:groups[block]+=P['weights'][kind]
    freq=Counter()
    for x,w in groups.items():
        ids=t.encode(x,add_special_tokens=False).ids
        for a,b in zip(ids,ids[1:]):freq[a,b]+=w
    # Deterministic single pass. Only pairs of stage-one tokens are eligible.
    extra=Counter()
    for (a,b),count in sorted(freq.items(),key=lambda it:(-it[1],it[0])):
        left,right=pieces[a],pieces[b]
        joined=left+right
        if joined in vocab or len(joined)>32 or count<2:continue
        vocab[joined]=len(vocab)
        rank.append((left,right))
        extra['cross_space' if 'Ġ' in joined[1:] else 'other']+=1
        if len(vocab)==P['size']:break
    check(len(vocab)==P['size'],'too few pairs')
    t.model=models.BPE(vocab,rank,unk_token='<unk>')
    return t,dict(extra)

def run(root,out):
    from tokenizers import Tokenizer
    import tokenizers,polib
    out.mkdir(parents=True,exist_ok=False)
    rows,meta=texts(root)
    result=dict(corpus=meta,manifest=digest(CFG.read_bytes()),config=digest(Path('cfg/vocab32.json').read_bytes()),
        source=digest(Path(__file__).read_bytes()),tokenizers=tokenizers.__version__,polib=polib.__version__,models={})
    for name,n in P['plans'].items():
        start=time.perf_counter()
        t,info=train(rows,n,name=='standard')
        path=out/(name+'.json')
        path.write_bytes(t.to_str().encode())
        assert Tokenizer.from_file(str(path)).get_vocab_size()==P['size']
        result['models'][name]=dict(transition=n,extra=info,sha256=digest(path.read_bytes()),bytes=path.stat().st_size)
        print(name,info,round(time.perf_counter()-start,3),flush=True)
    (out/'index.json').write_bytes(stream(result))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/token-assets'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.root,a.out)
