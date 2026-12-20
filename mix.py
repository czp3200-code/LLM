"""Deterministic byte-weighted interleave for reviewed JSONL. Files are assumed premixed within domain."""
import argparse,hashlib,json,tempfile,unicodedata
from pathlib import Path
from contextlib import ExitStack
weights={'zh':35,'en':40,'math':15,'explain':10}
def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def shingles(s):
    if any('\u4e00'<=x<='\u9fff' for x in s):
        for i in range(len(s)-31):
            yield hashlib.blake2b(s[i:i+32].encode(),digest_size=16).digest()
def parse(line):
    r=json.loads(line)
    if not all(r.get(k) for k in ('source_id','rights_id','text')) or r.get('review')!='approved':
        raise ValueError('unreviewed')
    return r,normalize(r['text'])
def combine(inp,out,budget):
    out.mkdir(exist_ok=False,parents=True)
    blocked=set()
    sources=set()
    with (inp/'valid.jsonl').open(encoding='utf8') as f,(out/'valid.jsonl').open('w',encoding='utf8') as g:
        for line in f:
            r,s=parse(line)
            sources.add(r['source_id'])
            blocked.update(shingles(s))
            g.write(json.dumps(r,ensure_ascii=False)+'\n')
    if not sources: raise ValueError('empty valid')
    size={k:0 for k in weights}
    drops=0
    with ExitStack() as stack:
        files={k:stack.enter_context((inp/(k+'.jsonl')).open(encoding='utf8')) for k in weights}
        g=stack.enter_context((out/'train.jsonl').open('w',encoding='utf8'))
        while sum(size.values())<budget:
            k=min(size,key=lambda i:size[i]/weights[i])
            line=files[k].readline()
            if not line: raise ValueError('source exhausted '+k)
            r,s=parse(line)
            if r['source_id'] in sources or any(v in blocked for v in shingles(s)):
                drops+=1
                continue
            r['domain']=k
            g.write(json.dumps(r,ensure_ascii=False)+'\n')
            size[k]+=len(s.encode('utf8'))
    result=dict(normalized_bytes=size,removed=drops)
    (out/'mix.json').write_text(json.dumps(result,indent=2))
    return result
def selftest():
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        def row(src,s):
            return json.dumps(dict(source_id=src,rights_id='fixture',text=s,review='approved'),ensure_ascii=False)+'\n'
        (p/'valid.jsonl').write_text(row('hold','春夏秋冬'*10),encoding='utf8')
        for k in weights:
            (p/(k+'.jsonl')).write_text(row('hold','overlap')+row('other','春夏秋冬'*10)+''.join(row(k+str(i),k+str(i)+' sun'*50) for i in range(60)),encoding='utf8')
        stats=combine(p,p/'good',12000)
        assert stats['removed']==8
        print(stats)
        try:parse('{"text":"missing"}')
        except ValueError: print('unreviewed rejected')
        else:raise AssertionError('unreviewed accepted')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path('domains'))
    p.add_argument('--out',type=Path,default=Path('reviewed'))
    p.add_argument('--bytes',type=int,default=500000000)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:selftest()
    else:print(combine(a.input,a.out,a.bytes))

