"""Immutable tokenizer references. No training, model weights, templates or remote Python code."""
import argparse,hashlib,json,os,sys,urllib.request,tempfile,concurrent.futures
from pathlib import Path
from collections import Counter
from importlib.metadata import version

CFG=Path('cfg/token-sources.json')
SOURCES=json.loads(CFG.read_bytes())
LOCAL='local-1024'
REF=[k for k,v in SOURCES.items() if v['role']=='external']
LIMITS={'zh':997,'en':997,'python':5,'math':1000}
TEST={'combining':'cafe\u0301','nfc':'café','accent':'é e\u0301','wide':'ＡＢＣ１２３',
      'crlf':'if ok:\r\n\treturn  42  \r\n','indent':'\n  x = 1\n    y = 0\n','math':'−12.005e-3 × ⅓ ≠ -12',
      'rare':'中文 𠮷，👩🏽‍💻','null':'a\0b','literal':'<s><unk><|endoftext|>','empty':''}
def digest(x):return hashlib.sha256(x).hexdigest()
def check(flag,why):
    if not flag:raise ValueError(why)
def stream(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
def verify(root,download=False):
    def one(k):
        p=root/k
        item=SOURCES[k]
        if not p.exists() and download:
            url=item['url']
            check(url.startswith('https://'),'source')
            with urllib.request.urlopen(url,timeout=75) as f:raw=f.read(item['bytes']+1)
            check(digest(raw)==item['sha256'],'different edition '+k)
            with p.open('xb') as f:f.write(raw)
        check(p.stat().st_size==item['bytes'] and digest(p.read_bytes())==item['sha256'],'bad source '+k)
    if download:root.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(one,SOURCES))
    print('verified',len(SOURCES),'artifacts',dict(Counter(x['role'] for x in SOURCES.values())),file=sys.stderr)
def samples(root):
    def read(k):
        check(SOURCES[k]['role']=='development','locked data')
        return (root/k).read_bytes().decode('utf8')
    rows={'zh':read('zho_Hans-dev').splitlines(),'en':read('eng_Latn-dev').splitlines(),
          'python':[read(k) for k,i in SOURCES.items() if k.startswith('py-') and i['role']=='development']}
    math=[json.loads(x) for x in read('gsmdev').splitlines()[:1000]]
    rows['math']=[v['question']+'\n'+v['answer'] for v in math]
    check({k:len(x) for k,x in rows.items()}==LIMITS,'missing examples')
    return rows
def codec(name,root,cache):
    if name in ('cl100k','o200k'):
        import tiktoken
        os.environ['TIKTOKEN_CACHE_DIR']=str(cache)
        k=hashlib.sha1(SOURCES[name]['url'].encode()).hexdigest()
        (cache/k).write_bytes((root/name).read_bytes())
        enc=tiktoken.get_encoding(name+'_base')
        return enc.encode_ordinary,enc.decode,len(enc._mergeable_ranks),enc.n_vocab
    from tokenizers import Tokenizer
    path=Path('data/tokenizer.json') if name==LOCAL else root/name
    if name==LOCAL:check(digest(path.read_bytes())==json.loads(Path('evidence/prepare.log').read_bytes())['sha256']['tokenizer.json'],'local vocabulary drift')
    t=Tokenizer.from_file(str(path))
    t.encode_special_tokens=True
    return lambda s:t.encode(s,add_special_tokens=False).ids,lambda ids:t.decode(ids,skip_special_tokens=False),t.get_vocab_size(False),t.get_vocab_size()
def measure(root,local=False):
    rows=samples(root)
    out=dict(versions={k:version(k) for k in ['tokenizers','tiktoken','regex']},script=digest(Path(__file__).read_bytes()),
       manifest=digest(CFG.read_bytes()),domains={},results={})
    for key,x in rows.items():
        out['domains'][key]=dict(count=len(x),bytes=sum(len(s.encode()) for s in x),sha=digest(stream(x)))
    with tempfile.TemporaryDirectory() as td:
        for name in REF+([LOCAL] if local else []):
            enc,dec,base,width=codec(name,root,Path(td))
            r=dict(base=base,id_space=width,domains={},failed_probes=[k for k,s in TEST.items() if dec(enc(s))!=s])
            for key,items in rows.items():
                count=0;bad=[];lengths=[]
                for i,s in enumerate(items):
                    ids=enc(s)
                    check(ids and min(ids)>=0 and max(ids)<width,'invalid IDs')
                    lengths.append(len(ids))
                    count+=len(ids)
                    if dec(ids)!=s:bad.append(i)
                r['domains'][key]=dict(tokens=count,bad=bad,counts_sha=digest(stream(lengths)),
                    bytes_per_token=out['domains'][key]['bytes']/count)
            out['results'][name]=r
            print(name,[q['tokens'] for q in r['domains'].values()],r['failed_probes'],[len(q['bad']) for q in r['domains'].values()],file=sys.stderr)
    return out
def audit(o):
    check(o['manifest']==digest(CFG.read_bytes()) and o['script']==digest(Path(__file__).read_bytes()),'identity')
    check(set(o['results'])==set(REF+[LOCAL]) and len(REF)==7,'coverage')
    check({k:v['count'] for k,v in o['domains'].items()}==LIMITS,'size')
    for r in o['results'].values():
        check(set(r['domains'])==set(LIMITS) and set(r['failed_probes'])<=set(TEST),'probes')
        for k,y in r['domains'].items():
            check(y['tokens']>0 and y['bytes_per_token']==o['domains'][k]['bytes']/y['tokens'],'ratio')
            check(all(0<=i<LIMITS[k] for i in y['bad']),'bad index')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('runs/token-assets'))
    for k in ['download','local','audit','replay']:p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if a.audit or a.replay:
        record=json.loads(Path('evidence/token-reference.json').read_bytes())
        audit(record)
        if not a.replay:
            print('offline accounting only, verified');sys.exit(0)
    verify(a.cache,a.download)
    result=measure(a.cache,a.local)
    if a.replay:
        if not a.local:record['results'].pop(LOCAL)
        check(record==result,'replay changed')
        print('identical replay')
    else:print(json.dumps(result,indent=2,allow_nan=False))
