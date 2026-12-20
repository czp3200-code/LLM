"""Build external evaluation panels. Do not train on the output. Text stays local."""
import argparse, hashlib, json, re, time, urllib.request
from pathlib import Path
from cm_direct import read,sha
from cm_review import require

LOCK='3f58fd2878a95a6f47c26e1d9c1705b550cbc50ed85421c46a6a78cd8e07e7f9'
require(sha('cfg/cm-cross.json')==LOCK,'modified external protocol')
C=read('cfg/cm-cross.json')

def layout(length):
    n=C['external_window']
    starts=[max(0,min(length-n-1,(length*i)//C['denominator']-n//2)) for i in C['external_numerators']]
    require(starts[-1]+n<length and all(y-x>n for x,y in zip(starts,starts[1:])),'panels overlap')
    return starts

def materialize(raw,data,out):
    import numpy as np
    from prepare import norm,grams,special
    from tokenizers import Tokenizer
    old=read('books.json')
    require(not set(old).intersection(d['book'] for d in C['inputs']),'book reuse')
    oldmeta=read('evidence/prepare.log')
    for name,h in oldmeta['sha256'].items():require(sha(data/name)==h,'wrong input: '+name)
    raw.mkdir(parents=True,exist_ok=True)
    for source in C['inputs']:
        key=source['book']
        path=raw/(key+'.txt')
        if not path.exists():
            with urllib.request.urlopen(f'https://www.gutenberg.org/files/{key}/{key}-0.txt',timeout=90) as req:
                r=req.read()
            require(hashlib.sha256(r).hexdigest()==source['sha256'],'edition changed: '+key)
            path.write_bytes(r)
        require(sha(path)==source['sha256'],'input corruption: '+key)
    out.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    tok=Tokenizer.from_file(str(data/'tokenizer.json'))
    seen,deny=set(),set()
    def signature(s):return hashlib.sha256(s.casefold().encode()).digest()
    # Recover exact normalized paragraphs from both frozen streams, not test source titles.
    for name in ['train','valid']:
        ids=np.fromfile(data/(name+'.bin'),dtype='<u4')                  # [N]
        starts=np.flatnonzero(ids==1)
        ends=np.flatnonzero(ids==2)
        require(len(starts)==len(ends)==oldmeta[name+'_rows'] and starts[0]==0 and
                np.all(starts[1:]==ends[:-1]+1) and ends[-1]==len(ids)-1,'broken paragraph bounds')
        for left,right in zip(starts,ends,strict=True):
            text=tok.decode(ids[left+1:right].tolist())
            require(tok.encode(text).ids==ids[left+1:right].tolist(),'lossy decode')
            seen.add(signature(text))
            deny.update(grams(text))
    stats=dict(protocol=LOCK,original=oldmeta['sha256'],books={})
    for source in C['inputs']:
        key=source['book']
        t=(raw/(key+'.txt')).read_text(encoding='utf-8-sig')
        m=re.search(r'(?ims)^\*\*\* START OF .*?\*\*\*\s*(.*?)^\*\*\* END OF ',t)
        require(m is not None,'missing text markers')
        filtered=duplicate=overlap=accepted=0
        values=[]
        for s in re.split(r'\n\s*\n',m[1]):
            s=norm(s)
            if len(s)<48 or any(t in s for t in special) or re.search(r'[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{10,19}(?!\d)',s):
                filtered+=1
                continue
            k=signature(s)
            if k in seen:
                duplicate+=1
                continue
            g=set(grams(s))
            if not deny.isdisjoint(g):
                overlap+=1
                continue
            seen.add(k)
            deny.update(g)
            tokens=tok.encode(s).ids
            require(tokens and min(tokens)>=4 and max(tokens)<1024,'bad byte coverage')
            values.extend([1,*tokens,2])
            accepted+=1
        starts=layout(len(values))
        length=C['external_window']
        panel=np.array([values[x:x+length+1] for x in starts],dtype='<u4')   # [4,4097]
        dest=out/(key+'.bin')
        panel.tofile(dest)
        stats['books'][key]=dict(sha256=sha(dest),raw=source['sha256'],usable_ids=len(values),
          filtered=filtered,duplicate=duplicate,overlap13=overlap,rows=accepted,offsets=starts,targets=4*length)
    (out/'manifest.json').write_text(json.dumps(stats,sort_keys=True,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps({'manifest':sha(out/'manifest.json'),'seconds_after_input_verification':time.perf_counter()-started}))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--raw',type=Path,default=Path('raw'))
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    materialize(a.raw,a.data,a.out)
