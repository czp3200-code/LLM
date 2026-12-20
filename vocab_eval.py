"""Selection and held-out evaluation. Keep all learned tokens unchanged in the shortest-path arm."""
import json,re,random,math,argparse,time,statistics
from pathlib import Path
from vocab32 import P,BARRIER,texts
from token_reference import digest,stream,check,TEST,SOURCES,samples

def alphabet():
    keep=[x for x in range(256) if 33<=x<=126 or 161<=x<=172 or 174<=x<=255]
    m={chr(x):x for x in keep}
    m.update({chr(256+i):x for i,x in enumerate(x for x in range(256) if x not in keep)})
    return m

class Codec:
    def __init__(self,path,short=False):
        from tokenizers import Tokenizer
        self.t=Tokenizer.from_file(str(path))
        self.t.encode_special_tokens=True
        check(self.t.get_vocab_size()==P['size'] and all(self.t.token_to_id(s)==i for i,s in enumerate(P['special'])),'vocabulary')
        self.short=short
        alpha=alphabet()
        self.by_id={i:bytes(alpha[u] for u in s) for s,i in self.t.get_vocab().items() if i>=4}
        check(len(self.by_id)==P['size']-4 and len(set(self.by_id.values()))==len(self.by_id),'byte mapping')
        check(set(bytes([i]) for i in range(256))<=set(self.by_id.values()),'missing byte')
        if short:
            self.trie={}
            for i,s in self.by_id.items():
                node=self.trie
                for b in s:node=node.setdefault(b,{})
                node[-1]=i
    def best(self,raw):
        n=len(raw)
        cost=[n+1]*n+[0];choice=[None]*n
        for start in range(n-1,-1,-1):
            node=self.trie
            for j in range(start,n):
                node=node.get(raw[j])
                if node is None:break
                if -1 in node and 1+cost[j+1]<=cost[start]:
                    cost[start]=1+cost[j+1];choice[start]=(node[-1],j+1)
        i=0
        while i<n:
            token,i=choice[i]
            yield token
    def encode(self,s):
        if not self.short:return self.t.encode(s,add_special_tokens=False).ids
        return [i for part in re.split('('+BARRIER+')',s) if part for i in self.best(part.encode())]
    def decode(self,ids):
        return b''.join(self.by_id[i] for i in ids).decode('utf8',errors='strict')
def probes():
    rng=random.Random(P['seed'])
    test=list(TEST.values())+P['special']+['<pad><s></s><unk>','1234567890','\u200d\u200b','汉字ABC\t  \n']
    pool='中文Α𝜋🙂\t \r\nＸ\x00e\u0301-45<>/<unk>\u200d'
    for i in range(500):
        test.append(''.join(rng.choice(pool) for j in range(rng.randrange(0,96))))
    return test
def held(root):
    def read(k):
        check(SOURCES[k]['role']=='reserved','wrong split')
        return (root/k).read_bytes().decode()
    m=[json.loads(x) for x in read('gsm8k').splitlines()]
    return {'zh':read('zho_Hans-devtest').splitlines(),'en':read('eng_Latn-devtest').splitlines(),
        'python':[read(k) for k,x in SOURCES.items() if x['role']=='reserved' and k.startswith('py-')],
        'math':[x['question']+'\n'+x['answer'] for x in m]}
def provenance(root,rows):
    train,meta=texts(root)
    def clean(x):return ' '.join(x.casefold().split())
    trained={clean(t) for _,t in train}
    records={}
    for k,items in rows.items():
        check(not any(clean(t) in trained for t in items),'identical example')
        records[k]=dict(count=len(items),sha256=digest(stream(items)),bytes=sum(len(x.encode()) for x in items),
            shared_lines=sum(len(clean(s))>=40 and clean(s) in trained for x in items for s in x.splitlines()))
    return records,meta
def measure(codec,rows):
    test=probes()
    for x in test:
        ids=codec.encode(x)
        check(all(4<=t<P['size'] for t in ids) and codec.decode(ids)==x and codec.t.decode(ids,skip_special_tokens=False)==x,'lossy or special ID')
    scores={}
    for k,xs in rows.items():
        start=time.perf_counter()
        lengths=[];used=set();partial=0
        for x in xs:
            ids=codec.encode(x)
            check(ids and min(ids)>=4 and codec.decode(ids)==x and codec.t.decode(ids,skip_special_tokens=False)==x,'bad reconstruction')
            used.update(ids);lengths.append(len(ids))
            # Each boundary inside a multibyte UTF-8 character.
            partial+=sum(128<=codec.by_id[i][0]<192 for i in ids)
        scores[k]=dict(tokens=sum(lengths),p95=sorted(lengths)[math.ceil(len(xs)*.95)-1],unique=len(used),
           split_utf8=partial,counts_sha=digest(stream(lengths)),checks=len(lengths))
        print(k,round(time.perf_counter()-start,2),end=' ',flush=True)
    return dict(domains=scores,probe_count=len(test))
def run(a):
    from vocab_audit import select
    from token_reference import verify
    verify(a.root)
    index=json.loads((a.models/'index.json').read_bytes())
    plans=list(P['plans'])+[x+'-dp' for x in list(P['plans'])[1:]]
    if a.freeze:
        f=json.loads(a.freeze.read_bytes())
        check(f['index']==index and f['evaluator']==digest(Path(__file__).read_bytes()) and
              f['decision']==select(f) and f['split']=='development','unlocked')
        plans=list(dict.fromkeys(['standard',f['decision']['winner']]))
        rows=held(a.root)
    else:rows=samples(a.root)
    inputs,meta=provenance(a.root,rows)
    check(index['corpus']==meta,'wrong training corpus')
    output=dict(index=index,inputs=inputs,evaluator=digest(Path(__file__).read_bytes()),
        split='reserved' if a.freeze else 'development',freeze=digest(a.freeze.read_bytes()) if a.freeze else None,results={})
    for plan in plans:
        base=plan.split('-')[0]
        path=a.models/(base+'.json')
        check(index['models'][base]['sha256']==digest(path.read_bytes()),'changed model')
        print(plan,end=' ',flush=True)
        result=measure(Codec(path,plan.endswith('-dp')),rows)
        output['results'][plan]=result
        print([x['tokens'] for x in result['domains'].values()],flush=True)
    output['decision']=select(output)
    print(output['decision'],flush=True)
    with a.out.open('x',encoding='utf8',newline='\n') as fp:json.dump(output,fp,indent=2,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs/token-assets'))
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--freeze',type=Path)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
