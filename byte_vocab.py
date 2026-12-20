"""Portable lossless tokenizer. ID 0..3 used only by the outer document protocol."""
import base64,json,re,math
from pathlib import Path

BREAK=re.compile(r'(\r\n|[\r\n\t]| {2,}|[0-9]{1,3})')

class ByteVocab:
    def __init__(self,table,counts=None):
        if set(table)!=set(range(4,32768)) or len(set(table.values()))!=32764:raise ValueError('non-bijective dictionary')
        if not set(bytes([i]) for i in range(256))<=set(table.values()):raise ValueError('byte fallback')
        self.table=table
        self.root={}
        for k,s in table.items():
            if not 1<=len(s)<=32:raise ValueError('piece length')
            node=self.root
            for b in s:node=node.setdefault(b,{})
            node[-1]=k
        self.counts=counts
        if counts is not None:
            self.total=sum(counts[0].values())
            self.ct={b:sum(m.values()) for b,m in counts[1].items()}
    def bits(self,i,b):
        uni,ctx=self.counts
        p=(uni.get(i,0)+.5)/(self.total+.5*len(self.table))
        q=(ctx.get(b,{}).get(i,0)+64*p)/(self.ct.get(b,0)+64)
        return -math.log2(.25*p+.75*q)
    def block(self,x,prev):
        n=len(x)
        cost=[(n+1,0)]*n+[(0,0)]
        choices=[None]*n
        for i in range(n-1,-1,-1):
            node=self.root
            for j in range(i,n):
                node=node.get(x[j])
                if node is None:break
                if -1 not in node:continue
                t=node[-1]
                length,val=cost[j+1]
                if length+1>cost[i][0]:continue
                if self.counts is not None:val+=round(1e6*self.bits(t,x[i-1] if i else prev))
                if (length+1,val)<=cost[i]:
                    cost[i]=(length+1,val);choices[i]=(t,j+1)
        i=0
        while i<n:
            t,i=choices[i]
            yield t
    def encode(self,text):
        out=[];prev=256
        for part in BREAK.split(text):
            if part:
                raw=part.encode('utf8')
                out.extend(self.block(raw,prev))
                prev=raw[-1]
        return out
    def decode(self,ids):
        return b''.join(self.table[i] for i in ids).decode('utf8')
    def save(self,path):
        meta={'schema':1,'pieces':[base64.b64encode(self.table[i]).decode() for i in range(4,32768)],
              'counts':self.counts,'controls':['<pad>','<s>','</s>','<unk>']}
        Path(path).write_bytes(json.dumps(meta,separators=(',',':'),sort_keys=True).encode())
    @classmethod
    def load(cls,path):
        x=json.loads(Path(path).read_bytes())
        if x['schema']!=1 or x['controls']!=['<pad>','<s>','</s>','<unk>']:raise ValueError('format')
        c=x['counts']
        if c is not None:
            def ints(d):return {int(k):v for k,v in d.items()}
            c=[ints(c[0]),{int(k):ints(v) for k,v in c[1].items()}]
        return cls({i:base64.b64decode(v,validate=True) for i,v in enumerate(x['pieces'],4)},c)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('text')
    a=p.parse_args()
    v=ByteVocab.load(a.file)
    ids=v.encode(a.text)
    if v.decode(ids)!=a.text:raise RuntimeError('roundtrip')
    print(json.dumps(dict(ids=ids,tokens=len(ids),utf8_bytes=len(a.text.encode()),exact=True)))
