"""Build byte-aligned science panels from explicitly annotated UTF-8 sources."""
import argparse, hashlib, json
from pathlib import Path
from cm_science_score import CLASSES

def build(raw, spans, tokenizer):
    text=raw.decode('utf-8',errors='strict')
    boundaries=[0]
    for ch in text:boundaries.append(boundaries[-1]+len(ch.encode('utf-8')))
    previous=0
    for s in spans:
        a,b=s['start'],s['end']
        if not (type(a) is int and type(b) is int and previous<=a<b<=len(raw)
                and a in boundaries and b in boundaries and s['label'] in CLASSES
                and type(s['long_range']) is bool):
            raise ValueError('invalid byte annotation')
        previous=b
    enc=tokenizer.encode(text,add_special_tokens=False)
    ids=[];labels=[];lr=[];offsets=[]
    for token,(a,b) in zip(enc.ids,enc.offsets,strict=True):
        if not 0<=a<b<=len(text):raise ValueError('empty or invalid offset')
        a,b=boundaries[a],boundaries[b]
        hits=[s for s in spans if s['start']<b and a<s['end']]
        exact=[s for s in hits if s['start']<=a and b<=s['end']]
        s=exact[0] if len(exact)==1 else None
        ids.append(token);offsets.append([a,b])
        labels.append(s['label'] if s else 'unclassified')
        lr.append(s['long_range'] if s else False)
    if len(ids)<=128:raise ValueError('insufficient tokens')
    return dict(ids=ids,labels=labels,long_range=lr,byte_offsets=offsets,
        raw_sha256=hashlib.sha256(raw).hexdigest(),raw_bytes=len(raw),
        scope='diagnostic-only',independent_acceptance=False)

def main():
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser()
    for name in ('raw','annotations','tokenizer','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    raw=a.raw.read_bytes()
    annotations=json.loads(a.annotations.read_text())
    if annotations['raw_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('raw checksum')
    result=build(raw,annotations['spans'],Tokenizer.from_file(str(a.tokenizer)))
    result['tokenizer_sha256']=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()
    with a.output.open('x') as f:json.dump(result,f,allow_nan=False,indent=2)
if __name__=='__main__':main()
