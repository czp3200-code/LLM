"""Full compression panel. Reuse only the verified baseline counts."""
import sys,json
from pathlib import Path
from vocab_fresh import inputs,check,stream,digest
from byte_vocab import ByteVocab

def measure(root):
    p=Path('runs/pack-mdl/dictionary.json')
    model=ByteVocab.load(p)
    out={'dictionary':digest(p.read_bytes()),'domains':{}}
    for k,rows in inputs(root,False).items():
        counts=[]
        for s in rows:
            ids=model.encode(s)
            check(model.decode(ids)==s,'loss')
            counts.append(len(ids))
        out['domains'][k]=dict(tokens=sum(counts),raw=digest(stream(rows)),checks=len(rows),bytes=sum(len(s.encode()) for s in rows),counts_sha=digest(stream(counts)))
    return out
if __name__=='__main__':print(json.dumps(measure(Path(sys.argv[1])),indent=2))
