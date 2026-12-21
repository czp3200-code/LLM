"""Equal training token budget, disjoint scoring slices vs vocab_joint."""
from pathlib import Path
import json,sys
from byte_vocab import ByteVocab
from vocab_fresh import inputs,check,stream,digest

def panel(root):
    rows=inputs(root,False)
    return {d:([s[2048:4096] for s in v] if d=='python' else [s[:512] for s in v[32:64]]) for d,v in rows.items()}

def prepare(root):
    rows=panel(root)
    out={}
    for arm in ('balanced-mix','mdl'):
        folder=Path('runs/pack-'+arm)
        meta=json.loads((folder/'meta.json').read_bytes())
        check(all(digest((folder/k).read_bytes())==v for k,v in meta['sha256'].items()),'dictionary')
        codec=ByteVocab.load(folder/'dictionary.json')
        domains={}
        for d,items in rows.items():
            seqs=[codec.encode(s) for s in items]
            check(all(codec.decode(z)==s and z for z,s in zip(seqs,items,strict=True)),'roundtrip')
            domains[d]=dict(raw=digest(stream(items)),bytes=sum(len(s.encode()) for s in items),
                            ids=digest(stream(seqs)),tokens=sum(map(len,seqs)),records=len(items))
        out[arm]=dict(meta=meta,domains=domains)
    return out

def evaluate(root):
    from vocab_joint import load,score,torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows=panel(root)
    out=prepare(root)
    for arm,names in [('balanced-mix',['balanced-mix','control2']),('mdl',['mdl1','mdl2'])]:
        codec=ByteVocab.load(Path('runs/pack-'+arm)/'dictionary.json')
        seqs={k:[codec.encode(x) for x in v] for k,v in rows.items()}
        out[arm]['runs']={}
        for seed,name in zip([7421,7422],names,strict=True):
            folder=Path('runs/lm-'+name)
            run=json.loads((folder/'run.json').read_bytes())
            check(run['config']['seed']==seed and run['sha']==out[arm]['meta']['sha256'],'wrong run')
            with torch.inference_mode():
                lm,h=load(name)
                bits={k:score(lm,v) for k,v in seqs.items()}
            out[arm]['runs'][str(seed)]=dict(checkpoint=h,bits=bits)
            print(name,bits,file=sys.stderr,flush=True)
    return out
if __name__=='__main__':
    print(json.dumps((prepare if '--pack' in sys.argv else evaluate)(Path(sys.argv[1])),indent=2))
