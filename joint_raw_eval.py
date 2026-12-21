"""Frozen scoring. Four-way tokenizer ablation, paired end-to-end training."""
import json,sys
from pathlib import Path
from joint_raw import parent,ROOT
from joint_feedback import codec
from vocab_fresh import inputs,check,digest,stream
C=json.loads(Path('cfg/raw3.json').read_bytes())
def panel(rows):
    return {k:([s[C['python_start']:C['python_stop']] for s in items] if k=='python' else
        [s[:C['max_chars']] for s in items[C['sample_start']:C['sample_stop']]]) for k,items in rows.items()}

def encode(v,rows):
    ids=[v.encode(s) for s in rows]
    check(all(v.decode(x)==s and x and min(x)>=4 for x,s in zip(ids,rows,strict=True)),'text')
    return ids

def lengths(rows):
    out={}
    for arm in ['base','multi','swap','both']:
        v=parent() if arm=='base' else codec(ROOT,arm)
        out[arm]={}
        for k,samples in rows.items():
            ids=encode(v,samples)
            out[arm][k]=dict(raw=digest(stream(samples)),tokens=sum(map(len,ids)),sha=digest(stream(ids)))
        print(arm,'done',file=sys.stderr,flush=True)
    return out

def evaluate(rows):
    import torch
    from model import LM
    from safetensors.torch import load_file
    from vocab_joint import score
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    text=panel(rows)
    out={}
    for arm in ['base','both']:
        v=parent() if arm=='base' else codec(ROOT,arm)
        seq={k:encode(v,s) for k,s in text.items()}
        out[arm]=dict(panel={k:dict(raw=digest(stream(s)),bytes=sum(len(x.encode()) for x in s),tokens=sum(map(len,seq[k])),ids=digest(stream(seq[k]))) for k,s in text.items()},runs={})
        for seed in C['seeds']:
            folder=ROOT/(arm+str(seed))
            info=json.loads((folder/'info.json').read_bytes())
            file=folder/'model.safetensors'
            check(info['checkpoint']==digest(file.read_bytes()),'weights')
            model=LM(json.loads(Path('cfg/byte32-smoke.json').read_bytes())).float().cpu().eval()
            model.load_state_dict(load_file(str(file)),strict=True)
            with torch.inference_mode():bits={k:score(model,s) for k,s in seq.items()}
            out[arm]['runs'][str(seed)]=dict(info=info,bits=bits)
            print(arm,seed,bits,file=sys.stderr,flush=True)
    return out
if __name__=='__main__':
    rows=inputs(Path(sys.argv[1]),False)
    print(json.dumps((lengths if '--lengths' in sys.argv else evaluate)(rows),indent=2))
