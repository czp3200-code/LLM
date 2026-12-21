"""Frozen-teacher tie breaking. Run after the three byte32 smoke jobs."""
import json,math,sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from model import LM
from ckpt import manifest,hashfile
from byte_vocab import ByteVocab
from vocab_fresh import inputs,check,stream,digest

def read(path):
    return json.loads(Path(path).read_bytes())

def load(arm):
    p=Path('runs/lm-'+arm+'/step0000100-at0000100')
    manifest(p)
    m=LM(read('cfg/byte32-smoke.json')).cpu().float().eval()
    weights=load_file(str(p/'r00000.safetensors'))
    m.load_state_dict({k[6:]:v for k,v in weights.items() if k.startswith('model.')})
    return m,hashfile(p/'index.json')

def calibrate(m,v):
    p=Path('runs/pack-balanced-mix/train.bin')
    check(hashfile(p)==read('evidence/vocab32-traces/balanced-mix.json')['sha']['train.bin'],'train')
    ids=torch.tensor(np.fromfile(p,dtype='<u4',count=32768).astype('int64')).view(-1,128)
    last=torch.tensor([256]*4+[v.table[i][-1] for i in range(4,32768)])
    groups=last[ids].flatten()                                  # [32768]
    hidden=m.model(ids).reshape(-1,128)                         # [32768,D]
    sums=torch.zeros(257,128).index_add_(0,groups,hidden)        # [257,D]
    counts=torch.bincount(groups,minlength=257)[:,None]          # [257,1]
    avg=(sums+64*hidden.mean(0))/(counts+64)
    return (-m.lm_head(avg).log_softmax(-1)/math.log(2)).numpy() # [257,V]

def score(m,seqs):
    blocks=[s[i:i+128] for s in seqs for i in range(0,len(s),128)]
    total=0.
    for i in range(0,len(blocks),4):
        y=torch.tensor([s+[-100]*(128-len(s)) for s in blocks[i:i+4]]) # [B,T]
        x=torch.cat([torch.ones_like(y[:,:1]),y[:,:-1].clamp_min(0)],1)
        z=m(x).flatten(0,1)                                     # [BT,V]
        total+=torch.nn.functional.cross_entropy(z,y.flatten(),reduction='none').double().sum().item()
    return total/math.log(2)

@torch.inference_mode()
def main(root):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    folder=Path('runs/pack-balanced-mix')
    for a in ['balanced','balanced-mix']:
        check(hashfile('runs/pack-'+a+'/dictionary.json')==read('evidence/vocab32-traces/'+a+'.json')['sha']['dictionary.json'],'vocab')
    v=ByteVocab.load(folder/'dictionary.json')
    check(v.table==ByteVocab.load('runs/pack-balanced/dictionary.json').table,'id map')
    models={a:load(a) for a in ['balanced-mix','balanced']}
    table=calibrate(models['balanced-mix'][0],v)
    prior=v.bits
    report=dict(checkpoints={k:h for k,(_,h) in models.items()},domains={},production_credit=1)
    for domain,items in inputs(root,False).items():
        rows=[s[:2048] for s in items] if domain=='python' else [s[:512] for s in items[:32]]
        n=sum(len(s.encode()) for s in rows)
        d=dict(bytes=n,sha=digest(stream(rows)),arms={})
        for alpha in [0,.5,1]:
            v.bits=lambda t,b:(1-alpha)*prior(t,b)+alpha*float(table[b,t])
            ids=[v.encode(s) for s in rows]
            if alpha==0:base=ids
            check(all(v.decode(x)==s and len(x)==len(y) for x,y,s in zip(ids,base,rows,strict=True)),'drift')
            bits={a:score(m,ids) for a,(m,_) in models.items()}
            d['arms'][str(alpha)]=dict(tokens=sum(map(len,ids)),changed=sum(x!=y for x,y in zip(ids,base)),
                sha=digest(stream(ids)),bits=bits,bpb={a:b/n for a,b in bits.items()})
        report['domains'][domain]=d
        print(domain,'done',file=sys.stderr)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
