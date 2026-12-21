"""Re-score the two archived 32K checkpoints on the byte4 text. Different prediction horizons."""
import json,sys
from pathlib import Path
import torch
from model import LM
from safetensors.torch import load_file
from joint_raw import parent
from vocab_fresh import inputs,stream,digest,check
from vocab_joint import score

@torch.inference_mode()
def compare(root):
    torch.set_num_threads(1)
    codec=parent()
    data=inputs(root,False)
    meta=json.loads(Path('evidence/raw3/scores.json').read_bytes())['base']['runs']
    result={}
    for seed in ['7421','7422']:
        path=Path('runs/raw3/base'+seed+'/model.safetensors')
        check(digest(path.read_bytes())==meta[seed]['info']['checkpoint'],'wrong reference')
        model=LM(json.loads(Path('cfg/byte32-smoke.json').read_bytes())).float().eval()
        model.load_state_dict(load_file(str(path)))
        result[seed]={}
        for k,v in data.items():
            docs=[s[6144:8192] for s in v] if k=='python' else [s[:512] for s in v[96:128]]
            seq=[codec.encode(s) for s in docs]
            check(all(codec.decode(z)==s for z,s in zip(seq,docs,strict=True)),'mismatch')
            result[seed][k]=dict(raw=digest(stream(docs)),bytes=sum(len(s.encode()) for s in docs),tokens=sum(map(len,seq)),bits=score(model,seq))
    print(json.dumps(result,indent=2))
if __name__=='__main__':compare(Path(sys.argv[1]))
