"""Secondary common-text panel. No optimization or routing fit on these slices."""
import torch,sys,json,math
from pathlib import Path
from safetensors.torch import load_file
from joint_raw import plan,parent,encode,stream,digest,check
from model import LM
from vocab_fresh import inputs

@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    v=parent()
    ids=torch.tensor([i for b in plan() for x in encode(v,b) for i in x[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    rows=inputs(root,False)
    result={'rank':digest(stream(rank.tolist())),'texts':{},'models':{}}
    batches={}
    for k,s in rows.items():
        docs=[x[8192:10240] for x in s] if k=='python' else [x[:512] for x in s[128:160]]
        seqs=[]
        for x in docs:
            seq=v.encode(x)
            check(v.decode(seq)==x,'roundtrip')
            seqs.extend([1]+seq[i:i+128] for i in range(0,len(seq),128))
        batches[k]=[torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seqs[i:i+4]],batch_first=True) for i in range(0,len(seqs),4)]
        result['texts'][k]=dict(sha=digest(stream(docs)),bytes=sum(len(x.encode()) for x in docs),count=len(docs))
    for seed in ('7421','7422'):
        for arm in ('base','adaptive','wide'):
            lm=LM(json.loads(Path('cfg/byte32-smoke.json').read_bytes())).float()
            if arm=='base':
                file=Path('runs/raw3/base'+seed+'/model.safetensors')
                check(digest(file.read_bytes())==json.loads(Path('evidence/raw3/scores.json').read_bytes())['base']['runs'][seed]['info']['checkpoint'],'base')
            else:
                file=Path('runs/byte4')/(arm+seed+'.safetensors')
                lm.lm_head=torch.nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192] if arm=='adaptive' else [8192,16384],div_value=4.)
            lm.load_state_dict(load_file(str(file)))
            lm.eval()
            bits={}
            for k,blocks in batches.items():
                loss=0.
                for z in blocks:
                    y=z[:,1:]
                    h=lm.model(z[:,:-1])[y!=0]
                    t=y[y!=0]
                    if arm=='base':nll=torch.nn.functional.cross_entropy(lm.lm_head(h),t,reduction='none')
                    else:nll=-lm.lm_head(h,rank[t]).output
                    loss+=nll.double().sum().item()
                bits[k]=loss/math.log(2)
            result['models'][arm+seed]=dict(weights=digest(file.read_bytes()),bits=bits)
    print(json.dumps(result,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
