"""Independent common-text development scoring on FP32 CPU. Include every content token, no padding or EOS loss."""
import argparse,math,json
from pathlib import Path
from vocab_pack import get_codec
from token_reference import samples,stream,digest,check
ARMS=('standard','balanced','balanced-mix')
def comparison(base,root,standard,models):
    import torch
    from model import LM
    from ckpt import manifest
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    rows=samples(root)
    known=json.loads(Path('evidence/token-reference.json').read_bytes())['domains']
    for k,v in rows.items():
        check(digest(stream(v))==known[k]['sha'],'development text changed')
    rows={k:([x[:1600] for x in v] if k=='python' else v[:64]) for k,v in rows.items()}
    result={'raw':{k:dict(sha=digest(stream(v)),bytes=sum(len(x.encode()) for x in v),samples=len(v)) for k,v in rows.items()},'arms':{}}
    for arm in ARMS:
        codec,dictionary=get_codec(arm,standard,models)
        folder=base/('lm-'+arm)
        run=json.loads((folder/'run.json').read_bytes())
        path=folder/'step0000100-at0000100'
        index=manifest(path)
        check(run['config']==cfg and run['sha']['dictionary.json']==digest(dictionary.read_bytes()),'run mismatch')
        state=load_file(str(path/'r00000.safetensors'))
        lm=LM(cfg).float().cpu().eval()
        lm.load_state_dict({k[6:]:v for k,v in state.items() if k.startswith('model.')},strict=True)
        scores={}
        with torch.inference_mode():
            for k,items in rows.items():
                pairs=[];n=0
                for s in items:
                    ids=codec.encode(s)
                    check(codec.decode(ids)==s,'text drift')
                    for i in range(0,len(ids),128):
                        block=ids[i:i+128];m=len(block)
                        pairs.append(([1]+block[:-1]+[0]*(128-m),block+[-100]*(128-m)))
                        n+=m
                total=0.
                for i in range(0,len(pairs),4):
                    x,y=zip(*pairs[i:i+4])
                    logits=lm(torch.tensor(x,dtype=torch.long,device='cpu'))  # [B,128,32768]
                    labels=torch.tensor(y,dtype=torch.long,device='cpu')      # [B,128]
                    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),labels.flatten(),reduction='none',ignore_index=-100)
                    total+=loss.double().sum().item()
                scores[k]=dict(nll=total,content_tokens=n,blocks=len(pairs),bpb=total/math.log(2)/result['raw'][k]['bytes'])
        result['arms'][arm]=dict(scores=scores,checkpoint=digest((path/'index.json').read_bytes()))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['base','root','standard','models']:p.add_argument('--'+k,type=Path,required=True)
    print(json.dumps(comparison(**vars(p.parse_args())),indent=2))
