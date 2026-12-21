"""Paired CPU research runs. Every raw record, chunk and update is shared."""
import json,sys,math,time
from pathlib import Path
from vocab_mdl import BASE,unpack
from byte_vocab import ByteVocab
from token_reference import digest,stream,check
ROOT=Path('runs/raw3')
def parent():
    p=BASE/'dictionary.json'
    check(digest(p.read_bytes())==json.loads(Path('evidence/vocab32-context-index.json').read_bytes())['models']['balanced-mix']['sha256'],'parent')
    return ByteVocab.load(p)

def plan():
    v=parent()
    rows=unpack(v,'train')
    chunks=[];buf=[];n=0
    for s in rows:
        ids=[1,*v.encode(s),2]
        if n+len(ids)>128 and buf:
            chunks.append(buf);buf=[];n=0
        if len(chunks)==1600:break
        buf.append(s);n+=len(ids)
        if n>=128:
            chunks.append(buf);buf=[];n=0
        if len(chunks)==1600:break
    check(len(chunks)==1600,'short')
    return [chunks[i:i+16] for i in range(0,len(chunks),16)]

def encode(v,blocks):
    result=[]
    for docs in blocks:
        seq=[]
        for s in docs:
            ids=v.encode(s)
            check(v.decode(ids)==s and min(ids)>=4,'roundtrip')
            seq.extend([1,*ids,2])
        result.append(seq)
    return result

def run(arm,seed):
    import torch
    from train import setup,build,schedule
    from safetensors.torch import save_file
    c=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    c['seed']=seed
    dev,w,r=setup(c,'cpu',2)
    lm,net,_,opt=build(c,dev,w)
    out=ROOT/(arm+str(seed))
    out.mkdir(parents=True,exist_ok=False)
    steps=plan()
    if arm=='base':v=parent()
    else:
        from joint_feedback import codec
        v=codec(ROOT,arm)
    init=digest(b''.join(p.detach().numpy().tobytes() for p in lm.parameters()))
    started=time.perf_counter()
    with (out/'trace.jsonl').open('x') as log:
        for i,blocks in enumerate(steps,1):
            ids=encode(v,blocks)
            count=sum(len(x)-1 for x in ids)
            lr=schedule(c,i)
            for g in opt.param_groups:g['lr']=lr
            opt.zero_grad(set_to_none=True)
            value=0.
            for j in (0,8):
                part=ids[j:j+8]
                z=torch.nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.long,device=dev) for x in part],batch_first=True) # [8,T+1]
                y=z[:,1:]                                       # [8,T]
                h=lm.model(z[:,:-1])                            # [8,T,D]
                logits=lm.lm_head(h[y!=0])                      # [N,V]
                loss=torch.nn.functional.cross_entropy(logits,y[y!=0],reduction='sum')/count
                loss.backward()
                value+=loss.item()
            gn=torch.nn.utils.clip_grad_norm_(lm.parameters(),1.,error_if_nonfinite=True,foreach=False)
            check(math.isfinite(value),'nonfinite')
            opt.step()
            print(json.dumps(dict(step=i,raw=digest(stream(blocks)),bytes=sum(len(s.encode()) for b in blocks for s in b),
                tokens=count,loss=value,grad=float(gn),lr=lr,max_context=max(map(len,ids))-1)),file=log,flush=True)
    save_file(lm.state_dict(),str(out/'model.safetensors'))
    info=dict(arm=arm,seed=seed,torch=str(torch.__version__),init=init,elapsed=time.perf_counter()-started,
        checkpoint=digest((out/'model.safetensors').read_bytes()),plan=digest(stream(steps)))
    (out/'info.json').write_bytes(stream(info))
    print(info)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
