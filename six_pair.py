"""Paired retraining. Same corpus, schedule, posterior formula, ordering and clipping."""
from six_head import prepare,make,pack,head,weights,guard,mix,OUT,inputs,panel,stream,digest,check
from train import schedule
import torch,time,sys,json,math
from pathlib import Path

def joint(n,q,x,y,tables):
    flag,prob=tables[-2:]
    # Preserve the old stable 50:50 policy immediately after a protected Han token.
    w=weights(n,q.log()).masked_fill(flag[x],0.)
    return guard(mix(n,w,q),x,y,flag,prob)

def run(root,seed):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    v,steps,packs,tables=prepare()
    cfg=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    models={a:make(a,seed,False) for a in ['dense','adaptive']}
    opts={a:torch.optim.AdamW([dict(params=[p for p in m.parameters() if p.ndim>=2],weight_decay=.1),
        dict(params=[p for p in m.parameters() if p.ndim<2],weight_decay=0.)],lr=.003,betas=(.9,.95),foreach=False) for a,m in models.items()}
    init=[digest(b''.join(p.detach().numpy().tobytes() for p in m.model.parameters())) for m in models.values()]
    check(init[0]==init[1],'different backbone')
    log=[]
    for i,seqs in enumerate(packs,1):
        row={}
        for a in list(models)[::1 if (i+seed)%2 else -1]:
            m=models[a];opt=opts[a];t=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:group['lr']=schedule(cfg,i)
            count=sum(len(s)-1 for s in seqs);value=0.
            for j in (0,8):
                x,y=pack(seqs[j:j+8])
                n,q,valid=head(a,m,m.model(x),x,y,tables)
                loss=-joint(n,q,x,y,tables)[valid].sum()/count
                loss.backward();value+=loss.item()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            row[a]=[time.perf_counter()-t,value]
        log.append(row)
        if i%10==0:print(seed,i,row,flush=True)
    data=inputs(root,False)
    scores={}
    with torch.inference_mode():
        for a,m in models.items():
            m.eval();scores[a]=[]
            for j in [7,8]:
                result={}
                for k,docs in panel(data,j).items():
                    seqs=[]
                    for s in docs:
                        ids=v.encode(s)
                        check(v.decode(ids)==s,'decode')
                        seqs.extend([1]+ids[t:t+128] for t in range(0,len(ids),128))
                    bits=0.
                    for t in range(0,len(seqs),4):
                        x,y=pack(seqs[t:t+4])
                        n,q,valid=head(a,m,m.model(x),x,y,tables)
                        bits-=joint(n,q,x,y,tables)[valid].double().sum().item()/math.log(2)
                    result[k]=dict(raw=digest(stream(docs)),bytes=sum(len(s.encode()) for s in docs),bits=bits)
                scores[a].append(result)
    (OUT/('pair'+str(seed)+'.json')).write_bytes(stream(dict(seed=seed,init=init,plan=digest(stream(steps)),log=log,scores=scores)))
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
