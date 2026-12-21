"""Prefix evidence mixing and matched head/update measurement. CPU FP32."""
from five_guard import guard,guard_table
from five_head import *
from torch.nn import functional as F
from statistics import median
OUT=Path('runs/six')
def weights(n,q,width=16):
    # [B,T] previous clipped log odds; previous scores only, block reset.
    diff=(q.detach()-n.detach()).clamp(-4,4)
    sums=F.pad(diff.cumsum(1),(1,0))
    t=torch.arange(n.size(1))
    return ((sums[:,t]-sums[:,(t-width).clamp_min(0)])/8).clamp(-2,2)

def context(n,q,prev,target,flag,prob):
    # [B,T] neural log probabilities, tokenizer probabilities, shifted inputs, targets
    w=weights(n,q.log())
    return guard(mix(n,w,q),prev,target,flag,prob)

def prepare():
    v=parent();steps=plan()
    packs=[encode(v,b) for b in steps]
    ids=torch.tensor([i for blocks in packs for x in blocks for i in x[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    return v,steps,packs,(rank,*prior(v),*guard_table(v))

def make(kind,seed,trained):
    c=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    torch.manual_seed(seed)
    m=LM(c).float()
    file=Path('runs/raw3/base'+str(seed)+'/model.safetensors')
    if kind=='adaptive':
        m.lm_head=nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
        file=Path('runs/byte4/adaptive'+str(seed)+'.safetensors')
    if trained:
        report=json.loads(Path('evidence/five/guard'+str(seed)+'.json').read_bytes())
        check(digest(file.read_bytes())==report[kind]['weights'],'checkpoint')
        m.load_state_dict(load_file(str(file)))
        m.eval()
    return m

def head(kind,m,h,x,y,tables):
    rank,tab,last,flag,prob=tables
    valid=y!=0;t=y[valid];z=h[valid]                         # [N,D]
    if kind=='adaptive':n=m.lm_head(z,rank[t]).output
    else:n=-F.cross_entropy(m.lm_head(z),t,reduction='none')
    n=torch.zeros_like(y,dtype=n.dtype).masked_scatter(valid,n)
    q=tab[last[x],y]                                         # [B,T]
    return n,q,valid

def pack(rows):
    z=nn.utils.rnn.pad_sequence([torch.tensor(s) for s in rows],batch_first=True)
    return z[:,:-1],z[:,1:]

def bench():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    _,steps,packs,tables=prepare()
    models={a:make(a,7421,False) for a in ['dense','adaptive']}
    opts={a:torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=False) for a,m in models.items()}
    log=[]
    for i,seqs in enumerate(packs[:16]):
        row={}
        for a in list(models)[::1 if i%2 else -1]:
            m=models[a];opt=opts[a];t=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=.003*min(1,(i+1)/10)
            count=sum(len(s)-1 for s in seqs)
            value=0.
            for j in (0,8):
                x,y=pack(seqs[j:j+8])
                n,q,valid=head(a,m,m.model(x),x,y,tables)
                loss=-context(n,q,x,y,*tables[-2:])[valid].sum()/count
                loss.backward();value+=loss.item()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            row[a]=[time.perf_counter()-t,value]
        log.append(row)
        print(i,row,flush=True)
    (OUT/'steps.json').write_bytes(stream(dict(plan=digest(stream(steps)),warm=4,log=log)))

@torch.inference_mode()
def evaluate(root,seed):
    torch.set_num_threads(1)
    v,steps,_,tables=prepare()
    data=inputs(root,False)
    results={}
    for a in ('dense','adaptive'):
        m=make(a,seed,True)
        results[a]=[]
        for j in (5,6):
            out={}
            for k,docs in panel(data,j).items():
                seqs=[]
                for s in docs:
                    ids=v.encode(s)
                    check(v.decode(ids)==s,'decode')
                    seqs.extend([1]+ids[t:t+128] for t in range(0,len(ids),128))
                bits=[0.,0.]
                for t in range(0,len(seqs),4):
                    x,y=pack(seqs[t:t+4])
                    n,q,valid=head(a,m,m.model(x),x,y,tables)
                    scores=[guard(mix(n,torch.zeros_like(n),q),x,y,*tables[-2:]),context(n,q,x,y,*tables[-2:])]
                    for i,p in enumerate(scores):bits[i]-=p[valid].double().sum().item()/math.log(2)
                out[k]=dict(raw=digest(stream(docs)),bytes=sum(len(x.encode()) for x in docs),bits=bits)
            results[a].append(out)
            print(a,j,flush=True)
    (OUT/('head'+str(seed)+'.json')).write_bytes(stream(results))
if __name__=='__main__':
    if sys.argv[1]=='bench':bench()
    else:evaluate(Path(sys.argv[1]),int(sys.argv[2]))
