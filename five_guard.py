"""One neural pass. Add a normalized character prior only after observed Han tokens."""
from five_head import *
from vocab_context import required

def guard_table(v):
    common=required(False)
    flag=torch.tensor([False]*4+[v.table[i] in common for i in range(4,32768)])
    check(int(flag.sum())==3755,'protected set')
    return flag,flag.float()/flag.sum()

def guard(logp,prev,target,flag,prob):
    # Fixed mixture independent of the label. Only the lookup uses the target.
    return torch.where(flag[prev],torch.logaddexp(logp+math.log(.25),prob[target].log()+math.log(.75)),logp)

@torch.inference_mode()
def run(root,seed):
    torch.set_num_threads(1)
    v=parent();cfg=json.loads(Path('cfg/byte32-smoke.json').read_bytes())
    tab,last=prior(v);flag,prob=guard_table(v)
    ids=torch.tensor([i for b in plan() for x in encode(v,b) for i in x[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    data=inputs(root,False);report={}
    for kind in ['mix','adaptive','dense']:
        m=LM(cfg).float()
        file=Path('runs/raw3/base'+seed+'/model.safetensors')
        if kind!='dense':
            m.lm_head=nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
            file=Path('runs/byte4/adaptive'+seed+'.safetensors')
        if kind=='mix':
            m.gate=nn.Linear(128,1)
            file=OUT/('mix'+seed+'.safetensors')
        m.load_state_dict(load_file(str(file)));m.eval()
        report[kind]=dict(weights=digest(file.read_bytes()),panels=[])
        for j in (range(5) if kind=='mix' else [3,4]):
            result={}
            for k,docs in panel(data,j).items():
                seqs=[]
                for s in docs:
                    ids=v.encode(s)
                    check(v.decode(ids)==s,'roundtrip')
                    seqs.extend([1]+ids[i:i+128] for i in range(0,len(ids),128))
                bits=before=static=0.;uses=0
                for i in range(0,len(seqs),4):
                    z=nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs[i:i+4]],batch_first=True)
                    x,y=z[:,:-1],z[:,1:]
                    h=m.model(x)[y!=0];t=y[y!=0];prev=x[y!=0]
                    if kind=='dense':n=-nn.functional.cross_entropy(m.lm_head(h),t,reduction='none')
                    else:n=m.lm_head(h,rank[t]).output
                    if kind=='mix':
                        n=mix(n,m.gate(h).flatten(),tab[last[prev],t])
                        before-=n.double().sum().item()/math.log(2)
                        uses+=int(flag[prev].sum())
                        n=guard(n,prev,t,flag,prob)
                    if kind!='mix':
                        constant=mix(n,torch.zeros_like(n),tab[last[prev],t])
                        static-=guard(constant,prev,t,flag,prob).double().sum().item()/math.log(2)
                    bits-=n.double().sum().item()/math.log(2)
                result[k]=dict(raw=digest(stream(docs)),bytes=sum(len(x.encode()) for x in docs),bits=bits,uses=uses,before=before,static=static)
            report[kind]['panels'].append(result)
            print(seed,kind,j,[round(a['bits']/a['bytes'],4) for a in result.values()],flush=True)
    (OUT/('guard'+seed+'.json')).write_bytes(stream(report))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
