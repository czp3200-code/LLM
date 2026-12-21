"""CPU adapter for the existing 2048/8192 checkpoints. ID order at API boundary is canonical."""
from five_guard import guard_table,guard
from five_head import prior,mix,plan,parent,encode,stream,digest,check,LM,load_file,Path,torch,nn,json,sys

def distribution(neural_logp,prev,tab,last,flag,prob):
    # [N,V] for sampling. Unlike teacher forcing, this enumerates every class.
    ids=torch.arange(neural_logp.size(-1))
    combined=mix(neural_logp,torch.zeros_like(prev,dtype=torch.float)[:,None],tab[last[prev]])
    return guard(combined,prev[:,None],ids,flag,prob)

@torch.inference_mode()
def predict(seed,text):
    torch.set_num_threads(1)
    v=parent();tab,last=prior(v);flag,prob=guard_table(v)
    ids=torch.tensor([i for blocks in plan() for seq in encode(v,blocks) for i in seq[1:]])
    rank=torch.bincount(ids,minlength=32768).argsort(descending=True,stable=True).argsort()
    old=json.loads(Path('evidence/byte4/confirm.json').read_bytes())
    file=Path('runs/byte4/adaptive'+seed+'.safetensors')
    check(digest(stream(rank.tolist()))==old['rank'] and digest(file.read_bytes())==old['models']['adaptive'+seed]['weights'],'rank or weights')
    m=LM(json.loads(Path('cfg/byte32-smoke.json').read_bytes())).float()
    m.lm_head=nn.AdaptiveLogSoftmaxWithLoss(128,32768,[2048,8192],div_value=4.)
    m.load_state_dict(load_file(str(file)));m.eval()
    x=torch.tensor([([1]+v.encode(text))[-128:]])
    h=m.model(x)[:,-1]
    logp=distribution(m.lm_head.log_prob(h)[:,rank],x[:,-1],tab,last,flag,prob)
    check(abs(logp.exp().sum().item()-1)<1e-5,'unnormalized')
    p,t=logp.exp().topk(5)
    return list(zip(t[0].tolist(),p[0].tolist()))
if __name__=='__main__':print(predict(sys.argv[1],sys.argv[2]))
