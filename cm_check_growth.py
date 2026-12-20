"""Verify real small-checkpoint lifting and a reduced, synthetic MoE period expansion."""
from pathlib import Path
import argparse,torch,json,hashlib
from safetensors.torch import load_file
from model import LM
from cm_experts import HybridLM
from cm_joint import expand_periods
from cm_growth import transfer
from ckpt import manifest,hashfile
from cm_plan import load,guard

def dense(src,after,final):
    a,b,c=[manifest(p) for p in (src,after,final)]
    guard(b['growth']['source_index_sha256']==hashfile(src/'index.json'),'wrong parent')
    guard(a['state']==b['state'] and a['data']==b['data']==c['data'],'cursor changed')
    guard(b['config']==c['config'] and b['config']['layers']==a['config']['layers']*2,'depth')
    guard(b['config']['vocab']==1024 and b['config']['d']<=128,'fixture audit only')
    A,B,C=[load_file(str(p/'r00000.safetensors')) for p in (src,after,final)]
    old=fresh=0
    updates=c['state']['step']-a['state']['step']
    guard(updates>0,'no continuation')
    for name in b['catalog']:
        parent,new,zero=transfer(name)
        parent_w=A['model.'+parent]
        t=B['model.'+name]
        guard(torch.all(t==0).item() if zero else torch.equal(parent_w,t),'initial state '+name)
        for key in ['adam.exp_avg.','adam.exp_avg_sq.','adam.step.']:
            q=B[key+name]
            guard(torch.all(q==0).item() if new else torch.equal(q,A[key+parent]),'Adam state '+name)
        guard(C['adam.step.'+name].item()==B['adam.step.'+name].item()+updates,'step drift')
        if zero:guard(C['model.'+name].count_nonzero().item()>0,'dead new branch')
        fresh+=int(new)
        old+=int(not new)
    guard(torch.equal(A['cpu_rng'],B['cpu_rng']),'RNG reset')
    before=LM(a['config']).eval()
    after_lm=LM(b['config']).eval()
    for net,t in ((before,A),(after_lm,B)):
        net.load_state_dict({k[6:]:v for k,v in t.items() if k.startswith('model.')})
    with torch.inference_mode():
        x=torch.randint(1024,(4,128))
        delta=float((before(x)-after_lm(x)).abs().max())
    guard(delta==0.,'identity failed')
    return dict(parent_step=a['state']['step'],restored_step=b['state']['step'],last_step=c['state']['step'],
        preserved=old,fresh=fresh,logits_max_abs=delta,matched_cursors=True,new_branches_updated=True)
def conditional():
    # This is a graph test on synthetic tensors. No 70B weights or acceptance results.
    cfg=load()
    c={**cfg['common'],**cfg['conditional'],'layers':6,'d':64,'heads':4,'kv':2,'ff':128,'expert_ff':32,
       'window':8,'tile':4,'vocab':128,'seq':24,'experts':8,'ce_chunk':16}
    net=HybridLM(c)
    opt=torch.optim.AdamW([{'params':[p for p in net.parameters() if p.ndim==2],'weight_decay':.1},
                            {'params':[p for p in net.parameters() if p.ndim==1],'weight_decay':0.}],
                           lr=.002,foreach=False)
    x=torch.randint(c['vocab'],(3,c['seq']+1))
    def step():
        net.train()
        opt.zero_grad(set_to_none=True)
        loss,counts=net(x[:,:-1],x[:,1:])
        guard(torch.isfinite(loss).item(),'nonfinite')
        per=x.size(0)*c['seq']*c['top_k']
        guard(torch.all(counts.sum(1)==per).item(),'missing route')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.update_bias(counts)
        opt.zero_grad(set_to_none=True)
        return int(counts.sum())
    early=step()
    net.eval()
    with torch.no_grad():
        a,_=net(x[:,:-1])
    prev={id(k):v['exp_avg'].clone() for k,v in opt.state.items()}
    old_ids=set(map(id,net.parameters()))
    expand_periods(net,opt)
    for p,s in opt.state.items():guard(torch.equal(prev[id(p)],s['exp_avg']),'lost optimizer history')
    guard(set(map(id,net.parameters()))=={id(p) for g in opt.param_groups for p in g['params']},'unregistered params')
    guard(all(p not in opt.state for p in net.parameters() if id(p) not in old_ids),'fresh moments')
    net.eval()
    with torch.no_grad():
        b,_=net(x[:,:-1])
    delta=float((a-b).abs().max())
    guard(delta==0.,'identity failed')
    late=step()
    guard(late==2*early,'incorrect routing work')
    learned=sum(int(p.count_nonzero()>0) for n,p in net.named_parameters() if id(p) not in old_ids and n.endswith(('down_proj.weight','o_proj.weight')))
    guard(learned>0,'dead experts')
    # Round-trip includes router buffers and both Adam time scales.
    target=HybridLM({**c,'layers':12})
    target.load_state_dict(net.state_dict(),strict=True)
    opt2=torch.optim.AdamW([{'params':[p for p in target.parameters() if p.ndim==2]},
                            {'params':[p for p in target.parameters() if p.ndim==1]}],lr=.002,foreach=False)
    opt2.load_state_dict(opt.state_dict())
    for v,w in zip(net.parameters(),target.parameters(),strict=True):
        guard((v in opt.state)==(w in opt2.state),'optimizer map drift')
        if v in opt.state:
            for k,q in opt.state[v].items():guard(torch.equal(q,opt2.state[w][k]),'moment mismatch')
    with torch.inference_mode():
        z,_=net.eval()(x[:,:-1])
        zz,_=target.eval()(x[:,:-1])
    guard(torch.equal(z,zz),'resume changed logits')
    return dict(shape_only_fixture=True,initial_layers=6,final_layers=12,logits_max_abs=delta,
                routes_before=early,routes_after=late,learned_new_outputs=learned,post_reload_max_abs=float((z-zz).abs().max()))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--src',type=Path,default=Path('runs/grow-small/step0000060-at0000060'))
    a.add_argument('--after',type=Path,default=Path('runs/grow-converted'))
    a.add_argument('--final',type=Path,default=Path('runs/grow-full/step0000120-at0000120'))
    p=a.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(70170)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(dict(dense=dense(p.src,p.after,p.final),reduced_experts=conditional(),
          hardware70B=False,source=hashfile(__file__)),indent=2))

