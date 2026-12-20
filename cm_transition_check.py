"""Exercise cold file migration across fresh processes. All actual models are reduced CPU fixtures."""
from pathlib import Path
import hashlib,json,sys,subprocess,argparse,tempfile
import torch
from cm_plan import load,guard
from cm_joint import expand_periods
from cm_experts import HybridLM
from cm_transition import optimizer,ADAM,save_small,migrate,restore_small,validate,full_plan
from ckpt import hashfile,write

SEED=7314
DATA=hashlib.sha256(b'synthetic-fixture|cpu|7314|3x17|int64|v128').hexdigest()

def profiles():
    q=load()
    early={**q['common'],**q['conditional'],'layers':6,'d':64,'ff':128,'expert_ff':32,
           'heads':4,'kv':2,'seq':16,'window':8,'tile':4,'experts':8,'vocab':128,'ce_chunk':16,
           'topology':dict(pp=1,ep=2,tp=1,replicas=4)}
    return early,dict(early,layers=12,topology=dict(pp=2,ep=4,tp=1,replicas=1))

def fingerprint(items):
    h=hashlib.sha256()
    for n,x in sorted(items):
        h.update(json.dumps([n,str(x.dtype),list(x.shape)],separators=(',',':')).encode()+b'\0')
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def inspect(net,opt):
    states=[]
    for n,p in net.named_parameters():
        if p in opt.state:
            for field in ADAM:states.append((n+'.'+field,opt.state[p][field]))
    return dict(weights=fingerprint(net.named_parameters()),biases=fingerprint(net.named_buffers()),
        adam=fingerprint(states),live=len(states)//3,empty=sum(p not in opt.state for p in net.parameters()),
        cpu_rng=fingerprint([('cpu_rng',torch.get_rng_state())]))

def step(net,opt,index):
    net.train()
    x=torch.randint(128,(3,17),device='cpu',dtype=torch.int64)       # [3,T+1]
    loss,freq=net(x[:,:-1],x[:,1:])                                 # scalar, [sparse,E]
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    net.update_bias(freq)
    opt.zero_grad(set_to_none=True)
    return dict(step=index,nll=loss.item(),norm=norm.item(),input_sha=fingerprint([('xy',x)]),
                dispatch=freq.sum().item(),after=inspect(net,opt))

@torch.no_grad()
def probe(net):
    x=(torch.arange(48).reshape(3,16)*7+3)%128                       # [3,T]
    logits,_=net.eval()(x)
    return logits

def produce(root):
    a,b=profiles()
    torch.manual_seed(SEED)
    net=HybridLM(a).cpu().float()
    opt=optimizer(net)
    # Deterministic ties produce idle experts and genuinely absent Adam slots.
    with torch.no_grad():
        for block in net.layers:
            if block.is_sparse:block.mlp.router.weight.zero_()
    before=[step(net,opt,j) for j in [1,2]]
    prior=probe(net)
    snap=save_small(root/'source',net,opt,2,DATA)
    expand_periods(net,opt)
    net.config=b
    expanded=probe(net)
    guard(torch.equal(prior,expanded),'growth changed the residual path')
    initial=inspect(net,opt)
    after=[step(net,opt,j) for j in [3,4,5]]
    guard(initial['empty']>0 and after[-1]['after']['live']>initial['live'],'cold Adam state not exercised')
    write(root/'reference.json',dict(before=before,after=after,initial=initial,source=snap,
       immediate=fingerprint([('logits',expanded)]),max_abs_growth=(prior-expanded).abs().max().item()))

def transform(root):
    ref=json.loads((root/'reference.json').read_text())
    anchor=migrate(root/'source',root/'target',ref['source'],profiles()[1])
    write(root/'out-anchor.json',dict(digest=anchor))

def resume(root):
    reference=json.loads((root/'reference.json').read_text())
    digest=json.loads((root/'out-anchor.json').read_text())['digest']
    model,opt,cursor=restore_small(root/'target',digest,DATA,profiles()[1])
    guard(cursor==2 and reference['initial']==inspect(model,opt),'dropped moments, bias or RNG')
    guard(reference['immediate']==fingerprint([('logits',probe(model))]),'logit drift')
    result=[step(model,opt,j) for j in range(cursor+1,cursor+4)]
    guard(reference['after']==result,'continued trajectory changed')
    write(root/'resumed.json',result)

def negatives(root,anchor):
    _,b=profiles()
    ok=[]
    def refused(label,fn):
        try:fn()
        except (ValueError,OSError):ok.append(label)
        else:raise RuntimeError('negative control accepted: '+label)
    dst=root/'target'
    wrong=dict(b,top_k=4)
    refused('wrong_data',lambda:restore_small(dst,anchor,'0'*64,b))
    refused('wrong_model',lambda:restore_small(dst,anchor,DATA,wrong))
    refused('wrong_anchor',lambda:validate(dst,'0'*64))
    key=dst/'COMMITTED'
    contents=key.read_bytes()
    key.unlink()
    refused('no_commit',lambda:validate(dst,anchor))
    key.write_bytes(contents)
    f=next(dst.glob('pp01-ep*.safetensors'))
    body=f.read_bytes()
    f.write_bytes(body[:-1]+bytes([body[-1]^128]))
    refused('corrupt_expert',lambda:validate(dst,anchor))
    f.write_bytes(body)
    src=root/'source'
    refused('change_router',lambda:migrate(src,root/'bad',hashfile(src/'index.json'),wrong))
    guard(not (root/'bad'/'COMMITTED').exists(),'failed migration committed')
    validate(dst,anchor)
    return ok

def run(root):
    for action in ['produce','transform','resume']:
        subprocess.run([sys.executable,__file__,'--stage',action,'--work',str(root)],check=True)
    r=json.loads((root/'reference.json').read_text())
    anchor=json.loads((root/'out-anchor.json').read_text())['digest']
    src=validate(root/'source',r['source'])
    dst=validate(root/'target',anchor)
    guard(dst['source_index']==r['source'] and dst['active']!=[],'lineage')
    summary=dict(protocol='CPU reduced only, logical PP/EP layout, three fresh processes',seed=SEED,
        hardware70B=False,booked_multiplier=1.,torch=torch.__version__,source_sha=r['source'],target_sha=anchor,
        old_shards=len(src['files'])-1,new_shards=len(dst['files'])-1,from_mesh=src['config']['topology'],
        to_mesh=dst['config']['topology'],before=r['before'],initial=r['initial'],reference=r['after'],
        resumed=json.loads((root/'resumed.json').read_text()),immediate_logits_max_abs=r['max_abs_growth'],
        negative_controls=negatives(root,anchor),plan=full_plan(),
        sources={n:hashfile(n) for n in ['cm_transition_check.py','cm_transition.py','cm_joint.py','cm_experts.py','cm_plan.py','model.py','ckpt.py','cfg/cm-70b.json']})
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['produce','transform','resume'])
    ap.add_argument('--work',type=Path)
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.stage:
        if not a.work:ap.error('--stage requires --work')
        dict(produce=produce,transform=transform,resume=resume)[a.stage](a.work)
    elif a.work:
        a.work.mkdir(parents=True,exist_ok=False)
        print(json.dumps(run(a.work),indent=2))
    else:
        with tempfile.TemporaryDirectory() as folder:print(json.dumps(run(Path(folder)),indent=2))
