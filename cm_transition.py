"""Exact logical PP/EP checkpoint migration for HybridLM, TP=1.

One copy of each global tensor, FP32 AdamW. The full-size command is metadata
only. Actual file I/O uses the reduced reference CPU checkpoint, not the old
dense ckpt.py format, NCCL, or a 70B launcher.
"""
import argparse, hashlib, json, math, re, os
from pathlib import Path
from contextlib import ExitStack
from collections import defaultdict
from cm_plan import load,guard,count
from ckpt import hashfile,write,atomic
from cm_experts import HybridLM
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ADAM=('step','exp_avg','exp_avg_sq')
LR=.002
HYPER=dict(lr=LR,betas=[.9,.95],eps=1e-8,weight_decay=.1,foreach=False,fused=False)
def optimizer(model):
    return torch.optim.AdamW(model.parameters(),**{**HYPER,'betas':tuple(HYPER['betas'])})

def owner(name,c):
    mesh=c['topology']
    p,e=mesh['pp'],mesh['ep']
    guard(mesh['tp']==1 and p>0 and e>0 and c['layers']%p==c['experts']%e==0,'invalid checkpoint mesh')
    layer=re.match(r'layers\.(\d+)\.',name)
    stage=int(layer[1])//(c['layers']//p) if layer else (0 if name=='embed.weight' else p-1)
    expert=re.search(r'\.routed\.(\d+)\.',name)
    lane='shared' if not expert else 'ep%02d'%(int(expert[1])//(c['experts']//e))
    return f'pp{stage:02d}-{lane}.safetensors'

def origin(name,period):
    layer=re.match(r'layers\.(\d+)\.(.*)',name)
    if not layer:return name,False,False
    j,slot=divmod(int(layer[1]),period)
    fresh=bool(j%2)
    zero=fresh and name.endswith(('o_proj.weight','down_proj.weight','mlp.correction'))
    return f'layers.{(j//2)*period+slot}.{layer[2]}',fresh,zero

def catalog(c):
    with torch.device('meta'):
        model=HybridLM(c)
    result={}
    for typ,items in [('param',model.named_parameters()),('buffer',model.named_buffers())]:
        for name,t in items:
            guard(t.is_meta and t.dtype==torch.float32,'unexpected tensor storage')
            result[name]=(owner(name,c),typ,tuple(t.shape))
    return result

def mapping(before,after):
    fields=set(before)|set(after)
    guard(all(before.get(k)==after.get(k) for k in fields-{'layers','topology'}),'changed architecture')
    guard(before['layers']%before['period']==0 and after['layers']==before['layers']*2,'growth must double whole periods')
    a,b=catalog(before),catalog(after)
    routes={}
    inherited=set()
    for n,(target,typ,shape) in b.items():
        parent,new,clear=origin(n,after['period'])
        src,kind,dims=a[parent]
        guard((kind,dims)==(typ,shape),'shape or state mismatch')
        guard(new or parent not in inherited,'source used twice for old block')
        if not new:inherited.add(parent)
        routes[n]=(target,src,parent,new,clear)
    guard(inherited==set(a),'lost old state')
    return a,b,routes

def full_plan():
    cfg=load()
    guard(not cfg['hardware_acceptance'] and cfg['booked_multiplier']==1,'unexpected acceptance')
    out=[]
    for k in (2,4):
        late={**cfg['common'],**cfg['conditional'],'top_k':k}
        early={**late,'layers':24,'topology':dict(late['topology'],pp=4,replicas=16)}
        a,b,r=mapping(early,late)
        def total(cat):return sum(math.prod(d) for _,t,d in cat.values() if t=='param')
        guard(total(a)==count(early,True)['parameters'] and total(b)==count(late,True)['parameters'],'meta vs formula')
        def volume(cat,live):
            totals=defaultdict(int)
            for name,(key,kind,shape) in cat.items():
                elems=math.prod(shape)
                totals[key]+=elems*4
                if kind=='param' and live(name):totals[key]+=elems*8+4
            return totals
        old=volume(a,lambda n:True)
        cold=volume(b,lambda n:not r[n][3])
        warm=volume(b,lambda n:True)
        links=defaultdict(int)
        for key,source,_,_,_ in r.values():links[source+' -> '+key]+=1
        out.append(dict(k=k,early_params=total(a),late_params=total(b),old_files=len(old),new_files=len(cold),
            old_tensor_names=len(a),new_tensor_names=len(b),parent_edges=len(links),
            identity_zeros=sum(m[4] for m in r.values()),old_bytes=sum(old.values()),new_bytes=sum(cold.values()),
            all_moments_bytes=sum(warm.values()),lazy_omitted_bytes=sum(warm.values())-sum(cold.values()),
            max_target_payload=max(cold.values()),sha256_mapping=hashlib.sha256(
                json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
    return dict(scope='70B_meta_only',hardware_accepted=False,booked_multiplier=1.,profiles=out)

def files_for(cat,active):
    out=defaultdict(dict)
    for n,(path,kind,shape) in cat.items():
        out[path]['model.'+n]=shape
        if n in active:
            guard(kind=='param','buffer with moments')
            for q in ADAM:out[path][q+'.'+n]=() if q=='step' else shape
    return out

def validate(root,anchor):
    root=Path(root)
    guard(re.fullmatch('[a-f0-9]{64}',anchor) is not None,'missing independent manifest digest')
    guard((root/'COMMITTED').read_text().strip()==anchor==hashfile(root/'index.json'),'unsealed snapshot')
    idx=json.loads((root/'index.json').read_text())
    guard(idx['schema']=='hybrid-pp-ep/1' and idx['torch']==str(torch.__version__) and idx['optimizer']==HYPER,'format mismatch')
    guard(type(idx['step'])==int and idx['step']>0 and idx['step']==idx['cursor'],'not at clean update boundary')
    c=idx['config']
    guard(c['layers']<=12 and c['d']<=128 and c['experts']<=16 and c['vocab']<=2048,'reduced test only')
    cat=catalog(c)
    active=set(idx['active'])
    guard(sorted(active)==idx['active'] and active.issubset(cat),'bad optimizer names')
    expected=files_for(cat,active)
    expected['rng.safetensors']={'cpu':tuple(torch.get_rng_state().shape)}
    guard(set(idx['files'])==set(expected),'wrong shard ownership')
    for key,desired in expected.items():
        p=root/key
        guard(not p.is_symlink() and hashfile(p)==idx['files'][key],'shard checksum '+key)
        with safe_open(str(p),framework='pt',device='cpu') as src:
            guard(set(src.keys())==set(desired),'wrong tensor names')
            for n,shape in desired.items():
                sl=src.get_slice(n)
                guard(tuple(sl.get_shape())==shape and sl.get_dtype()==('U8' if key=='rng.safetensors' else 'F32'),'dtype/shape')
                if n.startswith('step.'):
                    value=src.get_tensor(n).item()
                    guard(0<value<=idx['step'] and value==int(value),'invalid Adam time')
    return idx

def commit(path,info,groups,reader,rng):
    path=Path(path)
    path.mkdir(exist_ok=False,parents=True)
    digests={}
    for key,names in [*groups.items(),('rng.safetensors',{'cpu':tuple(rng.shape)})]:
        tensors={'cpu':rng} if key=='rng.safetensors' else reader(names)
        guard(set(tensors)==set(names),'incomplete output set')
        for k,v in tensors.items():
            guard(v.device.type=='cpu' and tuple(v.shape)==names[k] and
                  v.dtype==(torch.uint8 if k=='cpu' else torch.float32),'bad output '+k)
            guard(torch.isfinite(v).all().item(),'nonfinite '+k)
        dest=path/key
        temp=path/(key+'.tmp')
        save_file(tensors,str(temp))
        with temp.open('rb') as f:os.fsync(f.fileno())
        os.replace(temp,dest)
        digests[key]=hashfile(dest)
        del tensors
    write(path/'index.json',dict(info,files=digests))
    digest=hashfile(path/'index.json')
    atomic(path/'COMMITTED',digest)
    validate(path,digest)
    return digest

def save_small(path,model,opt,step,data_sha):
    c=model.config
    guard(c['layers']<=12 and c['d']<=128 and c['experts']<=16 and c['vocab']<=2048,'reduced only')
    guard(all(p.grad is None for p in model.parameters()),'outstanding gradients')
    guard(len(opt.param_groups)==1 and isinstance(opt,torch.optim.AdamW),'one AdamW group expected')
    g=opt.param_groups[0]
    guard(all((list(g[k]) if k=='betas' else g[k])==v for k,v in HYPER.items()),'optimizer mismatch')
    guard({id(v) for v in g['params']}=={id(v) for v in model.parameters()},'unregistered tensor')
    active={n for n,v in model.named_parameters() if v in opt.state and len(opt.state[v])}
    params=dict(model.named_parameters())
    state=model.state_dict()
    def reader(keys):
        out={}
        for k in keys:
            tag,_,n=k.partition('.')
            out[k]=(state[n] if tag=='model' else opt.state[params[n]][tag]).detach().cpu().contiguous()
        return out
    idx=dict(schema='hybrid-pp-ep/1',step=step,cursor=step,config=c,torch=str(torch.__version__),
             optimizer=HYPER,active=sorted(active),dataset_sha256=data_sha)
    return commit(path,idx,files_for(catalog(c),active),reader,torch.get_rng_state())

def migrate(source,dest,anchor,after):
    source=Path(source)
    info=validate(source,anchor)
    guard(after['layers']<=12,'full sizes are metadata only')
    a,b,routes=mapping(info['config'],after)
    live=set(info['active'])
    active={k for k,(_,_,parent,new,_) in routes.items() if parent in live and not new}
    guard(len(active)==len(live),'lost optimizer state')
    def reader(keys):
        handles={}
        with ExitStack() as stack:
            data={}
            for name,shape in keys.items():
                tag,_,n=name.partition('.')
                _,part,parent,new,zero=routes[n]
                if zero:
                    guard(tag=='model','new optimizer should be lazy')
                    data[name]=torch.zeros(shape,dtype=torch.float32,device='cpu')
                    continue
                if part not in handles:
                    handles[part]=stack.enter_context(safe_open(str(source/part),framework='pt',device='cpu'))
                data[name]=handles[part].get_tensor(tag+'.'+parent).clone()
            return data
    with safe_open(str(source/'rng.safetensors'),framework='pt',device='cpu') as f:rng=f.get_tensor('cpu').clone()
    info.pop('files')
    info.update(config=after,source_index=anchor,active=sorted(active))
    return commit(dest,info,files_for(b,active),reader,rng)

@torch.no_grad()
def restore_small(path,anchor,data_sha,expected):
    path=Path(path)
    info=validate(path,anchor)
    guard(info['config']==expected and info['dataset_sha256']==data_sha,'wrong data or model')
    net=HybridLM(expected).float().cpu()
    opt=optimizer(net)
    params=dict(net.named_parameters())
    state=net.state_dict()
    for key in info['files']:
        with safe_open(str(path/key),framework='pt',device='cpu') as f:
            if key=='rng.safetensors':
                rng=f.get_tensor('cpu').clone()
                continue
            for name in f.keys():
                tag,_,n=name.partition('.')
                t=f.get_tensor(name)
                guard(torch.isfinite(t).all().item(),'nonfinite restore')
                if tag=='model':state[n].copy_(t)
                else:opt.state[params[n]][tag]=t.clone()
    torch.set_rng_state(rng)
    return net,opt,info['cursor']

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path)
    ap.add_argument('--anchor')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--config',type=Path)
    args=ap.parse_args()
    if any((args.source,args.anchor,args.out,args.config)):
        if not all((args.source,args.anchor,args.out,args.config)):ap.error('migration requires --source --anchor --out --config')
        print(migrate(args.source,args.out,args.anchor,json.loads(args.config.read_text())))
    else:
        print(json.dumps(full_plan(),indent=2))
