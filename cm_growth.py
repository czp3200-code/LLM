"""Single-rank staggered depth growth for the existing native checkpoint format.
A doubled model interleaves identity-initialized residual blocks. No data/RNG reset.
"""
import argparse,json,math,os,re
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from ckpt import manifest,hashfile,write,atomic
from cm import estimate
from model import LM

def plan(full):
    if full['layers']%2 or full['layers']<2:raise ValueError('require even final depth')
    if full['world']!=1:raise ValueError('native lifting is single-rank only')
    if full['steps']!=math.ceil(full['budget']/(full['seq']*full['micro']*full['accum'])):raise ValueError('schedule mismatch')
    cut=full['steps']//2
    if not full['warm']<cut<full['steps']:raise ValueError('transition must follow warmup')
    shallow={**full,'layers':full['layers']//2}
    full_f=estimate(full)*full['steps']
    spent=estimate(shallow)*cut+estimate(full)*(full['steps']-cut)
    return shallow,dict(transition=cut,final=full['steps'],matrix_work_fraction=spent/full_f,
                        proxy_ratio=full_f/spent,quality_measured=False)
def shapes(c):
    with torch.device('meta'):return {k:list(t.shape) for k,t in LM(c).named_parameters()}
def transfer(name):
    """For destination layer 2i and 2i+1 use source i. Odd blocks start as identity."""
    m=re.fullmatch(r'model\.layers\.(\d+)\.(.+)',name)
    if not m:return name,False,False
    i=int(m[1])
    fresh=i%2==1
    zero=fresh and m[2] in ('self_attn.o_proj.weight','mlp.down_proj.weight')
    return f'model.layers.{i//2}.{m[2]}',fresh,zero

def lift(src,dst,full):
    src,dst=Path(src),Path(dst)
    shallow,info=plan(full)
    old=manifest(src,True)
    s=old['state']
    if old['kind']!='single' or old['world']!=1 or old['config']!=shallow or old['torch']!=str(torch.__version__):
        raise ValueError('incompatible origin')
    if s['step']!=info['transition'] or s['cool'] or any(s['recent']) or s['cursor']!=s['step'] or s['rollbacks']:
        raise ValueError('unclean or misaligned growth point')
    raw=load_file(str(src/'r00000.safetensors'),device='cpu')
    expected=shapes(shallow)
    if set(old['catalog'])!=set(expected):raise ValueError('unexpected model keys')
    allowed={a+n for n in expected for a in ['model.','adam.step.','adam.exp_avg.','adam.exp_avg_sq.']}
    allowed.add('cpu_rng')
    if 'cuda_rng' in raw:allowed.add('cuda_rng')
    if set(raw)!=allowed:raise ValueError('incomplete or unknown state')
    for n,shape in expected.items():
        for key in ('model.','adam.exp_avg.','adam.exp_avg_sq.'):
            x=raw[key+n]
            if list(x.shape)!=shape or x.dtype!=torch.float32:raise ValueError('invalid tensor '+n)
        if raw['adam.step.'+n].numel()!=1 or raw['adam.step.'+n].item()!=s['step']:raise ValueError('moment step')
    out={k:v for k,v in raw.items() if k in ('cpu_rng','cuda_rng')}
    catalog={}
    for n,shape in shapes(full).items():
        source,fresh,zero=transfer(n)
        v=raw['model.'+source]                                     # [out,in] or [D]
        if list(v.shape)!=shape:raise ValueError('shape '+n)
        out['model.'+n]=torch.zeros_like(v) if zero else v.clone() if fresh else v
        catalog[n]=dict(shape=shape,dtype='torch.float32')
        for prefix in ('adam.exp_avg.','adam.exp_avg_sq.','adam.step.'):
            z=raw[prefix+source]
            out[prefix+n]=torch.zeros_like(z) if fresh else z       # new matrices get fresh Adam clocks
    dst.mkdir(exist_ok=False,parents=True)
    f=dst/'r00000.safetensors'
    save_file(out,str(f)+'.tmp',metadata={'format':'pt'})
    os.replace(str(f)+'.tmp',f)
    meta=json.loads((src/'r00000.json').read_text())
    meta['hash']=hashfile(f)
    write(dst/'r00000.json',meta)
    idx={**old,'catalog':catalog,'config':full,'files':{f.name:meta['hash'],'r00000.json':hashfile(dst/'r00000.json')},
         'growth':{**info,'source_index_sha256':hashfile(src/'index.json'),'mode':'interleave_zero_output'}}
    write(dst/'index.json',idx)
    atomic(dst/'COMMITTED',hashfile(dst/'index.json'))
    manifest(dst,True)
    return idx['growth']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','lift'])
    p.add_argument('--full',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--src',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    c=json.loads(a.full.read_text())
    if a.action=='plan':
        shallow,report=plan(c)
        a.out.mkdir(exist_ok=False,parents=True)
        write(a.out/'shallow.json',shallow)
        write(a.out/'plan.json',report)
    else:
        if not a.src:p.error('lift requires --src')
        report=lift(a.src,a.out,c)
    print(json.dumps(report,indent=2))

