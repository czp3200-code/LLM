"""Exact Llama-family interchange. Native restart and HF weights-only initialization are separate."""
import argparse, json, os, shutil, hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer,AutoModelForCausalLM,LlamaConfig
from ckpt import manifest,local,save,hashfile,write,sync
from model import LM
from train import setup,build,Stream

def hfconfig(c):
    return LlamaConfig(vocab_size=c['vocab'],hidden_size=c['d'],num_hidden_layers=c['layers'],
        num_attention_heads=c['heads'],num_key_value_heads=c['kv'],intermediate_size=c['ff'],
        head_dim=c['d']//c['heads'],hidden_act='silu',rms_norm_eps=c['eps'],rope_theta=c['theta'],
        tie_word_embeddings=False,max_position_embeddings=c['seq'],attention_dropout=0.,
        pad_token_id=0,bos_token_id=1,eos_token_id=2,attention_bias=False,mlp_bias=False,
        use_cache=True,architectures=['LlamaForCausalLM'],torch_dtype='float32')
def portable_tokenizer(root):
    t=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    if [t.pad_token_id,t.bos_token_id,t.eos_token_id,t.unk_token_id]!=[0,1,2,3]: raise ValueError('special ids')
    return t
def native_tensor(root,idx,key):
    parts=idx['world'] if idx['kind']=='fsdp2' else 1
    vv=[]
    for r in range(parts):
        with safe_open(str(root/f'r{r:05}.safetensors'),framework='pt',device='cpu') as f:
            vv.append(f.get_tensor('model.'+key))                 # [rows_r,...]
    full=torch.cat(vv,0) if len(vv)>1 else vv[0]                  # [global_rows,...]
    if list(full.shape)!=idx['catalog'][key]['shape'] or full.dtype!=torch.float32: raise ValueError(key)
    return full
def export(root,out,data,limit):
    idx=manifest(root)
    c=idx['config']
    if idx['data']!=json.loads((data/'meta.json').read_text())['sha256']: raise ValueError('data mismatch')
    out.mkdir(parents=True,exist_ok=False)
    hfconfig(c).save_pretrained(out)
    for n in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json'):
        if hashfile(data/n)!=idx['data'][n]: raise ValueError(n)
        shutil.copyfile(data/n,out/n)
    if len(portable_tokenizer(out))!=c['vocab']: raise ValueError('vocab')
    chunks=[[]]
    total=size=0
    for key,v in idx['catalog'].items():
        nb=4
        for d in v['shape']: nb*=d
        if size+nb>limit and chunks[-1]:
            chunks.append([])
            size=0
        chunks[-1].append(key)
        size+=nb
        total+=nb
    mapping={}
    for j,keys in enumerate(chunks,1):
        name=f'model-{j:05d}-of-{len(chunks):05d}.safetensors'
        buf={k:native_tensor(root,idx,k) for k in keys}
        save_file(buf,str(out/name),metadata={'format':'pt'})
        mapping.update(dict.fromkeys(keys,name))
        del buf
    write(out/'model.safetensors.index.json',{'metadata':{'total_size':total},'weight_map':mapping})
    write(out/'SHA256.json',{p.name:hashfile(p) for p in out.iterdir() if p.is_file()})
    print('HF export',len(chunks),'shards',total,'bytes')
def weight_map(root):
    index=root/'model.safetensors.index.json'
    if index.is_file(): return json.loads(index.read_text())['weight_map']
    with safe_open(str(root/'model.safetensors'),framework='pt',device='cpu') as f:
        return dict.fromkeys(f.keys(),'model.safetensors')
def checkhf(root,c,data):
    if (root/'SHA256.json').exists():
        for n,h in json.loads((root/'SHA256.json').read_text()).items():
            if n!=Path(n).name or hashfile(root/n)!=h: raise ValueError(n)
    cfg=LlamaConfig.from_pretrained(root,local_files_only=True)
    ref=hfconfig(c)
    for k in ['model_type','hidden_act','hidden_size','head_dim','vocab_size','num_hidden_layers','num_attention_heads','num_key_value_heads','intermediate_size','rope_theta','rope_scaling','rms_norm_eps','attention_bias','mlp_bias','tie_word_embeddings','max_position_embeddings','pad_token_id','bos_token_id','eos_token_id']:
        if getattr(cfg,k)!=getattr(ref,k): raise ValueError('unsupported architecture '+k)
    if len(portable_tokenizer(root))!=c['vocab'] or hashfile(root/'tokenizer.json')!=hashfile(data/'tokenizer.json'):
        raise ValueError('different tokenizer')
    for n in ['special_tokens_map.json','tokenizer_config.json']:
        if hashfile(root/n)!=hashfile(data/n): raise ValueError(n)
@torch.no_grad()
def import_hf(root,out,data,c,device):
    dev,w,r=setup(c,device,2)
    checkhf(root,c,data)
    stream=Stream(data,c)
    model,net,kind,opt=build(c,dev,w)
    m=weight_map(root)
    if set(m)!=set(dict(model.named_parameters())): raise ValueError('keys')
    for k,p in model.named_parameters():
        if Path(m[k]).name!=m[k]: raise ValueError('nonlocal shard')
        with safe_open(str(root/m[k]),framework='pt',device='cpu') as f:
            t=f.get_slice(k)
            if tuple(t.get_shape())!=tuple(p.shape): raise ValueError(k)
            size=(p.shape[0]+w-1)//w if kind=='fsdp2' else p.shape[0]
            lo=r*size if kind=='fsdp2' else 0
            q=t[lo:lo+size]                                      # [local rows,...]
            if q.shape!=local(p).shape or q.dtype not in (torch.float32,torch.float16,torch.bfloat16): raise ValueError(k)
            local(p).copy_(q.float())
    s=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.,rollbacks=0)
    save(out,model,opt,c,s,r,w,kind,stream.sha)
    if r==0: print('native weights only',kind,w,'step',s['step'])
    if w>1: torch.distributed.destroy_process_group()
@torch.inference_mode()
def compare(native,hf,back,data):
    torch.set_num_threads(2)
    first=manifest(native)
    last=manifest(back)
    c=first['config']
    checkhf(hf,c,data)
    m=LM(c).eval()
    for k,p in m.named_parameters():
        src=native_tensor(native,first,k)
        if not torch.equal(src,native_tensor(back,last,k)): raise AssertionError(k)
        p.copy_(src)
    mod=AutoModelForCausalLM.from_pretrained(hf,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.float32,attn_implementation='eager',use_safetensors=True).eval()
    t=portable_tokenizer(hf)
    sample='词表 round trip 😀!\n'
    ids=t.encode(sample,add_special_tokens=False)
    assert t.decode(ids,clean_up_tokenization_spaces=False)==sample
    x=torch.tensor([[1,*ids,2]],dtype=torch.long,device='cpu')     # [1,T]
    f=m(x)
    g=mod(input_ids=x,use_cache=False).logits                    # [1,T,V]
    err=(f-g).abs().max().item()
    torch.testing.assert_close(f,g,rtol=1e-5,atol=1e-5)
    print(json.dumps(dict(keys=len(first['catalog']),shape=list(f.shape),max_abs=err,weights_equal=True,tokenizer=True)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['export','import','verify'])
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--hf',type=Path,required=True)
    p.add_argument('--back',type=Path)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--config',type=Path,default=Path('cfg/cpu.json'))
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--shard-mib',default=1024,type=int)
    a=p.parse_args()
    if a.op=='export': export(a.native,a.hf,a.data,a.shard_mib*2**20)
    if a.op=='import': import_hf(a.hf,a.native,a.data,json.loads(a.config.read_text()),a.device)
    if a.op=='verify':
        if not a.back: p.error('verify requires --back')
        compare(a.native,a.hf,a.back,a.data)

