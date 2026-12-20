import ast, json, tempfile, shutil, hashlib, inspect
from pathlib import Path
from importlib import metadata
from safetensors.torch import save_file,load_file
from tokenizers import Tokenizer
from transformers import LlamaConfig,LlamaForCausalLM
from torch.distributed.fsdp import fully_shard
import torch, numpy as np
from model import LM
from train import event,Stream,setup
from ckpt import manifest,hashfile
from cm import Count3
from bridge import native_tensor

def main():
    c=json.loads(Path('cfg/cpu.json').read_text())
    dev,_,_=setup(c,'cpu',2)
    for pkg in ('torch','transformers','tokenizers','safetensors','psutil','numpy'):
        print(pkg,metadata.version(pkg))
    print('torch commit',torch.version.git_version,'cuda',torch.cuda.is_available())
    print('FSDP2 import',inspect.getsourcefile(inspect.unwrap(fully_shard)).split('site-packages/')[-1])
    print('source',inspect.getsourcefile(LlamaForCausalLM).split('site-packages/')[-1])
    print('config probe',LlamaConfig(hidden_size=128).hidden_size)
    for p in sorted(Path('.').glob('*.py')):
        tree=ast.parse(p.read_text(encoding='utf8'))
        assert not any(isinstance(n,ast.Pass) or isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and n.value.value is Ellipsis for n in ast.walk(tree))
    print('AST clean')
    a=LM(c).to(dev)
    b=LM({**c,'recompute':True,'ce_chunk':73}).to(dev)
    b.load_state_dict(a.state_dict())
    x=torch.randint(0,c['vocab'],(2,128),dtype=torch.long,device=dev)
    y=torch.roll(x,1,1)
    with torch.no_grad():
        q=x.clone()
        q[:,75:]=(q[:,75:]+21)%c['vocab']
        torch.testing.assert_close(a(x)[:,:75],a(q)[:,:75],atol=0,rtol=0)
        print('causal no future influence')
    L1,L2=a(x,y),b(x,y)
    L1.backward()
    L2.backward()
    torch.testing.assert_close(L1,L2,rtol=2e-6,atol=1e-6)
    err=max((u.grad-v.grad).abs().max().item() for u,v in zip(a.parameters(),b.parameters()))
    assert err<1e-5
    print('recompute chunk vs full',L1.item(),L2.item(),'max grad error',err)
    z=Stream(Path('data'),c)
    assert len({z.pos(t) for t in range(z.n)})==z.n
    print('permutation',z.n)
    tok=Tokenizer.from_file('data/tokenizer.json')
    assert tok.decode(tok.encode('中文😊').ids)=='中文😊'
    print('byte BPE',tok.get_vocab_size())
    s=dict(hist=[4.]*50,norms=[1.]*50,recent=[],scale=1.,cool=0)
    assert event(s,4.3,1.,c)=='update'
    assert event(s,9.,1.,c)=='skip'
    assert event(s,3.,float('nan'),c)=='skip'
    assert event(s,4.,300.,c)=='rollback'
    print('spike finite/outlier/grad_nan/overflow ok')
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)
        v=torch.arange(15,dtype=torch.float32).reshape(5,3)
        for r,part in enumerate(v.chunk(2,0)): save_file({'model.p':part},str(p/f'r{r:05}.safetensors'))
        m=native_tensor(p,dict(kind='fsdp2',world=2,catalog={'p':{'shape':[5,3]}}),'p')
        assert torch.equal(m,v)
        print('synthetic uneven shard merge',tuple(m.shape))
        idx=dict(schema=1,files={'r00000.safetensors':hashfile(p/'r00000.safetensors')})
        (p/'index.json').write_text(json.dumps(idx))
        (p/'COMMITTED').write_text(hashfile(p/'index.json'))
        manifest(p)
        with (p/'r00000.safetensors').open('ab') as f: f.write(b'!')
        try: manifest(p)
        except ValueError as e: assert 'checksum' in str(e)
        else: raise AssertionError('corruption accepted')
        print('corrupt shard rejected')
    ids=np.array([1,6,7,3,1,6,7,2,1,2,3])
    scores=[]
    for t in [ids,ids[4:]]:
        eng=Count3(t,8)
        scores.append(float(eng.score(np.array([[1,6]]),np.array([[6,7]]))[0,1]))
    assert scores[0]!=scores[1]
    print('synthetic count index rebuild',scores)
if __name__=='__main__': main()

