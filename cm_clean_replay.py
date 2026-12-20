"""Rebuild the evaluation in a new Python interpreter without the training files or inference memories."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
def hashfile(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def check(q,msg):
    if not q:raise ValueError(msg)

def evaluate_only():
    # This branch only imports the architecture and mathematical prerequisites, never the training code.
    from model import LM
    import torch,numpy as np
    from safetensors.torch import load_file
    md=read('jobs.json')
    torch.set_num_threads(md['threads'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    dev=torch.device(md['device'])
    if dev.type=='cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    panels={'center':np.fromfile('valid.bin','<u4')[20480:20480+16385].astype(np.int64)[None,:]}
    for k in md['books']:panels[k]=np.fromfile(k+'.bin','<u4').astype(np.int64).reshape(4,4097)
    records=[]
    for j in md['jobs']:
        state=load_file(j['weights'])
        net=LM(j['cfg']).to(dtype=torch.float32,device=dev).eval()
        params=dict(net.named_parameters())
        check(set(params)==set(state) and all(x.dtype==torch.float32 for x in state.values()),'unexpected serialized state')
        net.load_state_dict(state,strict=True)
        result={}
        with torch.inference_mode(),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda',cache_enabled=False):
            for name,arr in panels.items():
                a=torch.tensor(arr[:,:-1].copy(),device=dev).reshape(-1,128)  # [128,128]
                b=torch.tensor(arr[:,1:].copy(),device=dev).reshape(-1,128)
                hits=0;terms=[]
                for start in range(0,len(a),16):
                    labels=b[start:start+16]                                  # [16,128]
                    scores=net(a[start:start+16]).float()                     # [16,128,V]
                    hits+=(scores.argmax(-1)==labels).sum().item()
                    terms.append(torch.nn.functional.cross_entropy(scores.flatten(0,1),labels.flatten(),reduction='none').double())
                windows=torch.cat(terms).reshape(4,-1).mean(1)
                result[name]=dict(nll=windows.tolist(),ppl=windows.mean().exp().item(),n=b.numel(),correct=hits)
            sample=[1]
            for _ in range(16):
                x=torch.tensor([sample],device=dev,dtype=torch.long)
                sample.append(int(net(x)[0,-1].float().argmax()))
        records.append(dict(seed=j['seed'],arm=j['arm'],sha=hashfile(j['weights']),
            scores_sha=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest(),
            tensor_count=len(state),decoded=hashlib.sha256(json.dumps(sample).encode('ascii')).hexdigest()))
    print(json.dumps(records,allow_nan=False))

def run(folder,data,panels,device):
    from cm_bare import PANEL,protocol,BOOKS
    p=protocol()
    books=[k['book'] for k in BOOKS['inputs']]
    check(hashfile(panels/'manifest.json')==PANEL,'test corpus changed')
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        for name in ('model.py','cm_clean_replay.py'):shutil.copyfile(name,d/name)
        for name in books:
            path=panels/(name+'.bin')
            check(hashfile(path)==read(panels/'manifest.json')['books'][name]['sha256'],'panel mismatch')
            shutil.copyfile(path,d/path.name)
        check(hashfile(data/'valid.bin')==read('evidence/prepare.log')['sha256']['valid.bin'],'invalid validation data')
        shutil.copyfile(data/'valid.bin',d/'valid.bin')
        jobs=[]
        for seed in p['seeds']:
            for arm,preset in p['arms'].items():
                tag=f'{seed}-{arm}.safetensors'
                shutil.copyfile(folder/tag,d/tag)
                _,width,layers,ff=preset[:4]
                config=dict(d=width,layers=layers,ff=ff,heads=4,kv=2,vocab=1024,eps=1e-5,theta=10000.,
                            recompute=False,ce_chunk=0)
                jobs.append(dict(cfg=config,seed=seed,arm=arm,weights=tag))
        (d/'jobs.json').write_text(json.dumps(dict(threads=p['threads'],books=books,jobs=jobs,device=device)))
        inventory=sorted(x.name for x in d.iterdir())
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                 PYTHONPATH='',PYTHONHASHSEED='0')
        raw=subprocess.check_output([sys.executable,'-B','cm_clean_replay.py','--child'],cwd=d,env=env)
        actual=json.loads(raw)
        check(len(actual)==len(jobs),'partial replay')
        for rec,j in zip(actual,jobs,strict=True):
            parent=read(folder/(j['weights'][:-12]+'.json'))
            check((rec['seed'],rec['arm'],rec['sha'],rec['decoded'])==
                  (parent['seed'],parent['arm'],parent['weights_sha256'],parent['decoded_sha256']),'id or decode drift')
            check(rec['scores_sha']==hashlib.sha256(json.dumps(parent['scores'],sort_keys=True).encode()).hexdigest(),'score drift')
        return dict(records=actual,all_exact=True,files=inventory,program=hashfile(__file__),architecture=hashfile('model.py'),
                    scope='fresh cwd, no training IDs or retrieval table supplied; not an OS sandbox')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--child',action='store_true')
    cli.add_argument('--folder',type=Path)
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--panels',type=Path)
    cli.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    cli.add_argument('--proof',type=Path)
    a=cli.parse_args()
    if a.child:evaluate_only()
    else:
        if not (a.folder and a.panels and a.proof):cli.error('folder, panels and proof required')
        proof=run(a.folder,a.data,a.panels,a.device)
        with a.proof.open('x') as f:json.dump(proof,f,indent=2,allow_nan=False)
        print('exact weight-only replays',len(proof['records']))
