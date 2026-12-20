"""Sealed weight-only trial. External books are opened after the validation stopping decision."""
import sys,os,json,argparse,subprocess,time,hashlib
from pathlib import Path
from cm_bare_cost import stats
from cm_review import require
from cm_bare_data import LOCK, C as BOOKS
from cm_direct import read,sha

FROZEN='cfg/cm-bare.json'
PANEL='3c8e3f554fa282c06cb8c754a55198dcd9960dc360c1d94c8f4b7893c398a8e3'
FILES=['cfg/cpu.json','cfg/cm-bare-books.json',FROZEN,'cfg/cm-cross.json','cfg/cm-depth.json','cm_bare.py',
       'cm_spectral.py','cm_bare_model.py','cm_bare_data.py','cm_bare_cost.py','cm_screen.py','cm_rotor.py',
       'evidence/prepare.log','evidence/cm-bare-panels.json','model.py','train.py','ckpt.py','cm_review.py','cm_direct.py']
def protocol():
    require(sha(FROZEN)=='ed38a02cc60ef16c631a7343eb9fef343ad3515c696355d4a25a09ede6698cc6','changed protocol')
    d=read(FROZEN)
    require(d['external_manifest']==PANEL and d['book_lock']==LOCK and d['no_lookup'] is True,'wrong evaluation contract')
    return d
def configured(arm,seed,device):
    from cm_screen import cfg
    from train import setup
    p=protocol()['arms'][arm]
    c=cfg(p[:9],seed,device)
    if c['kind']=='rotor':c.update(scale=p[11])
    dev,w,r=setup(c,device,protocol()['threads'])
    require(w==1 and r==0 and c['accum']==1 and c['micro']*c['seq']==2048,'single-device 2048 tokens')
    return c,dev,p[9],p[10]
def model(c,dev):
    from cm_bare_model import make
    from cm_rotor import RotaryShift
    net=RotaryShift(c) if c['kind']=='rotor' else make(c)
    return net.float().to(dev)
def read_panels(root):
    import numpy as np
    require(sha(root/'manifest.json')==PANEL,'external registry changed')
    for book,entry in read('evidence/cm-bare-panels.json')['books'].items():
        p=root/(book+'.bin')
        require(sha(p)==entry['sha256'],'external text drift')
        raw=np.fromfile(p,dtype='<u4').reshape(4,4097).astype(np.int64)    # [4,4097]
        yield book,raw
def test_scores(net,c,dev,panels,center):
    import torch
    from train import amp
    import numpy as np
    net.eval()
    def score(raw):
        x=torch.from_numpy(raw[:,:-1].copy()).reshape(-1,128).to(dev)
        y=torch.from_numpy(raw[:,1:].copy()).reshape(-1,128).to(dev)         # [128,128]
        pieces=[];hits=0
        with torch.inference_mode(),amp(c,dev):
            for bx,by in zip(x.split(16),y.split(16),strict=True):
                z=net(bx).float()                                             # [16,128,1024]
                hits+=int((z.argmax(-1)==by).sum())
                pieces.append(torch.nn.functional.cross_entropy(z.flatten(0,1),by.flatten(),reduction='none').double())
        losses=torch.cat(pieces).view(4,-1).mean(1)
        require(torch.isfinite(losses).all().item(),'bad score')
        return dict(nll=losses.tolist(),ppl=losses.mean().exp().item(),correct=hits,n=y.numel())
    return {'center':score(center),**{name:score(raw) for name,raw in read_panels(panels)}}
def decode(net,c,dev):
    import torch
    from train import amp
    net.eval()
    sample=[1]
    with torch.inference_mode(),amp(c,dev):
        for i in range(16):
            ids=torch.tensor([sample],dtype=torch.int64,device=dev)         # [1,T]
            sample.append(int(net(ids)[0,-1].float().argmax()))
    return hashlib.sha256(bytes(json.dumps(sample),'ascii')).hexdigest()
def run_one(a):
    import torch,numpy as np,platform,psutil
    from cm_screen import update,evaluate,dataset,optimizer
    from cm_spectral import Mixed
    from safetensors.torch import save_file
    q=protocol()
    c,dev,period,factor=configured(a.arm,a.seed,a.device)
    def sync():
        if a.device=='cuda':torch.cuda.synchronize(dev)
    if a.device=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    stream,devset=dataset(c,a.data,dev)
    net=model(c,dev)
    params=sum(v.numel() for v in net.parameters())
    require(params==stats(c,period,1)['params'],'miscounted model')
    opt=Mixed(net,c,period,factor) if period else optimizer(net,c)
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    start=time.perf_counter()
    history=[];train_loss=[];hits=0
    for i in range(1,q['cap']+1):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        train_loss.append(loss)
        if i%q['interval']:continue
        score=evaluate(net,devset,c,dev)
        sync()
        history.append(dict(step=i,ppl=score,loss=loss,grad=grad,elapsed=time.perf_counter()-start))
        hits=hits+1 if max(score)<=q['stops'][a.arm] else 0
        if hits==q['consecutive']:break
    # No training data, teacher, or fitted transform is serialized. Decode and score only after stopping.
    path=a.out/f'{a.seed}-{a.arm}.safetensors'
    save_file(net.state_dict(),str(path))
    mid=stream.valid[20480:20480+16385].astype(np.int64)[None,:]           # [1,16385]
    scores=test_scores(net,c,dev,a.panels,mid)
    t=time.perf_counter()
    decoded=decode(net,c,dev)
    sync()
    result=dict(seed=a.seed,arm=a.arm,config=c,optimizer_period=period,factor=factor,
        elapsed_decode=time.perf_counter()-t,decoded_sha256=decoded,history=history,training_losses=train_loss,
        step=i,confirmed=hits==q['consecutive'],work=stats(c,period,i),scores=scores,train_sha=stream.sha,
        weights_sha256=sha(path),weight_bytes=path.stat().st_size,format='safetensors/FP32',external_index_bytes=0,
        device=torch.cuda.get_device_name(dev) if a.device=='cuda' else 'cpu',torch=str(torch.__version__),
        machine=platform.machine(),os=platform.system(),threads=torch.get_num_threads(),cuda=torch.version.cuda,
        rss_at_end=psutil.Process().memory_info().rss,
        gpu_peak=torch.cuda.max_memory_allocated(dev) if a.device=='cuda' else None,
        gpu_reserved=torch.cuda.max_memory_reserved(dev) if a.device=='cuda' else None,
        hashes={f:sha(f) for f in FILES})
    print(json.dumps(result,allow_nan=False))
def rescore(a):
    """Fresh process. Only needs final weights, configuration and evaluation IDs. No train.bin opened."""
    import torch,numpy as np
    from safetensors.torch import load_file
    q=protocol()
    root=a.data/'valid.bin'
    require(sha(root)==read('evidence/prepare.log')['sha256']['valid.bin'],'wrong validation')
    mid=np.fromfile(root,'<u4')[20480:20480+16385].astype(np.int64)[None,:]
    logs=[]
    for s in q['seeds']:
        for arm in q['arms']:
            p=a.out/f'{s}-{arm}.safetensors'
            rec=read(p.with_suffix('.json'))
            require(sha(p)==rec['weights_sha256'],'weight corruption')
            c,dev,_,_=configured(arm,s,a.device)
            require(rec['config']==c and all(sha(f)==rec['hashes'][f] for f in FILES),'configuration drift')
            state=load_file(str(p))
            net=model(c,dev)
            require(all(x.is_floating_point() and x.dtype==torch.float32 for x in state.values()),'wrong dtype')
            require(set(state)==set(dict(net.named_parameters())),'extra inference state')
            net.load_state_dict(state,strict=True)
            observed=test_scores(net,c,dev,a.panels,mid)
            require(observed==rec['scores'] and decode(net,c,dev)==rec['decoded_sha256'],'saved weights do not reproduce scores')
            logs.append(dict(seed=s,arm=arm,sha=rec['weights_sha256'],scores_sha=hashlib.sha256(
              json.dumps(observed,sort_keys=True).encode()).hexdigest(),tensor_count=len(state),decoded=rec['decoded_sha256']))
    print(json.dumps(dict(records=logs,all_exact=True),indent=2))
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--panels',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--rescore',action='store_true')
    cli.add_argument('--arm')
    cli.add_argument('--seed',type=int)
    a=cli.parse_args()
    q=protocol()
    if a.rescore:
        rescore(a)
        return
    if a.arm:
        require(a.seed in q['seeds'] and a.arm in q['arms'],'unregistered experiment')
        run_one(a)
        return
    require(sha(a.panels/'manifest.json')==PANEL,'input panels')
    a.out.mkdir(parents=True,exist_ok=False)
    for seed,arms in zip(q['seeds'],q['order'],strict=True):
        for arm in arms:
            cmd=[sys.executable,__file__,'--out',str(a.out),'--panels',str(a.panels),'--data',str(a.data),
                 '--device',a.device,'--arm',arm,'--seed',str(seed)]
            env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS=str(q['threads']),
                     MKL_NUM_THREADS=str(q['threads']),PYTHONHASHSEED=str(seed))
            t=time.perf_counter_ns()
            raw=subprocess.check_output(cmd,env=env)
            end=time.perf_counter_ns()
            rec=json.loads(raw)
            rec.update(start_ns=t,end_ns=end,wall_s=(end-t)/1e9)
            with (a.out/f'{seed}-{arm}.json').open('x') as dest:
                json.dump(rec,dest,allow_nan=False)
            print(seed,arm,'confirmed',rec['confirmed'],'step',rec['step'],'seconds',round(rec['wall_s'],3),flush=True)
if __name__=='__main__':main()
