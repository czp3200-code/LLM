"""Checkpoint equivalence for both matched-rate arms; synthetic inputs, no performance claims."""
import argparse,json,os,sys,tempfile,subprocess,hashlib
from pathlib import Path
from cm_pair_train import profile,make_opt,contract,snapshot,restore,source
from cm_review import require
from cm_direct import sha,read
DATA={'generator':'torch.randint','seed':'7350','fixture':'3x128 uniform, vocabulary 1024'}
def test_worker(work,role,mode):
    from types import SimpleNamespace
    from model import LM
    from train import setup,schedule,event
    import torch
    c=profile('fixture','cpu')
    dev,_,_=setup(c,'cpu',1)
    n=LM(c).float().to(dev)
    opt=make_opt(n,c,role)
    h=contract(c,role,'cpu',SimpleNamespace(sha=DATA))
    s=dict(step=0,cursor=0,hist=[],norms=[],recent=[],cool=0,scale=1.)
    destination=work/(role+'-'+mode)
    destination.mkdir()
    anchorfile=work/(role+'-anchor')
    if mode=='resume':s=restore(work/(role+'-ref')/'step-0000004',anchorfile.read_text(),n,opt,h)
    samples=[]
    while s['step']<8:
        j=s['step']+1
        for group in opt.param_groups:group['lr']=schedule(c,j)*group['mult']
        opt.zero_grad(set_to_none=True)
        x=torch.randint(c['vocab'],(3,129),device=dev,dtype=torch.int64)
        loss=n(x[:,:-1],x[:,1:])
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(n.parameters(),1.,foreach=False))
        require(event(s,loss.item(),grad,c)=='update','bad step')
        opt.step()
        opt.zero_grad(set_to_none=True)
        s.update(step=j,cursor=j)
        samples.append(dict(step=j,lr=[g['lr'] for g in opt.param_groups],loss=loss.item(),grad=grad,
                         ids=hashlib.sha256(x.numpy().tobytes()).hexdigest()))
        if j in (4,8):
            a=snapshot(destination,n,opt,h,s)
            if j==4:anchorfile.write_text(a)
    (destination/'trace.json').write_text(json.dumps(samples))
    if mode=='resume':
        root=work/(role+'-ref')/'step-0000004'
        wrong='adam' if role=='muon' else 'muon'
        rejected=[]
        def expect(tag,digest,job):
            try:restore(root,digest,n,opt,job)
            except ValueError:rejected.append(tag)
            else:raise ValueError('false accept '+tag)
        key=anchorfile.read_text()
        expect('wrong optimizer',key,{**h,'role':wrong})
        expect('wrong anchor','0'*64,h)
        expect('wrong data',key,{**h,'data':{}})
        f=root/'p0001.safetensors'
        data=f.read_bytes()
        f.write_bytes(data[:-1]+bytes([data[-1]^1]))
        expect('corrupt shard',key,h)
        f.write_bytes(data)
        (destination/'reject.json').write_text(json.dumps(rejected))
def main():
    import torch
    from safetensors.torch import load_file
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        report={}
        for role in ('adam','muon'):
            for mode in ('ref','resume'):
                subprocess.run([sys.executable,__file__,'--role',role,'--mode',mode,'--dir',td],check=True)
            a,b=[root/(role+'-'+x) for x in ['ref','resume']]
            x,y=read(a/'trace.json')[4:],read(b/'trace.json')
            require(x==y,'restart changed data, LR, loss or norm')
            aa,bb=[p/'step-0000008' for p in (a,b)]
            m,v=read(aa/'index.json'),read(bb/'index.json')
            require(m['state']==v['state'] and m['job']==v['job'] and set(m['files'])==set(v['files']),'state')
            total=0
            for key in m['files']:
                x0,x1=[load_file(str(p/key)) for p in (aa,bb)]
                require(set(x0)==set(x1) and all(torch.equal(u,x1[n]) for n,u in x0.items()),'state tensor changed')
                total+=len(x0)
            report[role]=dict(reference=x,resumed=y,tensors=total,rejected=read(b/'reject.json'))
        require(report['adam']['resumed'][0]['lr']==report['muon']['resumed'][0]['lr'],'rate mismatch')
        print('PAIR_EVIDENCE_BEGIN')
        print(json.dumps(dict(scope='synthetic CPU only',results=report,source=source(),test=sha(__file__),
                    hardware_1b=False,booked_multiplier=1.,torch=str(torch.__version__)),indent=2))
        print('PAIR_EVIDENCE_END')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--role')
    a.add_argument('--mode')
    a.add_argument('--dir',type=Path)
    q=a.parse_args()
    if q.mode:test_worker(q.dir,q.role,q.mode)
    else:main()
