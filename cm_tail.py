"""Sealed follow-up: spend part of the apparent work advantage on more tokens. Same EMA on all arms."""
from pathlib import Path
import sys,os,subprocess,shutil,concurrent.futures,json,time,argparse,tempfile,hashlib
from cm_bare import configured,protocol,model,FILES,PANEL,sha,read,require
from cm_bare_cost import stats
from cm_tail_data import C as TEST

Q=read('cfg/cm-tail.json')
require(sha('cfg/cm-tail.json')=='e996d08c28b664cbbcc63f3a6cb18d3812431a3014c77fffaff893f0d8ac0c90','invalid follow-up contract')
SOURCES=FILES+['cfg/cm-tail.json','cfg/cm-tail-books.json','cm_tail.py','cm_tail_data.py',
             'evidence/cm-tail-panels.json','cm_clean_replay.py','cm_tail_score.py']

def average_work(c,period,n):
    w=stats(c,period,n)
    # One multiply, subtract and add per element for in-place linear interpolation.
    w['ema_ops']=3*w['params']*n
    w['proxy']=w['combined_matmul']+w['ema_ops']
    return w

def train(a):
    import torch
    from cm_screen import dataset,update,evaluate,optimizer
    from cm_spectral import Mixed
    from safetensors.torch import save_file
    spec=protocol()
    c,dev,period,factor=configured(a.arm,a.seed,'cpu')
    stream,ends=dataset(c,a.data,dev)
    require(stream.n*c['seq']>=2048*Q['lean_steps'],'short train stream')
    net=model(c,dev)
    opt=Mixed(net,c,period,factor) if period else optimizer(net,c)
    ema={k:p.detach().clone() for k,p in net.named_parameters()}       # each [out,in] or [d], FP32
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    history=[];losses=[];hits=0
    stop=Q['lean_steps'] if a.arm=='lean' else spec['cap']
    for i in range(1,stop+1):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        losses.append(loss)
        with torch.no_grad():
            for name,p in net.named_parameters():
                ema[name].lerp_(p,1-Q['keep'])                         # identical shape, no effect on optimizer
        if i%spec['interval']:continue
        ppl=evaluate(net,ends,c,dev)                                    # two validation windows
        history.append(dict(step=i,ppl=ppl,loss=loss,grad=grad))
        hits=hits+1 if max(ppl)<=Q['target'] else 0
        if a.arm!='lean' and hits==Q['consecutive']:break
    raw=net.state_dict()
    files={}
    for label,weights in [('raw',raw),('ema',ema)]:
        dest=a.out/f'{a.seed}-{a.arm}-{label}.safetensors'
        require(not dest.exists(),'existing checkpoint')
        save_file(weights,str(dest))
        files[label]=sha(dest)
    net.load_state_dict(ema,strict=True)
    val=evaluate(net,ends,c,dev)
    print(json.dumps(dict(config=c,arm=a.arm,seed=a.seed,step=i,history=history,losses=losses,
        source={p:sha(p) for p in SOURCES},train_sha=stream.sha,files=files,ema_val=val,
        torch=str(torch.__version__),threads=torch.get_num_threads(),device=str(dev),
        work=average_work(c,period,i)),allow_nan=False))

def tags():
    return [(s,arm,v) for s in Q['seeds'] for arm in Q['order'][0] for v in ['raw','ema']]

def score(a):
    require(sha(a.data/'valid.bin')==read('evidence/prepare.log')['sha256']['valid.bin'],'validation mismatch')
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        for p in ['cm_clean_replay.py','model.py']:shutil.copyfile(p,root/p)
        shutil.copyfile(a.data/'valid.bin',root/'valid.bin')
        books=[];jobs=[]
        for d,anchor in [(a.old,PANEL),(a.new,Q['panel'])]:
            require(sha(d/'manifest.json')==anchor,'panel drift')
            for k,item in read(d/'manifest.json')['books'].items():
                require(k not in books and sha(d/(k+'.bin'))==item['sha256'],'book mismatch')
                books.append(k)
                shutil.copyfile(d/(k+'.bin'),root/(k+'.bin'))
        for seed,arm,ver in tags():
            file=f'{seed}-{arm}-{ver}.safetensors'
            group=read(a.out/f'{seed}-{arm}.json')
            require(sha(a.out/file)==group['files'][ver],'corrupt weights')
            cfg={k:group['config'][k] for k in ['d','layers','ff','heads','kv','vocab','eps','theta','recompute','ce_chunk']}
            jobs.append(dict(cfg=cfg,seed=seed,arm=arm+'-'+ver,weights=file))
            shutil.copyfile(a.out/file,root/file)
        (root/'jobs.json').write_text(json.dumps(dict(threads=2,books=books,jobs=jobs,device='cpu')))
        shutil.copyfile('cm_tail_score.py',root/'cm_tail_score.py')
        inputs=sorted(p.name for p in root.iterdir())
        env=dict(os.environ,PYTHONPATH='',PYTHONHASHSEED='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        def child(cmd):
            return json.loads(subprocess.check_output([sys.executable,'-B',*cmd],cwd=root,env=env))
        scores=child(['cm_tail_score.py'])
        proof=child(['cm_clean_replay.py','--child'])
        require(len(proof)==len(scores)==len(jobs),'score count drift')
        for r,metrics in zip(proof,scores,strict=True):
            require(hashlib.sha256(json.dumps(metrics,sort_keys=True).encode()).hexdigest()==r['scores_sha'],'digest drift')
            r['scores']=metrics
        with (a.out/'replay.json').open('x') as fp:
            json.dump(dict(records=proof,inventory=inputs,books=books,source=sha(__file__)),fp,allow_nan=False)
        print('two weight-only evaluations matched',len(proof),flush=True)

def batch(a):
    a.out.mkdir(parents=True,exist_ok=False)
    def worker(seed,arm):
        env=dict(os.environ,PYTHONHASHSEED=str(seed),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        t=time.perf_counter_ns()
        result=subprocess.check_output([sys.executable,'cm_tail.py','worker','--out',str(a.out),
                   '--data',str(a.data),'--seed',str(seed),'--arm',arm],env=env)
        end=time.perf_counter_ns()
        r=json.loads(result)
        r.update(start_ns=t,end_ns=end,wall_s=(end-t)/1e9)
        with (a.out/f'{seed}-{arm}.json').open('x') as fp:json.dump(r,fp,allow_nan=False)
        print(seed,arm,r['step'],round(r['wall_s'],3),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for row in Q['order']:
            work=[pool.submit(worker,s,k) for s,k in zip(Q['seeds'],row,strict=True)]
            for task in work:task.result()
    score(a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['run','worker','score'])
    for n in ['out','data','new','old']:p.add_argument('--'+n,type=Path,required=n in ['data','out'])
    p.add_argument('--seed',type=int,choices=Q['seeds'])
    p.add_argument('--arm',choices=Q['order'][0])
    a=p.parse_args()
    if a.op!='worker' and not (a.new and a.old):p.error('provide both panel folders')
    dict(run=batch,worker=train,score=score)[a.op](a)
