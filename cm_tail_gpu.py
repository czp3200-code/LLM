"""Serial RTX 3090 training. Independent deployed weights are scored on CPU, separately from GPU training time."""
import sys,os,time,subprocess,tempfile,json,argparse,zipfile,hashlib
from pathlib import Path
from types import SimpleNamespace
from cm_tail import Q,SOURCES,sha,protocol,model,configured,average_work,score,require
from cm_tail_audit import ordering,parse,load,compare
from cm_machine import require_3090
GPU_SOURCES=['cm_tail_gpu.py','cm_tail_audit.py','cm_machine.py','cm_bare_prepare.py']

def train(a):
    import torch
    from cm_screen import dataset,update,evaluate,optimizer
    from cm_spectral import Mixed
    from safetensors.torch import save_file
    spec=protocol()
    c,dev,period,factor=configured(a.arm,a.seed,'cuda')
    torch.cuda.reset_peak_memory_stats(dev)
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
        source={p:sha(p) for p in SOURCES+GPU_SOURCES},train_sha=stream.sha,files=files,ema_val=val,
        torch=str(torch.__version__),threads=torch.get_num_threads(),device=str(dev),
        card=torch.cuda.get_device_name(dev),cuda=torch.version.cuda,peak=torch.cuda.max_memory_allocated(dev),
        reserved=torch.cuda.max_memory_reserved(dev),work=average_work(c,period,i)),allow_nan=False))

def names():
    return {f'{s}-{a}.json' for s,a in ordering()}|{'replay.json'}

def evaluate(log,host,weights=False):
    data=load(log,weights,serial_host=host)
    rows={}
    for v in ('ema','raw'):
        for control in ('adam','full'):
            result=compare(data,control,v)
            for p in result['pairs']:
                x,y=p.pop('seconds_concurrent')
                p.update(child_seconds=[x,y],child_ratio=x/y)
            rows[f'{v}_vs_{control}']=result
    return dict(comparisons=rows,peak=max(r['peak'] for r in data.values()),
        reserved=max(r['reserved'] for r in data.values()),booked_multiplier=1.,
        scope='Serial GPU training children incl. validation and saving. Separate CPU FP32 score, no deployment or wall credit.')

def pack(root,host):
    log=root/'records'
    contents={p:(log/p).read_bytes() for p in names()}
    contents['prep.json']=(root/'fresh'/'cost.json').read_bytes()
    index=dict(hardware=host,source=sha(__file__),checks={k:hashlib.sha256(v).hexdigest() for k,v in contents.items()})
    dest=root/'tail-3090.zip'
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in contents.items():z.writestr(k,v)
        z.writestr('index.json',json.dumps(index,allow_nan=False))
    return dest

def verify(path):
    allowed=names()|{'prep.json','index.json'}
    require(path.stat().st_size<=5*1024**2,'oversize archive')
    with tempfile.TemporaryDirectory() as temp,zipfile.ZipFile(path) as z:
        root=Path(temp);log=root/'records';log.mkdir()
        require(len(z.namelist())==len(allowed) and set(z.namelist())==allowed and
                all(0<r.file_size<500000 and not (r.flag_bits&1) for r in z.infolist()),'invalid inventory')
        index=root/'index.json';index.write_bytes(z.read('index.json'))
        doc=parse(index)
        require(doc['source']==sha(__file__) and set(doc['checks'])==allowed-{'index.json'},'bad index')
        host=doc['hardware']
        require_3090(host)
        for name,h in doc['checks'].items():
            f=(log if name in names() else root)/name
            f.write_bytes(z.read(name))
            require(h==sha(f),'checksum mismatch')
        from cm_bare_audit import common_cost
        common_cost(root/'prep.json')
        return evaluate(log,host)

def run(a):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',WORLD_SIZE='1',RANK='0',
             LOCAL_RANK='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    def call(*args):subprocess.run([sys.executable,*map(str,args)],env=env,check=True)
    host=json.loads(subprocess.check_output([sys.executable,'cm_machine.py','probe'],env=env))
    require_3090(host)
    root=a.out;root.mkdir(exist_ok=False,parents=True)
    log=root/'records';log.mkdir()
    fresh=root/'fresh'
    call('cm_bare_prepare.py','--raw',a.raw,'--out',fresh,*(['--download'] if a.download else []))
    if not a.download:
        from cm_tail_data import C
        require(all((a.raw/(x['book']+'.txt')).is_file() for x in C['inputs']),'missing six extra books')
    call('cm_tail_data.py','--raw',a.raw,'--data',fresh/'data','--out',fresh/'extra')
    for seed,arm in ordering():
        cmd=[sys.executable,'cm_tail_gpu.py','worker','--seed',str(seed),'--arm',arm,
             '--out',str(log),'--data',str(fresh/'data')]
        env['PYTHONHASHSEED']=str(seed)
        start=time.perf_counter_ns()
        output=subprocess.check_output(cmd,env=env)
        end=time.perf_counter_ns()
        r=json.loads(output)
        r.update(start_ns=start,end_ns=end,wall_s=(end-start)/1e9)
        with (log/f'{seed}-{arm}.json').open('x') as fp:json.dump(r,fp,allow_nan=False)
        print(seed,arm,r['step'],r['wall_s'],r['peak'],flush=True)
    score(SimpleNamespace(out=log,data=fresh/'data',old=fresh/'panels',new=fresh/'extra'))
    checked=evaluate(log,host,weights=True)
    file=pack(root,host)
    require(checked==verify(file),'zip mismatch')
    (root/'verdict.json').write_text(json.dumps(checked,allow_nan=False,indent=2))
    print('local archive SHA256',sha(file))
    return checked

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=['run','verify','worker'])
    cli.add_argument('--out',type=Path)
    cli.add_argument('--raw',type=Path,default=Path('raw'))
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--archive',type=Path)
    cli.add_argument('--seed',type=int,choices=Q['seeds'])
    cli.add_argument('--arm',choices=Q['order'][0])
    cli.add_argument('--data',type=Path)
    opt=cli.parse_args()
    if opt.command=='worker':
        from cm_machine import hardware
        require_3090(hardware())
        train(opt)
    else:
        if opt.command=='run' and not opt.out:cli.error('fresh --out required')
        if opt.command=='verify' and not opt.archive:cli.error('--archive required')
        verdict=run(opt) if opt.command=='run' else verify(opt.archive)
        for name,r in verdict['comparisons'].items():
            print(name,r['passed'],r.get('median_work_ratio'),r['quality_failures'],r['cost_failures'])
        if not all(verdict['comparisons']['ema_vs_'+k]['passed'] for k in ('adam','full')):raise SystemExit(3)
