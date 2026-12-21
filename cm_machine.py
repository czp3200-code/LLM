"""Run frozen transfer on one RTX 3090. Never upload data or automatically change model size."""
import argparse,hashlib,json,os,platform,re,subprocess,sys,tempfile,time,urllib.request,zipfile
from pathlib import Path
from cm_cross_review import summarize,parse
from cm_cross import C,LOCK,PANEL,sha
from cm_review import require,positive
from cm_depth import C as DC,LOCK as DL,PANEL as DP
from cm_depth_review import review as depth_review

def experiment(name):
    require(name in ('transfer','depth'),'unknown experiment')
    if name=='depth':return DC,DL,DP,'cm_depth',depth_review
    return C,LOCK,PANEL,'cm_cross',summarize

def names_for(name):
    cfg=experiment(name)[0]
    return {f'{s}-{a}.json' for s in cfg['seeds'] for a in cfg['order'][0]}

def outcome(result):
    return result['promote_fixture_growth'] if result['experiment']=='depth' else result['passes_both']


def cpu_name():
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):return line.partition(':')[2].strip()
    return platform.processor()

def hardware():
    import torch,psutil
    out=dict(cpu=cpu_name(),ram_bytes=psutil.virtual_memory().total,system=platform.system(),
        ddr_type='not_verified',torch=str(torch.__version__),cuda=torch.version.cuda,available=torch.cuda.is_available())
    if out['available']:
        props=torch.cuda.get_device_properties(0)
        out.update(device=props.name,capability=list(torch.cuda.get_device_capability(0)),
                   vram=props.total_memory,bf16=torch.cuda.is_bf16_supported(),free_bytes=torch.cuda.mem_get_info(0)[0])
    return out

def require_3090(h):
    require(h.get('available') is True and h.get('cuda'),'CUDA unavailable; CPU results cannot be substituted')
    require(bool(re.search(r'\bRTX 3090(?: Ti)?,h['device'],flags=re.I)) and h['capability']==[8,6] and
            23*2**30<=h['vram']<=25*2**30 and h['bf16'] is True,'RTX 3090 or 3090 Ti 24 GiB with BF16 required')
    require(bool(re.search(r'\b5700X\b',h['cpu'],flags=re.I)) and 59*2**30<=h['ram_bytes']<=66*2**30,
            'machine mismatch: expected 5700X and 64 GiB class RAM')
    # No motherboard serials, usernames, IPs or environment variables in the archive.

def prefetch(raw,offline,trial):
    raw.mkdir(parents=True,exist_ok=True)
    pool={**parse('books.json'),**{q['book']:q['sha256'] for q in C['inputs']}}
    if trial=='depth':pool.update({q['book']:q['sha256'] for q in DC['inputs']})
    for key,h in pool.items():
        p=raw/(key+'.txt')
        if not p.exists():
            require(not offline,'missing offline book '+key)
            with urllib.request.urlopen(f'https://www.gutenberg.org/files/{key}/{key}-0.txt',timeout=90) as f:data=f.read()
            require(hashlib.sha256(data).hexdigest()==h,'edition has changed: '+key)
            with p.open('xb') as out:out.write(data)
        require(sha(p)==h,'bad raw input '+key)

def canonical_fixture(folder):
    """Allow only CRLF-to-LF on fresh, generated sidecars proven identical by locked digest."""
    meta=parse(folder/'meta.json')
    expected=parse('evidence/prepare.log')['sha256']
    require(set(meta['sha256'])==set(expected),'unexpected fixture files')
    changes={}
    for name,h in expected.items():
        p=folder/name
        actual=sha(p)
        require(actual==meta['sha256'][name],'inconsistent generated data')
        if actual==h:continue
        require(name.endswith('.json'),'token stream changed')
        content=p.read_bytes().replace(b'\r\n',b'\n')
        require(hashlib.sha256(content).hexdigest()==h,'unexpected tokenizer contents')
        changes[name]=content
    if changes:
        for name,b in changes.items():(folder/name).write_bytes(b)
        meta['sha256']=expected
        (folder/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8',newline='\n')
    return sorted(changes)

def pack(folder,meta,path):
    names=sorted(names_for(meta.get("experiment","transfer")))
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('machine.json',json.dumps(meta,allow_nan=False,indent=2))
        for n in names:z.writestr(n,(folder/n).read_bytes())

def replay(path):
    require(Path(path).stat().st_size<=6*1024*1024,'archive too large')
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(path) as z:
        require(len(z.infolist())==10 and 'machine.json' in z.namelist(),'unknown archive member')
        require(all(0<f.file_size<=512000 and not f.flag_bits&1 for f in z.infolist()),'archive shape')
        tmp=Path(td)
        info=tmp/'device.log'
        info.write_bytes(z.read('machine.json'))
        m=parse(info)
        trial=m.get('experiment','transfer')
        cfg,protocol,panels,script,review=experiment(trial)
        names=names_for(trial)
        require(set(z.namelist())==names|{'machine.json'},'unknown archive member')
        for n in names:(tmp/n).write_bytes(z.read(n))
        require(m['protocol']==protocol and m['panels']==panels and m['machine_script']==sha('cm_machine.py'),'protocol drift')
        require_3090(m['host'])
        for name in names:
            q=parse(tmp/name)
            for k in ('device','torch','cuda'):require(m['host'][k]==q[k],'different device or build')
            require(m['digests'][name]==sha(tmp/name),'changed run')
        require(set(m['digests'])==names and positive(m['prepare_s']) and positive(m['panel_s']),'preparation missing')
        result=review(tmp,m['prepare_s']+m['panel_s'])
        result.update(experiment=trial,device=m['host']['device'],ram_type='unverified',peak_reserved_bytes=max(parse(tmp/n)['gpu_reserved'] for n in names),
                      peak_allocated_bytes=max(parse(tmp/n)['gpu_peak'] for n in names),evidence_source='local unverified submission')
        return result

def run(out,raw,offline,trial):
    cfg,protocol,panels,script,review=experiment(trial)
    # The probe exits before timing so that it does not keep a CUDA context resident.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='7311',
             OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',WORLD_SIZE='1',RANK='0',LOCAL_RANK='0')
    host=json.loads(subprocess.check_output([sys.executable,__file__,'probe'],env=env))
    require_3090(host)
    require(out is not None and not out.exists(),'fresh output directory required')
    out.mkdir(parents=True,exist_ok=False)
    prefetch(raw,offline,trial)
    def job(*args):
        t=time.perf_counter()
        subprocess.run([sys.executable,*map(str,args)],check=True,env=env)
        return time.perf_counter()-t
    tr,ev,logs=out/'data',out/'panels',out/'jobs'
    t0=job('prepare.py','--raw',raw,'--out',tr)
    t=time.perf_counter()
    normalized=canonical_fixture(tr)
    t0+=time.perf_counter()-t
    t1=job(script+'_data.py','--data',tr,'--raw',raw,'--out',ev)
    job(script+'.py','--device','cuda','--data',tr,'--panels',ev,'--out',logs)
    result=review(logs,t0+t1,weights=True)
    proof=out/'cm-3090-evidence.zip'
    meta=dict(experiment=trial,protocol=protocol,panels=panels,canonicalized=normalized,machine_script=sha('cm_machine.py'),host=host,prepare_s=t0,panel_s=t1,
              digests={p.name:sha(p) for p in logs.glob('*.json')})
    pack(logs,meta,proof)
    verified=replay(proof)
    require(all(verified[k]==v for k,v in result.items()),'round trip failed')
    (out/'report.json').write_text(json.dumps(verified,indent=2,allow_nan=False))
    print('archive SHA256',sha(proof))
    return verified

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['probe','check','run','verify'])
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--experiment',choices=['transfer','depth'],default='transfer')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    if a.command in ['probe','check']:
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        spec=hardware()
        print(json.dumps(spec,indent=2),flush=True)
        if a.command=='check':
            try:require_3090(spec)
            except ValueError as e:print(e,file=sys.stderr);raise SystemExit(2)
    else:
        if a.command=='run' and not a.out:p.error('--out required')
        if a.command=='verify' and not a.archive:p.error('--archive required')
        result=run(a.out,a.raw,a.offline,a.experiment) if a.command=='run' else replay(a.archive)
        print(json.dumps(result,indent=2,allow_nan=False))
        if not outcome(result):raise SystemExit(3)
,h['device'],flags=re.I)) and h['capability']==[8,6] and
            23*2**30<=h['vram']<=25*2**30 and h['bf16'] is True,'RTX 3090 24 GiB with BF16 required')
    require(bool(re.search(r'\b5700X\b',h['cpu'],flags=re.I)) and 59*2**30<=h['ram_bytes']<=66*2**30,
            'machine mismatch: expected 5700X and 64 GiB class RAM')
    # No motherboard serials, usernames, IPs or environment variables in the archive.

def prefetch(raw,offline,trial):
    raw.mkdir(parents=True,exist_ok=True)
    pool={**parse('books.json'),**{q['book']:q['sha256'] for q in C['inputs']}}
    if trial=='depth':pool.update({q['book']:q['sha256'] for q in DC['inputs']})
    for key,h in pool.items():
        p=raw/(key+'.txt')
        if not p.exists():
            require(not offline,'missing offline book '+key)
            with urllib.request.urlopen(f'https://www.gutenberg.org/files/{key}/{key}-0.txt',timeout=90) as f:data=f.read()
            require(hashlib.sha256(data).hexdigest()==h,'edition has changed: '+key)
            with p.open('xb') as out:out.write(data)
        require(sha(p)==h,'bad raw input '+key)

def canonical_fixture(folder):
    """Allow only CRLF-to-LF on fresh, generated sidecars proven identical by locked digest."""
    meta=parse(folder/'meta.json')
    expected=parse('evidence/prepare.log')['sha256']
    require(set(meta['sha256'])==set(expected),'unexpected fixture files')
    changes={}
    for name,h in expected.items():
        p=folder/name
        actual=sha(p)
        require(actual==meta['sha256'][name],'inconsistent generated data')
        if actual==h:continue
        require(name.endswith('.json'),'token stream changed')
        content=p.read_bytes().replace(b'\r\n',b'\n')
        require(hashlib.sha256(content).hexdigest()==h,'unexpected tokenizer contents')
        changes[name]=content
    if changes:
        for name,b in changes.items():(folder/name).write_bytes(b)
        meta['sha256']=expected
        (folder/'meta.json').write_text(json.dumps(meta,indent=2),encoding='utf8',newline='\n')
    return sorted(changes)

def pack(folder,meta,path):
    names=sorted(names_for(meta.get("experiment","transfer")))
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('machine.json',json.dumps(meta,allow_nan=False,indent=2))
        for n in names:z.writestr(n,(folder/n).read_bytes())

def replay(path):
    require(Path(path).stat().st_size<=6*1024*1024,'archive too large')
    with tempfile.TemporaryDirectory() as td, zipfile.ZipFile(path) as z:
        require(len(z.infolist())==10 and 'machine.json' in z.namelist(),'unknown archive member')
        require(all(0<f.file_size<=512000 and not f.flag_bits&1 for f in z.infolist()),'archive shape')
        tmp=Path(td)
        info=tmp/'device.log'
        info.write_bytes(z.read('machine.json'))
        m=parse(info)
        trial=m.get('experiment','transfer')
        cfg,protocol,panels,script,review=experiment(trial)
        names=names_for(trial)
        require(set(z.namelist())==names|{'machine.json'},'unknown archive member')
        for n in names:(tmp/n).write_bytes(z.read(n))
        require(m['protocol']==protocol and m['panels']==panels and m['machine_script']==sha('cm_machine.py'),'protocol drift')
        require_3090(m['host'])
        for name in names:
            q=parse(tmp/name)
            for k in ('device','torch','cuda'):require(m['host'][k]==q[k],'different device or build')
            require(m['digests'][name]==sha(tmp/name),'changed run')
        require(set(m['digests'])==names and positive(m['prepare_s']) and positive(m['panel_s']),'preparation missing')
        result=review(tmp,m['prepare_s']+m['panel_s'])
        result.update(experiment=trial,device=m['host']['device'],ram_type='unverified',peak_reserved_bytes=max(parse(tmp/n)['gpu_reserved'] for n in names),
                      peak_allocated_bytes=max(parse(tmp/n)['gpu_peak'] for n in names),evidence_source='local unverified submission')
        return result

def run(out,raw,offline,trial):
    cfg,protocol,panels,script,review=experiment(trial)
    # The probe exits before timing so that it does not keep a CUDA context resident.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='7311',
             OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',WORLD_SIZE='1',RANK='0',LOCAL_RANK='0')
    host=json.loads(subprocess.check_output([sys.executable,__file__,'probe'],env=env))
    require_3090(host)
    require(out is not None and not out.exists(),'fresh output directory required')
    out.mkdir(parents=True,exist_ok=False)
    prefetch(raw,offline,trial)
    def job(*args):
        t=time.perf_counter()
        subprocess.run([sys.executable,*map(str,args)],check=True,env=env)
        return time.perf_counter()-t
    tr,ev,logs=out/'data',out/'panels',out/'jobs'
    t0=job('prepare.py','--raw',raw,'--out',tr)
    t=time.perf_counter()
    normalized=canonical_fixture(tr)
    t0+=time.perf_counter()-t
    t1=job(script+'_data.py','--data',tr,'--raw',raw,'--out',ev)
    job(script+'.py','--device','cuda','--data',tr,'--panels',ev,'--out',logs)
    result=review(logs,t0+t1,weights=True)
    proof=out/'cm-3090-evidence.zip'
    meta=dict(experiment=trial,protocol=protocol,panels=panels,canonicalized=normalized,machine_script=sha('cm_machine.py'),host=host,prepare_s=t0,panel_s=t1,
              digests={p.name:sha(p) for p in logs.glob('*.json')})
    pack(logs,meta,proof)
    verified=replay(proof)
    require(all(verified[k]==v for k,v in result.items()),'round trip failed')
    (out/'report.json').write_text(json.dumps(verified,indent=2,allow_nan=False))
    print('archive SHA256',sha(proof))
    return verified

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['probe','check','run','verify'])
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--experiment',choices=['transfer','depth'],default='transfer')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    if a.command in ['probe','check']:
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        spec=hardware()
        print(json.dumps(spec,indent=2),flush=True)
        if a.command=='check':
            try:require_3090(spec)
            except ValueError as e:print(e,file=sys.stderr);raise SystemExit(2)
    else:
        if a.command=='run' and not a.out:p.error('--out required')
        if a.command=='verify' and not a.archive:p.error('--archive required')
        result=run(a.out,a.raw,a.offline,a.experiment) if a.command=='run' else replay(a.archive)
        print(json.dumps(result,indent=2,allow_nan=False))
        if not outcome(result):raise SystemExit(3)
