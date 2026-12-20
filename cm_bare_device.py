"""RTX 3090 runner for the frozen neural-only research profiles. Results remain local."""
from pathlib import Path
import argparse,sys,os,subprocess,tempfile,json,zipfile
from cm_review import require
from cm_bare import protocol,sha
from cm_bare_audit import review,parse
from cm_machine import require_3090

def file_names():
    p=protocol()
    return {f'{s}-{a}.json' for a in p['arms'] for s in p['seeds']}
def export(where,host):
    log=where/'records'
    files=sorted(file_names())
    payload={f:(log/f).read_bytes() for f in files}
    payload['cost.json']=(where/'fresh'/'cost.json').read_bytes()
    payload['replay.json']=(where/'replay.json').read_bytes()
    import hashlib
    metadata={'machine':host,'source':sha(__file__),'hashes':{n:hashlib.sha256(v).hexdigest() for n,v in payload.items()}}
    path=where/'neural-3090.zip'
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for key,value in payload.items():z.writestr(key,value)
        z.writestr('machine.json',json.dumps(metadata,allow_nan=False))
    return path
def replay(path):
    require(path.stat().st_size<=5*1024**2,'size limit')
    allowed=file_names()|{'cost.json','machine.json','replay.json'}
    with tempfile.TemporaryDirectory() as td,zipfile.ZipFile(path) as z:
        require(len(z.infolist())==len(allowed) and set(z.namelist())==allowed and
                all(0<j.file_size<500000 and not j.flag_bits&1 for j in z.infolist()),'unexpected contents')
        root=Path(td)
        logs=root/'jobs';logs.mkdir()
        m=root/'machine.json'
        m.write_bytes(z.read(m.name))
        h=parse(m)
        require(h['source']==sha(__file__),'version mismatch')
        host=h['machine']
        require_3090(host)
        require(set(h['hashes'])==allowed-{'machine.json'},'incomplete manifest')
        for entry in h['hashes']:
            dest=(logs if entry in file_names() else root)/entry
            dest.write_bytes(z.read(entry))
            require(sha(dest)==h['hashes'][entry],'modified measurement')
            if entry in file_names():
                r=parse(dest)
                require(all(host[k]==r[k] for k in ('device','torch','cuda')),'host changed')
                require(r['gpu_reserved']<=host['vram'],'capacity exceeded')
        report=review(logs,root/'cost.json',root/'replay.json')
        report['max_reserved_B']=max(parse(logs/k)['gpu_reserved'] for k in file_names())
        report['max_allocated_B']=max(parse(logs/k)['gpu_peak'] for k in file_names())
        report['scope']='local GPU log replay, no independent hardware attestation or production credit'
        return report

def run(args):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',WORLD_SIZE='1',RANK='0',
             LOCAL_RANK='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    host=json.loads(subprocess.check_output([sys.executable,'cm_machine.py','probe'],env=env))
    require_3090(host)
    root=args.out
    root.mkdir(exist_ok=False,parents=True)
    def job(*argv):subprocess.run([sys.executable,*map(str,argv)],env=env,check=True)
    fresh=root/'fresh';logs=root/'records'
    job('cm_bare_prepare.py','--raw',args.raw,'--out',fresh,*(['--download'] if args.download else []))
    shared=['--data',fresh/'data','--panels',fresh/'panels','--device','cuda']
    job('cm_bare.py','--out',logs,*shared)
    job('cm_clean_replay.py','--folder',logs,'--proof',root/'replay.json',*shared)
    result=review(logs,fresh/'cost.json',root/'replay.json',weights=True)
    archive=export(root,host)
    checked=replay(archive)
    require(all(result[k]==checked[k] for k in result),'archive mismatch')
    (root/'verdict.json').write_text(json.dumps(checked,allow_nan=False,indent=2))
    print('Local ZIP SHA256',sha(archive))
    return checked

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['run','verify'])
    p.add_argument('--out',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    if a.cmd=='run' and not a.out:p.error('fresh --out required')
    if a.cmd=='verify' and not a.archive:p.error('provide the local --archive')
    result=run(a) if a.cmd=='run' else replay(a.archive)
    for name,row in result['comparisons'].items():
        print(name,'PASS' if row['passed'] else 'FAIL',row.get('medians',row['quality_failures']+row['cost_failures']))
    if not all(result['comparisons'][k]['passed'] for k in ['lean_vs_adam','lean_vs_full']):raise SystemExit(3)
