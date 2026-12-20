"""Resume a serial four-arm CPU study only at whole-seed boundaries. Never edit the original clocks."""
from pathlib import Path
import sys,os,subprocess,time,shutil,argparse,json
from cm_bare import FILES,protocol,sha,read,PANEL
from cm_review import require

def run(old,ready,out):
    spec=protocol()
    sources={f:sha(f) for f in FILES}
    paths=[(s,arm) for s,row in zip(spec['seeds'],spec['order'],strict=True) for arm in row]
    available={p.name for p in old.glob('*.json')}
    require(0<len(available)<len(paths) and available=={f'{s}-{a}.json' for s,a in paths[:len(available)]},'originals must form a serial prefix')
    require(sha(ready/'panels'/'manifest.json')==PANEL,'panel hash')
    block=len(spec['arms'])
    cut=len(available)//block*block
    oldhash={}
    last=-1
    for s,a in paths[:len(available)]:
        key=f'{s}-{a}'
        x=read(old/(key+'.json'))
        require((x['seed'],x['arm'])==(s,a) and x['device']=='cpu' and x['hashes']==sources,'wrong original')
        require(x['weights_sha256']==sha(old/(key+'.safetensors')),'incomplete previous output')
        require(last<x['start_ns']<x['end_ns'] and (x['end_ns']-x['start_ns'])/1e9==x['wall_s'],'not serial')
        last=x['end_ns']
        oldhash[key]=sha(old/(key+'.json'))
    out.mkdir(parents=True,exist_ok=False)
    record=out/'records'
    record.mkdir()
    aside=out/'incomplete'
    aside.mkdir()
    for j,(s,a) in enumerate(paths[:len(available)]):
        for ext in ['.safetensors','.json']:
            src=old/(f'{s}-{a}'+ext)
            shutil.copyfile(src,(record if j<cut else aside)/src.name)
    boundary=dict(protocol=sha('cfg/cm-bare.json'),resume_code=sha(__file__),
           before=oldhash,retained=sorted(f'{s}-{a}' for s,a in paths[:cut]),
           rerun=sorted(f'{s}-{a}' for s,a in paths[cut:len(available)]),first_fresh_seed=paths[cut][0],
           reason='new monotonic clock after environment restart; rerun the entire incomplete seed in frozen order')
    (out/'boundary.json').write_text(json.dumps(boundary,indent=2)+'\n')
    for seed,arm in paths[cut:]:
        cmd=[sys.executable,'cm_bare.py','--out',str(record),'--panels',str(ready/'panels'),'--data',str(ready/'data'),
             '--device','cpu','--arm',arm,'--seed',str(seed)]
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS=str(spec['threads']),
                 MKL_NUM_THREADS=str(spec['threads']),PYTHONHASHSEED=str(seed))
        t=time.perf_counter_ns()
        raw=subprocess.check_output(cmd,env=env)
        end=time.perf_counter_ns()
        rec=json.loads(raw)
        rec.update(start_ns=t,end_ns=end,wall_s=(end-t)/1e9)
        with (record/f'{seed}-{arm}.json').open('x') as f:json.dump(rec,f,allow_nan=False)
        print(seed,arm,rec['step'],rec['confirmed'],rec['wall_s'],flush=True)
    subprocess.run([sys.executable,'cm_clean_replay.py','--folder',str(record),'--panels',str(ready/'panels'),
        '--data',str(ready/'data'),'--proof',str(out/'replay.json')],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('old','ready','out'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    run(a.old,a.ready,a.out)
