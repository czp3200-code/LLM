"""Conservative, separate follow-up. Calls the frozen paired worker with explicit per-arm goals."""
import os,sys,time,subprocess,argparse,json
from pathlib import Path
import cm_direct
from cm_direct import read,sha

M=read('cfg/cm-margin.json')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--arm',choices=['dense','joint'])
    p.add_argument('--seed',type=int,choices=M['seeds'])
    a=p.parse_args()
    if a.arm:
        if a.seed is None:p.error('seed missing')
        # The separate child process substitutes only the stop limit. No model or optimizer changes.
        cm_direct.P={**cm_direct.P,'goal':M['goals'][a.arm]}
        cm_direct.child(a)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    for seed,order in zip(M['seeds'],M['order'],strict=True):
        for arm in order:
            cmd=[sys.executable,__file__,'--out',str(a.out),'--data',str(a.data),'--device',a.device,
                 '--arm',arm,'--seed',str(seed)]
            env=dict(os.environ,OMP_NUM_THREADS='2',PYTHONHASHSEED=str(seed),CUBLAS_WORKSPACE_CONFIG=':4096:8')
            t=time.perf_counter()
            blob=subprocess.check_output(cmd,env=env)
            elapsed=time.perf_counter()-t
            rec=json.loads(blob)
            rec.update(wall_s=elapsed,stop_limit=M['goals'][arm],margin_hash=sha('cfg/cm-margin.json'),
                       followup_hash=sha('cm_margin.py'))
            (a.out/f'{seed}-{arm}.json').write_text(json.dumps(rec,indent=2))
            print(seed,arm,rec['step'],rec['center'],elapsed,flush=True)
    from direct_review import compare
    print(json.dumps(compare(a.out,margin=True),indent=2))
if __name__=='__main__':main()

