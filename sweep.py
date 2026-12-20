"""Paired short-budget sensitivity runs for T14."""
import json, subprocess, sys, math, os, statistics, argparse
from pathlib import Path
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed-index',type=int,choices=[0,1,2])
    ap.add_argument('--report',action='store_true')
    a=ap.parse_args()
    c=json.loads(Path('cfg/cpu.json').read_text())
    arms={'base':{},'lr_minus':{'lr':c['lr']*.5},'lr_plus':{'lr':c['lr']*1.5},'bs_minus':{'accum':1},
          'bs_plus':{'accum':3},'wd_minus':{'wd':.05},'wd_plus':{'wd':.15}}
    if a.report:
        res={}
        for key in arms:
            vals=[]
            for i in range(3):
                path=Path(f'runs/sw-{i}-{key}/trace.jsonl')
                vals.append([z['ppl'] for z in map(json.loads,path.read_text().splitlines()) if z['event']=='eval'][-1])
            res[key]={'ppl':vals,'avg':statistics.mean(vals)}
            delta=[100*(x/b-1) for x,b in zip(vals,res['base']['ppl'])]
            res[key].update(delta_percent=delta,mean_delta=statistics.mean(delta),sd_delta=statistics.stdev(delta))
        Path('evidence/sensitivity.json').write_text(json.dumps(res,indent=2))
        print(json.dumps(res,indent=2))
        return
    i=a.seed_index
    if i is None: ap.error('seed-index required')
    for key,change in arms.items():
        z={**c,**change,'seed':c['seed']+i,'budget':307200}
        z['steps']=307200//(1024*z['accum'])
        z['warm']=int(.08*z['steps'])
        z['save']=z['eval_interval']=z['steps']
        name=f'sw-{i}-{key}'
        p=Path('cfg',name+'.json')
        p.write_text(json.dumps(z,indent=2))
        env=dict(os.environ,PYTHONHASHSEED=str(z['seed']),OMP_NUM_THREADS='1')
        subprocess.run([sys.executable,'train.py','--config',str(p),'--out','runs/'+name,'--threads','1'],check=True,env=env)
if __name__=='__main__': main()

