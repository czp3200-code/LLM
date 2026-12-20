"""Sample a single RTX 3090 with nvidia-smi. No device settings are changed."""
import subprocess,sys,time,json,psutil,argparse,os
from pathlib import Path
def sample():
    cols='name,driver_version,memory.free,memory.used,utilization.gpu,power.draw,temperature.gpu'
    raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu='+cols,'--format=csv,noheader,nounits'],text=True)
    x=dict(zip(cols.split(','),map(str.strip,raw.strip().split(',')),strict=True))
    if 'RTX 3090' not in x['name'] or '3090 Ti' in x['name']: raise ValueError('expected RTX 3090 on index 0')
    return {**x,'monotonic_s':time.monotonic(),'host_free_B':psutil.virtual_memory().available}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--until',type=int,default=100)
    args=ap.parse_args()
    if not 1<=args.until<=1000:raise ValueError('steps')
    meta=json.loads((args.data/'meta.json').read_text())
    if meta['mode']!='reviewed' or meta['vocab']!=65536 or meta['train_tokens']<=32768*args.until:
        raise ValueError('pilot requires reviewed V65536 data and a full run without repetition')
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONHASHSEED='20261220')
    points=[sample()]
    with (out/'samples.jsonl').open('x') as f:
        print(json.dumps(points[0]),file=f,flush=True)
        p=subprocess.Popen([sys.executable,'train.py','--device','cuda','--config','cfg/3090-pilot.json','--out',str(out/'job'),'--data',str(args.data),'--until',str(args.until)],env=env)
        try:
            while p.poll() is None:
                points.append(sample())
                print(json.dumps(points[-1]),file=f,flush=True)
                time.sleep(1.)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    if p.returncode: raise SystemExit(p.returncode)
    gpu=min(float(x['memory.free']) for x in points)
    ram=min(x['host_free_B'] for x in points)
    print(json.dumps(dict(samples=len(points),min_gpu_MiB=gpu,min_host_GiB=ram/2**30)))
    if gpu<2048 or ram<8*2**30:raise SystemExit('sampled margin gate failed')
if __name__=='__main__':main()

