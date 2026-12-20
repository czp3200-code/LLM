"""One command for deterministic CPU / RTX 3090 small-fixture acceptance. Never silently fall back."""
import argparse,subprocess,os,sys,json,time
from pathlib import Path
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--out',type=Path,default=Path('acceptance'))
    ap.add_argument('--raw',type=Path,default=Path('raw'))
    ap.add_argument('--data',type=Path,default=Path('data'))
    a=ap.parse_args()
    import torch,psutil
    dev=a.device
    cfg='cfg/cpu.json' if dev=='cpu' else 'cfg/cuda-check.json'
    if dev=='cuda':
        if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable, no silent fallback')
        if not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 unavailable')
        print(torch.cuda.get_device_name(),torch.cuda.get_device_capability(),torch.cuda.mem_get_info())
    print('RAM GiB',psutil.virtual_memory().total/2**30)
    env=dict(os.environ,PYTHONHASHSEED='20261220',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2')
    def run(*args):
        subprocess.run([sys.executable,*map(str,args)],env=env,check=True)
    if not (a.data/'meta.json').is_file():
        run('prepare.py','--raw',a.raw,'--out',a.data)
    if Path('evidence/prepare.log').is_file():
        expected=json.loads(Path('evidence/prepare.log').read_text())
        actual=json.loads((a.data/'meta.json').read_text())
        if expected['sha256']!=actual['sha256']: raise ValueError('fixture changed')
    a.out.mkdir(parents=True,exist_ok=False)
    def train(n,*more):
        run('train.py','--config',cfg,'--device',dev,'--data',a.data,'--out',a.out/n,*more)
    train('A')
    train('B')
    train('R','--resume',a.out/'A/step0000100-at0000100','--until','200')
    run('verify.py',a.out/'A','--repeat',a.out/'B','--resume',a.out/'R')
if __name__=='__main__':main()

