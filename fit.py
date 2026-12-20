"""Random 1B forward probe. Synthetic IDs, never counted as training evidence."""
from pathlib import Path
import time,json,torch,psutil
from train import setup
from model import LM
c=json.loads(Path('cfg/3090-pilot.json').read_text())
c['bf16']=False
c['deterministic']=True
dev,w,r=setup(c,'cpu',4)
t=time.perf_counter()
with torch.no_grad():
    m=LM(c).to(dev).eval()
    n=sum(p.numel() for p in m.parameters())
    assert n==1023485952
    x=torch.randint(c['vocab'],(1,129),dtype=torch.long,device=dev)
    z=m(x[:,:-1],x[:,1:])
    assert torch.isfinite(z)
    print(json.dumps(dict(params=n,shape=[1,128],synthetic=True,loss=z.item(),elapsed_s=time.perf_counter()-t,
        rss_bytes=psutil.Process().memory_info().rss,optimizer_steps=0)))

