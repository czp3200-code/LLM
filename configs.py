import json,math
from pathlib import Path

def config(name,arch,run,lr,warm,save,ce=0,det=True,bf=False):
    v,d,l,h,k,f=arch
    gpu,s,m,a,t=run
    bs=gpu*s*m*a
    c=dict(seed=20261220,vocab=v,d=d,layers=l,heads=h,kv=k,ff=f,eps=1e-5,theta=10000.,
           world=gpu,seq=s,micro=m,accum=a,budget=t,steps=math.ceil(t/bs),lr=lr,warm=warm,
           min_ratio=.1,wd=.1,beta1=.9,beta2=.95,adam_eps=1e-8,clip=1.,ce_chunk=ce,
           deterministic=det,bf16=bf,recompute=bool(ce),save=save,eval_interval=save,
           eval_batches=16 if v==1024 else 4,mode='books' if v==1024 else 'reviewed')
    Path('cfg',name+'.json').write_text(json.dumps(c,indent=2)+'\n')
a=(1024,128,3,4,2,352)
b=(65536,2048,18,16,4,5120)
c=(65536,4096,32,32,8,13056)
config('cpu',a,(1,128,8,2,2048000),.0015,40,100)
config('cuda-check',a,(1,128,8,2,2048000),.0015,40,100,bf=True)
config('gloo',a,(2,128,4,2,2048000),.0015,40,100)
config('3090-pilot',b,(1,2048,1,16,32768000),.0001,80,100,256,False,True)
config('3090-1b',b,(1,2048,1,128,100*10**9),.0003,2000,100,256,False,True)
config('1b',b,(8,4096,2,16,100*10**9),.0004,1000,500,512,False,True)
config('7b',c,(64,4096,1,8,10**12),.0003,2000,500,512,False,True)

