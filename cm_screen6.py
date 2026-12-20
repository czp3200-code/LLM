"""Compact RoPE-GQA controls using the original network with the same hybrid optimizer."""
from cm_screen import *
from cm_spectral import Mixed
CHOICES=[
 ['base',96,2,256,0,[],.004,3,1.5,1,1.],
 ['base',128,2,224,0,[],.004,3,1.5,1,1.],
 ['base',96,2,192,0,[],.005,2,1.,1,1.5],
 ['base',128,2,224,0,[],.004,3,1.5,2,1.],
 ['base',128,1,320,0,[],.004,3,1.5,1,1.],
 ['base',128,3,352,0,[],.004,3,1.5,2,1.]]
def pilot6(index,out):
    p=CHOICES[index]
    c=cfg(p[:9],7330,'cpu')
    dev,_,_=setup(c,'cpu',1)
    stream,ends=dataset(c,'data',dev)
    start=time.perf_counter()
    net=make(c).float().to(dev)
    opt=Mixed(net,c,p[9],p[10]) if p[9] else optimizer(net,c)
    rows=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    for i in range(1,801):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        if i%100==0:
            q=evaluate(net,ends,c,dev)
            rows.append(dict(step=i,loss=loss,ppl=q))
            print('b',index,i,round(max(q),3),round(time.perf_counter()-start,2),flush=True)
    with (Path(out)/f"b{index}.json").open('x') as f:
        json.dump(dict(screen_only=True,preset=p,seed=7330,config=c,rows=rows,elapsed=time.perf_counter()-start),f,allow_nan=False)
if __name__=='__main__':pilot6(int(sys.argv[1]),sys.argv[2])
