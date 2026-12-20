"""Development pilots. No stored evaluator book is used to select stopping points."""
from cm_screen import *
from cm_spectral import Mixed
CHOICES=[
 ['base',128,3,352,0,[],.004,3,1.5,1,1.],
 ['shift',128,1,192,64,[88,24,8,8],.004,6,1.5,1,1.],
 ['shift',128,1,192,64,[88,24,8,8],.004,6,1.5,2,1.],
 ['shift',192,1,192,64,[120,48,16,8],.003,6,2,0,1.],
 ['shift',160,1,256,96,[104,32,16,8],.003,5,1.5,1,1.5],
 ['shift',128,1,224,96,[96,24,8],.003,3,1.5,0,1.]]
def pilot2(index,out):
    p=CHOICES[index]
    c=cfg(p[:9],7330,'cpu')
    dev,_,_=setup(c,'cpu',1)
    stream,ends=dataset(c,'data',dev)
    start=time.perf_counter()
    net=make(c).float().to(dev)
    opt=Mixed(net,c,p[9],p[10]) if p[9] else optimizer(net,c)
    rows=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    for i in range(1,1001):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        if i%100==0:
            q=evaluate(net,ends,c,dev)
            rows.append(dict(step=i,loss=loss,ppl=q))
            print('s',index,i,round(max(q),3),round(time.perf_counter()-start,2),flush=True)
    with (Path(out)/f's{index}.json').open('x') as f:
        json.dump(dict(screen_only=True,preset=p,seed=7330,config=c,rows=rows,elapsed=time.perf_counter()-start),f,allow_nan=False)
if __name__=='__main__':pilot2(int(sys.argv[1]),sys.argv[2])
