"""Width, input allocation and optimizer controls on the same development set."""
from cm_screen import *
from cm_spectral import Mixed
CHOICES=[
 ['shift',192,1,192,64,[120,48,16,8],.004,3,1.5,1,1.],
 ['shift',192,1,192,64,[120,48,16,8],.003,4,2.,1,1.5],
 ['shift',192,1,192,64,[120,48,16,8],.003,4,2.,0,1.],
 ['shift',192,1,192,32,[112,48,16,8,8],.003,4,2.,0,1.],
 ['shift',256,1,256,64,[144,64,24,16,8],.003,4,1.5,1,1.5],
 ['shift',192,1,256,64,[120,48,16,8],.004,3,1.5,2,1.],
 ['shift',192,1,192,64,[192],.003,6,2.,0,1.],
 ['shift',192,1,192,0,[120,48,16,8],.003,6,2.,0,1.]]
def pilot4(index,out):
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
            print('w',index,i,round(max(q),3),round(time.perf_counter()-start,2),flush=True)
    with (Path(out)/f"w{index}.json").open('x') as f:
        json.dump(dict(screen_only=True,preset=p,seed=7330,config=c,rows=rows,elapsed=time.perf_counter()-start),f,allow_nan=False)
if __name__=='__main__':pilot4(int(sys.argv[1]),sys.argv[2])
