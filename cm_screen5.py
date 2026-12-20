"""Development ablations with positional encoding, embedding strength and depth."""
from cm_screen import *
from cm_spectral import Mixed
from cm_rotor import RotaryShift
CHOICES=[
 ['rotor',128,1,192,96,[88,28,12],.004,3,1.5,1,1.,.15],
 ['rotor',128,1,192,96,[88,28,12],.004,3,1.5,1,1.,1.],
 ['rotor',160,1,192,96,[96,40,16,8],.004,3,1.5,1,1.,.4],
 ['rotor',128,2,128,64,[88,28,12],.004,3,1.5,1,1.,.2],
 ['rotor',128,2,128,64,[128],.004,3,1.5,1,1.,.2],
 ['rotor',128,1,192,128,[88,28,12],.004,3,1.5,1,1.,.4],
 ['rotor',128,2,128,64,[88,28,12],.004,3,1.5,2,1.,.2],
 ['rotor',96,2,128,64,[64,24,8],.004,3,1.5,1,1.,.2]]
def pilot5(index,out):
    p=CHOICES[index]
    c=cfg(p[:9],7330,'cpu')
    dev,_,_=setup(c,'cpu',1)
    stream,ends=dataset(c,'data',dev)
    start=time.perf_counter()
    c['scale']=p[11]
    net=RotaryShift(c).float().to(dev)
    opt=Mixed(net,c,p[9],p[10]) if p[9] else optimizer(net,c)
    rows=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    for i in range(1,801):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        if i%100==0:
            q=evaluate(net,ends,c,dev)
            rows.append(dict(step=i,loss=loss,ppl=q))
            print('r',index,i,round(max(q),3),round(time.perf_counter()-start,2),flush=True)
    with (Path(out)/f"r{index}.json").open('x') as f:
        json.dump(dict(screen_only=True,preset=p,seed=7330,config=c,rows=rows,elapsed=time.perf_counter()-start),f,allow_nan=False)
if __name__=='__main__':pilot5(int(sys.argv[1]),sys.argv[2])
