"""Training-only soft labels and a local-to-global schedule. Development data only."""
from cm_screen import *
from cm_grouped import groups,prepare_batch,grouped_update
SCHEDULES=[
 (128,80,160,64,.003,4.,1.5,160,.75,.5),
 (128,88,192,64,.003,4.,1.5,300,.9,.25),
 (192,128,224,64,.003,5.,1.5,240,.8,.5),
 (128,80,160,64,.003,4.,1.5,160,.8,0.),
]
def pilot3(k,out):
    d,z,f,m,rate,e,h,cut,alpha,smooth=SCHEDULES[k]
    c=cfg(['shift',d,1,f,m,[z,d-z],rate,e,h],7330,'cpu')
    dev,_,_=setup(c,'cpu',1)
    stream,ends=dataset(c,'data',dev)
    start=time.perf_counter()
    net=make(c).float().to(dev)
    opt=optimizer(net,c)
    g=groups(stream.train,1024,smooth,dev)
    idx,w=prepare_batch(g,2048,cut,7330,alpha)
    rows=[]
    s=dict(hist=[],norms=[],recent=[],cool=0,scale=1.)
    for i in range(1,cut+1):
        loss=grouped_update(net,opt,g,idx[i-1],w,.004*min(1.,i/20))
    del g,idx,w
    q=evaluate(net,ends,c,dev)
    print('g',k,'pre',round(max(q),2),round(time.perf_counter()-start,2),flush=True)
    rows.append(dict(step=0,loss=loss,ppl=q))
    for i in range(1,801):
        loss,grad=update(net,opt,c,stream,dev,i,s)
        if i%100==0:
            q=evaluate(net,ends,c,dev)
            rows.append(dict(step=i,loss=loss,ppl=q))
            print('g',k,i,round(max(q),3),round(time.perf_counter()-start,2),flush=True)
    with (Path(out)/f'g{k}.json').open('x') as f:
        json.dump(dict(screen_only=True,preset=SCHEDULES[k],seed=7330,config=c,rows=rows,elapsed=time.perf_counter()-start),f,allow_nan=False)
if __name__=='__main__':pilot3(int(sys.argv[1]),sys.argv[2])
