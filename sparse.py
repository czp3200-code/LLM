"""Bounded train-only sparse count index for larger vocabularies. No V^2 dense allocation."""
import argparse, json, time
from pathlib import Path
import numpy as np
from ckpt import hashfile

def table(keys,v):
    runs,freq=np.unique(keys,return_counts=True)
    ctx,first,types=np.unique(runs//v,return_index=True,return_counts=True)
    totals=np.add.reduceat(freq,first)
    return (runs,freq,ctx,types,totals)
def search(keys,vals,q,missing=0):
    j=np.minimum(np.searchsorted(keys,q),len(keys)-1)
    return np.where(keys[j]==q,vals[j],missing)
def mix(tab,v,c,y,base):
    k,n,ctx,t,z=tab
    num=search(k,n,c*v+y)
    count=search(ctx,z,c)
    kind=search(ctx,t,c,1)
    return (num+kind*base)/(count+kind)
class Sparse:
    def __init__(self,x,v):
        x=x.astype(np.int64)
        if len(x)<3 or v>65536 or x.min()<0 or x.max()>=v: raise ValueError('range')
        self.v=v
        self.u=(np.bincount(x,minlength=v)+.1)/(len(x)+v*.1)
        two=x[:-1]*v+x[1:]                                      # [N-1]
        self.b=table(two,v)
        self.t=table(two[:-1]*v+x[2:],v)
    def score(self,x,y):
        x=x.astype(np.int64)
        y=y.astype(np.int64)
        b=mix(self.b,self.v,x,y,self.u[y])                        # [B,T]
        ctx=x[:,:-1]*self.v+x[:,1:]                              # [B,T-1]
        b[:,1:]=mix(self.t,self.v,ctx,y[:,1:],b[:,1:])
        return b
    def bytes(self):return sum(j.nbytes for j in [self.u,*self.b,*self.t])
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=Path('data'))
    ap.add_argument('--limit',type=int,default=4000000)
    ap.add_argument('--compare',action='store_true')
    a=ap.parse_args()
    meta=json.loads((a.data/'meta.json').read_text())
    assert 3<=a.limit<=4000000
    for n in ('train.bin','valid.bin'):
        if hashfile(a.data/n)!=meta['sha256'][n]:raise ValueError(n)
    tr=np.memmap(a.data/'train.bin',dtype='<u4',mode='r')[:a.limit]
    val=np.memmap(a.data/'valid.bin',dtype='<u4',mode='r')[:16385].astype(np.int64)
    x=val[:-1].reshape(-1,128)
    y=val[1:].reshape(-1,128)
    t=time.perf_counter()
    sp=Sparse(tr,meta['vocab'])
    build=time.perf_counter()-t
    q=sp.score(x,y)
    print('index',len(tr),sp.bytes(),build,'PPL',np.exp(-np.log(q).mean()))
    if a.compare:
        if meta['vocab']>1024: raise ValueError('dense oracle for fixture only')
        from cm import Count3
        p=Count3(tr,meta['vocab']).score(x,y)
        np.testing.assert_allclose(q,p,rtol=0,atol=1e-12)
        print('dense-sparse max error',np.abs(p-q).max())
if __name__=='__main__':main()

