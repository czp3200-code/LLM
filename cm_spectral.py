"""Spectral ablation. FP32 quintic polar iterations on hidden matrices only."""
import math
import torch

@torch.no_grad()
def polar(v,n=5):
    t=v.shape[0]>v.shape[1]
    x=(v.T if t else v).float()
    x=x/(x.norm()+1e-7)
    for _ in range(n):
        a=x@x.T
        x=3.4445*x+(-4.775*a+2.0315*(a@a))@x
    return x.T if t else x

class Mixed:
    def __init__(self,net,c,period=1,rate=1.):
        left=[];right=[];mat=[]
        for name,p in net.named_parameters():
            if p.ndim==2 and 'layers.' in name:mat.append(p)
            elif 'lookup.' in name or 'embed_tokens' in name:left.append(p)
            else:right.append(p)
        self.adam=torch.optim.AdamW([dict(params=left,mult=c['emb']),dict(params=right,mult=c['head'])],
                   lr=c['lr'],weight_decay=c['wd'],betas=(.9,.95),foreach=False)
        self.group=dict(params=mat,mult=rate,lr=c['lr'])
        self.param_groups=self.adam.param_groups+[self.group]
        self.velocity={v:torch.zeros_like(v) for v in mat}
        self.period=period
        self.n=0
        self.decay=c['wd']
    def zero_grad(self,set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.group['params']:p.grad=None
    @torch.no_grad()
    def step(self):
        self.adam.step()
        lr=self.group['lr']
        for p in self.group['params']:
            if p.grad is None:continue
            v=self.velocity[p]
            g=p.grad
            u=g+.95*v.mul_(.95).add_(g)
            if self.n%self.period==0:
                step=polar(u)*(.2*math.sqrt(max(v.shape)))
            else:
                step=.2*u.sign()
            p.mul_(1.-self.decay*lr).add_(step,alpha=-lr)
        self.n+=1
