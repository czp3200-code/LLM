"""Dropless routed and shared experts, causal window attention, and a reference EP transport.
This module does not launch a cluster. Scaling plans use meta tensors. Tests use reduced shapes.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.utils.checkpoint import checkpoint
from model import Attention,rotate,RMS,MLP

def window_sdpa(q,k,v,window,tile):
    """[B,A,T,H], causal window counts the current key. Never allocate T by T for local layers."""
    if window<1 or tile<1:raise ValueError('window and tile must be positive')
    t=q.size(2)
    if window>=t:return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
    out=[]
    for start in range(0,t,tile):
        stop=min(t,start+tile)
        left=max(0,start-window+1)
        j=torch.arange(start,stop,device=q.device)[:,None]        # [tile,1]
        i=torch.arange(left,stop,device=q.device)[None,:]          # [1,keys]
        keep=(i<=j)&(i>j-window)                                 # [tile,keys] True = allowed
        out.append(F.scaled_dot_product_attention(q[:,:,start:stop],k[:,:,left:stop],
                    v[:,:,left:stop],attn_mask=keep,dropout_p=0.))
    return torch.cat(out,2)                                       # [B,A,T,H]

class WindowAttention(Attention):
    def __init__(self,c):
        super().__init__(c)
        self.window,self.tile=c['window'],c['tile']
    def forward(self,x):
        b,t,d=x.shape
        q=self.q_proj(x).reshape(b,t,self.a,self.h).transpose(1,2) # [B,A,T,H]
        k=self.k_proj(x).reshape(b,t,self.k,self.h).transpose(1,2) # [B,K,T,H]
        v=self.v_proj(x).reshape(b,t,self.k,self.h).transpose(1,2)
        j=torch.arange(0,self.h,2,dtype=torch.float32,device=x.device)
        p=torch.arange(t,dtype=torch.float32,device=x.device)
        phase=torch.outer(p,1./(self.theta**(j/self.h)))           # [T,H/2]
        rot=torch.cat((phase,phase),-1)[None,None]                 # [1,1,T,H]
        co,si=rot.cos().to(q.dtype),rot.sin().to(q.dtype)
        q=rotate(q,co,si)
        k=rotate(k,co,si).repeat_interleave(self.a//self.k,1)
        v=v.repeat_interleave(self.a//self.k,1)
        h=window_sdpa(q,k,v,self.window,self.tile)                 # [B,A,T,H]
        return self.o_proj(h.transpose(1,2).reshape(b,t,d))

def owned_forward(x,local_ids,experts):
    """Evaluate only selected expert rows. Empty ranks retain their autograd edge."""
    if not len(x):return x*1.
    order=local_ids.argsort(stable=True)                           # [routes]
    grouped=x.index_select(0,order)                               # [routes,D]
    sizes=torch.bincount(local_ids,minlength=len(experts)).tolist()
    if len(sizes)!=len(experts):raise ValueError('unowned route')
    ys=[m(z) for m,z in zip(experts,grouped.split(sizes),strict=True) if len(z)]
    return torch.cat(ys,0).index_select(0,order.argsort()).to(x.dtype)

def layout(x,ids,per_rank,group_size):
    flat=ids.reshape(-1)                                          # [tokens*k]
    order=flat.argsort(stable=True)
    routed=x.index_select(0,order//ids.shape[1])                  # [tokens*k,D]
    labels=flat.index_select(0,order)
    sizes=torch.bincount(labels//per_rank,minlength=group_size)
    return routed,labels%per_rank,sizes,order.argsort()

def exchange(x,ids,experts,group):
    """Token dispatch and reverse exchange. The two feature transfers are differentiable.
    Replicated router/shared parameters require gradient synchronization in the outer trainer.
    """
    size=dist.get_world_size(group)
    send,labels,splits,inverse=layout(x,ids,len(experts),size)
    if torch.is_autocast_enabled(x.device.type):
        send=send.to(torch.get_autocast_dtype(x.device.type))       # BF16 policy: two bytes per feature
    recv_splits=torch.empty_like(splits)
    dist.all_to_all_single(recv_splits,splits,group=group)
    a,b=splits.tolist(),recv_splits.tolist()
    received=send.new_empty((sum(b),x.size(1)))                   # [incoming,D]
    rlabels=labels.new_empty((sum(b),))
    dist.all_to_all_single(rlabels,labels,b,a,group=group)
    states=all_to_all_single(received,send.contiguous(),b,a,group)
    computed=owned_forward(states,rlabels,experts)
    back=all_to_all_single(torch.empty_like(send),computed.contiguous(),a,b,group)
    return back.index_select(0,inverse)                            # [tokens*k,D]

class Experts(nn.Module):
    def __init__(self,c,ep_group=None):
        super().__init__()
        self.group=ep_group
        self.n,self.k=c['experts'],c['top_k']
        size=1 if ep_group is None else dist.get_world_size(ep_group)
        if self.n%size or not 1<=self.k<=self.n or c['shared']!=1:raise ValueError('invalid routing shape')
        self.rate,self.bound=c['router_bias_rate'],c['router_bias_bound']
        self.router=nn.Linear(c['d'],self.n,bias=False,dtype=torch.float32)
        self.register_buffer('correction',torch.zeros(self.n,dtype=torch.float32))
        self.shared=MLP(c['d'],c['expert_ff'])
        self.routed=nn.ModuleList(MLP(c['d'],c['expert_ff']) for _ in range(self.n//size))
    def select(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            scores=F.linear(x.float(),self.router.weight.float()).sigmoid()  # [tokens,E]
            # Correction affects only selection. Stable ranking resolves equal scores by expert ID.
            ids=torch.argsort(scores.detach()+self.correction,dim=1,descending=True,stable=True)[:,:self.k]
            w=scores.gather(1,ids).clamp_min(1e-12)                          # [tokens,k]
            w=w/w.sum(1,keepdim=True)
        return ids,w
    def forward(self,h):
        x=h.reshape(-1,h.size(-1))                                           # [tokens,D]
        ids,w=self.select(x)
        if self.group is None:
            rows=x.repeat_interleave(self.k,0)                               # [tokens*k,D]
            yy=owned_forward(rows,ids.flatten(),self.routed)
        else:yy=exchange(x,ids,self.routed,self.group)
        combined=(yy.view(len(x),self.k,-1).float()*w.unsqueeze(-1)).sum(1) # [tokens,D]
        y=self.shared(x)+combined.to(x.dtype)
        counts=torch.bincount(ids.flatten(),minlength=self.n)               # [E], no state mutation
        return y.view_as(h),counts
    @torch.no_grad()
    def rebalance(self,counts):
        """Call once after a successful optimizer update with global counts for this layer."""
        x=counts.to(device=self.correction.device,dtype=torch.float32)
        if x.shape!=self.correction.shape or not torch.isfinite(x).all() or x.min()<0 or x.sum()<=0:
            raise ValueError('invalid global counts')
        self.correction.add_(self.rate*torch.sign(x.mean()-x)).clamp_(-self.bound,self.bound)

class HybridBlock(nn.Module):
    def __init__(self,c,i,ep_group=None):
        super().__init__()
        self.input_layernorm=RMS(c['d'],c['eps'])
        self.post_attention_layernorm=RMS(c['d'],c['eps'])
        self.self_attn=(Attention if i%c['period']==c['global_offset'] else WindowAttention)(c)
        self.is_sparse=i%c['period']!=c['dense_offset']
        self.mlp=Experts(c,ep_group) if self.is_sparse else MLP(c['d'],c['ff'])
    def forward(self,h):
        h=h+self.self_attn(self.input_layernorm(h))                           # [B,T,D]
        z=self.post_attention_layernorm(h)
        if self.is_sparse:
            y,count=self.mlp(z)
            return h+y,count
        return h+self.mlp(z),h.new_empty((0,),dtype=torch.int64)

class HybridLM(nn.Module):
    """Reference architecture. With ep_group=None all experts are present. Never a PP launcher."""
    def __init__(self,c,ep_group=None):
        super().__init__()
        self.config=dict(c)
        self.embed=nn.Embedding(c['vocab'],c['d'])
        self.layers=nn.ModuleList(HybridBlock(c,i,ep_group) for i in range(c['layers']))
        self.norm=RMS(c['d'],c['eps'])
        self.head=nn.Linear(c['d'],c['vocab'],bias=False)
        self.recompute=c['recompute']
        self.chunk=c['ce_chunk']
        for name,p in self.named_parameters():
            if p.ndim>1 and not p.is_meta:
                sd=.02/math.sqrt(2*c['layers']) if name.endswith(('o_proj.weight','down_proj.weight')) else .02
                nn.init.normal_(p,0.,sd)
    def loss_part(self,x,y):
        return F.cross_entropy(self.head(x).float(),y,reduction='sum')        # []
    def forward(self,ids,labels=None):
        x=self.embed(ids)                                                    # [B,T,D]
        counts=[]
        recompute=self.training and self.recompute
        for m in self.layers:
            x,n=checkpoint(m,x,use_reentrant=False) if recompute else m(x)
            if m.is_sparse:counts.append(n)
        counts=torch.stack(counts)                                           # [sparse layers,E]
        x=self.norm(x)
        if labels is None:return self.head(x),counts                         # [B,T,V]
        h=x.flatten(0,1)                                                     # [BT,D]
        target=labels.flatten()                                              # [BT]
        loss=h.new_zeros((),dtype=torch.float32)
        for u,v in zip(h.split(self.chunk or len(h)),target.split(self.chunk or len(h)),strict=True):
            term=checkpoint(self.loss_part,u,v,use_reentrant=False) if recompute else self.loss_part(u,v)
            loss=loss+term
        return loss/target.numel(),counts
    @torch.no_grad()
    def update_bias(self,counts,global_group=None):
        """One count update per optimizer commit. Reduce over all token sources, not over pipeline stages."""
        parts=[m.mlp for m in self.layers if m.is_sparse]
        if not self.training:raise ValueError('evaluation must be read-only')
        counts=counts.clone()
        if global_group is None and any(m.group is not None for m in parts):
            raise ValueError("distributed feedback requires token-source group")
        if global_group is not None:dist.all_reduce(counts,group=global_group)
        if counts.shape!=(len(parts),parts[0].n) or counts.dtype!=torch.int64 or counts.min()<0:
            raise ValueError('bad histogram')
        totals=counts.sum(1)
        if totals.min()<=0 or not torch.all(totals==totals[0]):raise ValueError('lost routes')
        for m,cnt in zip(parts,counts,strict=True):m.rebalance(cnt)

