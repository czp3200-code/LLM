"""Distributed spectral step for complete, already synchronized momentum directions.
Reference implementation for equal TP shards. Only the full-rank operator changes here.
"""
import torch
from torch import distributed as dist
from cm_spectral import polar
from cm_matrix_plan import owners,dims
from cm_plan import guard

def global_shapes(local,axes,p):
    guard(len(local)==len(axes)>0,'shape list')
    shapes=[]
    for x,a in zip(local,axes,strict=True):
        guard(x.ndim==2 and x.dtype==torch.float32 and x.device==local[0].device and a in (0,1),'shape/dtype')
        shape=list(x.shape)
        shape[a]*=p
        shapes.append((*shape,a))
    return shapes

def assemble(parts,axis):
    return torch.cat(parts,dim=axis).contiguous()

@torch.no_grad()
def replicated(local,axes,group):
    p=dist.get_world_size(group);r=dist.get_rank(group)
    global_shapes(local,axes,p)
    ans=[]
    # Pack once, so the reference does not pay one collective latency per matrix.
    cols=[x.numel() for x in local]
    inp=torch.cat([x.flatten() for x in local])
    received=[torch.empty_like(inp) for _ in range(p)]
    dist.all_gather(received,inp,group=group)
    split=[x.split(cols) for x in received]
    for i,a in enumerate(axes):
        full=assemble([item[i].view_as(local[i]) for item in split],a)
        ans.append(polar(full).chunk(p,a)[r].clone())
    return ans

@torch.no_grad()
def owned(local,axes,group):
    p=dist.get_world_size(group);r=dist.get_rank(group)
    shapes=global_shapes(local,axes,p)
    assignment,_,_=owners(shapes,p)
    blocks=[[i for i,rank in enumerate(assignment) if rank==j] for j in range(p)]
    chunks=[sum(local[i].numel() for i in indices) for indices in blocks]
    msg=torch.cat([local[i].flatten() for block in blocks for i in block])
    buf=msg.new_empty((p,chunks[r]))                                  # [source,owned part]
    dist.all_to_all_single(buf.view(-1),msg,[chunks[r]]*p,chunks,group=group)
    ret=torch.empty_like(buf)
    start=0
    for i in blocks[r]:
        width=local[i].numel()
        x=assemble([u.reshape_as(local[i]) for u in buf[:,start:start+width].unbind(0)],axes[i])
        q=polar(x)
        for j,z in enumerate(q.chunk(p,axes[i])):
            ret[j,start:start+width].copy_(z.reshape(-1))
        start+=width
    guard(start==chunks[r],'routing sizes')
    back=torch.empty_like(msg)
    dist.all_to_all_single(back,ret.reshape(-1),chunks,[chunks[r]]*p,group=group)
    answer=[None]*len(local)
    start=0
    for block in blocks:
        for i in block:
            width=local[i].numel()
            answer[i]=back[start:start+width].view_as(local[i])
            start+=width
    guard(start==msg.numel(),'inverse routing')
    return answer

@torch.no_grad()
def segmented_gram(x,axis,segments,group):
    """Split along the longer axis. Only an m by m Gram is reduced at segment starts.
    Orientation is based on global dimensions; a local shard may be taller than wide.
    """
    p=dist.get_world_size(group)
    shape=global_shapes([x],[axis],p)[0]
    guard(sum(segments)==5 and all(type(n)==int and n>0 for n in segments),'invalid partition')
    guard(shape[axis]>=shape[1-axis],'short-side shard; use owner or gather')
    z=x.T.contiguous() if axis==0 else x.contiguous()                 # [m,n/p]
    eye=torch.eye(z.size(0),device=z.device,dtype=z.dtype)
    for j,count in enumerate(segments):
        g=z@z.T                                                       # [m,m]
        dist.all_reduce(g,group=group)
        if j==0:
            norm=torch.trace(g).sqrt()+1e-7
            z=z/norm
            g=g/norm.square()
        product=None
        for i in range(count):
            h=3.4445*eye-4.775*g+2.0315*(g@g)                         # [m,m]
            product=h if i==0 else h@product
            if i<count-1:
                g=(h@g)@h.T
                g=.5*(g+g.T)
        z=product@z
    return z.T.contiguous() if axis==0 else z
