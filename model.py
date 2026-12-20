"""[B,T] ids. D=width, A=query heads, K=KV heads, H=D/A, F=intermediate."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

class RMS(nn.Module):
    def __init__(self,d,eps):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(d,dtype=torch.float32)) # [D]
        self.eps=eps
    def forward(self,x):
        z=x.float()                                               # [B,T,D]
        r=(z.square().mean(-1,keepdim=True)+self.eps).rsqrt()    # [B,T,1]
        return ((z*r)*self.weight.float()).to(x.dtype)            # [B,T,D]

def rotate(x,cs,sn):
    a,b=x.chunk(2,dim=-1)                                         # 2*[B,A or K,T,H/2]
    return x*cs+torch.cat((-b,a),-1)*sn                           # [B,A or K,T,H]

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c['d']
        self.a,self.k=c['heads'],c['kv']
        self.h=d//self.a
        assert d%self.a==0 and self.a%self.k==0 and not self.h%2
        self.theta=c['theta']
        self.q_proj=nn.Linear(d,d,bias=False)                     # [D,D]
        self.k_proj=nn.Linear(d,self.k*self.h,bias=False)         # [KH,D]
        self.v_proj=nn.Linear(d,self.k*self.h,bias=False)         # [KH,D]
        self.o_proj=nn.Linear(d,d,bias=False)                     # [D,D]
    def forward(self,x):
        b,t,d=x.shape                                             # [B,T,D]
        q=self.q_proj(x).view(b,t,self.a,self.h).transpose(1,2)   # [B,A,T,H]
        k=self.k_proj(x).view(b,t,self.k,self.h).transpose(1,2)   # [B,K,T,H]
        v=self.v_proj(x).view(b,t,self.k,self.h).transpose(1,2)   # [B,K,T,H]
        j=torch.arange(0,self.h,2,device=x.device,dtype=torch.float32) # [H/2]
        pos=torch.arange(t,device=x.device,dtype=torch.float32)   # [T]
        phi=torch.outer(pos,1.0/(self.theta**(j/self.h)))         # [T,H/2]
        a=torch.cat((phi,phi),-1)[None,None]                      # [1,1,T,H]
        cs,sn=a.cos().to(q.dtype),a.sin().to(q.dtype)             # [1,1,T,H]
        q=rotate(q,cs,sn)                                         # [B,A,T,H]
        k=rotate(k,cs,sn).repeat_interleave(self.a//self.k,1)     # [B,A,T,H]
        v=v.repeat_interleave(self.a//self.k,1)                   # [B,A,T,H]
        z=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True) # [B,A,T,H]
        return self.o_proj(z.transpose(1,2).reshape(b,t,d))       # [B,T,D]

class MLP(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.gate_proj=nn.Linear(d,f,bias=False)                  # [F,D]
        self.up_proj=nn.Linear(d,f,bias=False)                    # [F,D]
        self.down_proj=nn.Linear(f,d,bias=False)                  # [D,F]
    def forward(self,x):
        z=F.silu(self.gate_proj(x))*self.up_proj(x)               # [B,T,F]
        return self.down_proj(z)                                 # [B,T,D]

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.input_layernorm=RMS(c['d'],c['eps'])
        self.self_attn=Attention(c)
        self.post_attention_layernorm=RMS(c['d'],c['eps'])
        self.mlp=MLP(c['d'],c['ff'])
    def forward(self,x):
        x=x+self.self_attn(self.input_layernorm(x))              # [B,T,D]
        return x+self.mlp(self.post_attention_layernorm(x))      # [B,T,D]

class Decoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.embed_tokens=nn.Embedding(c['vocab'],c['d'])          # [V,D]
        self.layers=nn.ModuleList(Block(c) for _ in range(c['layers']))
        self.norm=RMS(c['d'],c['eps'])
        self.recompute=c['recompute']
    def forward(self,ids):
        h=self.embed_tokens(ids)                                 # [B,T,D]
        for block in self.layers:
            if self.training and self.recompute:
                h=checkpoint(block,h,use_reentrant=False)         # [B,T,D]
            else:
                h=block(h)                                       # [B,T,D]
        return self.norm(h)                                      # [B,T,D]

class LM(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.model=Decoder(c)
        self.lm_head=nn.Linear(c['d'],c['vocab'],bias=False)      # [V,D]
        self.chunk=c['ce_chunk']
        with torch.no_grad():
            for n,p in self.named_parameters():
                if p.ndim>1:
                    s=0.02/math.sqrt(2*c['layers']) if n.endswith(('o_proj.weight','down_proj.weight')) else 0.02
                    nn.init.normal_(p,mean=0.,std=s)             # [out,in]
    def part(self,h,y):
        z=self.lm_head(h).float()                                # [C,V]
        return F.cross_entropy(z,y,reduction='sum')               # []
    def forward(self,x,y=None):
        h=self.model(x)                                          # [B,T,D]
        if y is None: return self.lm_head(h)                     # [B,T,V]
        h=h.flatten(0,1)                                         # [BT,D]
        y=y.reshape(-1)                                          # [BT]
        if not self.chunk: return self.part(h,y)/y.numel()       # []
        loss=torch.zeros((),device=x.device,dtype=torch.float32)
        for u,v in zip(h.split(self.chunk),y.split(self.chunk)):
            term=checkpoint(self.part,u,v,use_reentrant=False) if self.training else self.part(u,v) # []
            loss=loss+term                                       # []
        return loss/y.numel()                                    # []

