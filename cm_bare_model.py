"""Neural-only causal mixer. Every matrix is initialized randomly. No fitted retrieval table."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import LM,RMS

class CausalMixer(nn.Module):
    def __init__(self,d,ff,mix):
        super().__init__()
        self.n=RMS(d,1e-5)
        self.mix=mix
        if mix:
            self.qkv=nn.Linear(d,3*mix,bias=False)
            self.out=nn.Linear(mix,d,bias=False)
            self.an=RMS(d,1e-5)
        if ff:
            self.fc=nn.Linear(d,ff,bias=False)
            self.down=nn.Linear(ff,d,bias=False)
        self.ff=ff
    def forward(self,x):
        b,t,d=x.shape                                             # [B,T,D]
        if self.mix:
            # No positions to peek ahead: ordering comes from the preceding-token channels.
            q,k,v=self.qkv(self.an(x)).view(b,t,3,self.mix//32,32).permute(2,0,3,1,4).unbind(0)
            u=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)  # [B,H,T,32]
            x=x+self.out(u.transpose(1,2).reshape(b,t,self.mix))    # [B,T,D]
        if self.ff:
            x=x+self.down(F.relu(self.fc(self.n(x))).square())      # [B,T,D]
        return x

class ShiftLM(nn.Module):
    def __init__(self,c):
        super().__init__()
        v,d=c['vocab'],c['d']
        self.v=v
        self.widths=c['widths']
        self.lookup=nn.ModuleList(nn.Embedding(v,w) for w in self.widths)
        self.layers=nn.ModuleList(CausalMixer(d,c['ff'],c['mix']) for _ in range(c['layers']))
        self.n=RMS(d,1e-5)
        self.head=nn.Linear(d,v,bias=True)
        for m in self.modules():
            if isinstance(m,nn.Embedding):nn.init.normal_(m.weight,std=.2)
            if isinstance(m,nn.Linear):
                nn.init.normal_(m.weight,std=.02 if m is self.head else .45/math.sqrt(m.in_features))
                if m.bias is not None:nn.init.zeros_(m.bias)
    def forward(self,x,y=None):
        fields=[]
        for j,e in enumerate(self.lookup):
            z=e(x)                                                 # [B,T,width_j]
            fields.append(z if j==0 else F.pad(z,(0,0,j,0))[:,:x.size(1)]) # shift within row
        h=torch.cat(fields,-1)                                     # [B,T,D]
        for layer in self.layers:h=layer(h)
        logits=self.head(self.n(h))                                # [B,T,V]
        return logits if y is None else F.cross_entropy(logits.float().flatten(0,1),y.flatten())

def make(c):
    return LM(c) if c['kind']=='base' else ShiftLM(c)

def optimizer(net,c):
    if c['kind']=='base':
        groups=[dict(params=[p for p in net.parameters() if (p.ndim>=2)==decay],weight_decay=c['wd'] if decay else 0.,mult=1.) for decay in (True,False)]
    else:
        groups=[]
        for name,scale,params in [('emb',c['emb'],list(net.lookup.parameters())),
                                   ('head',c['head'],list(net.head.parameters())),
                                   ('other',1.,list(net.layers.parameters())+list(net.n.parameters()))]:
            for decay in (True,False):
                items=[v for v in params if (v.ndim>=2)==decay]
                if items:groups.append(dict(params=items,weight_decay=c['wd'] if decay else 0.,mult=scale))
    return torch.optim.AdamW(groups,lr=c['lr'],betas=(.9,.95),eps=1e-8,fused=False,foreach=False)
