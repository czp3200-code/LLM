"""Causal variant with cached rotary constants, narrower QKV and a local lag embedding."""
import torch
from torch.nn import functional as F
from cm_bare_model import ShiftLM

class RotaryShift(ShiftLM):
    def __init__(self,c):
        super().__init__(c)
        pos=torch.arange(c['seq'],dtype=torch.float32)[:,None]          # [T,1]
        phase=pos/(10000.**(torch.arange(16,dtype=torch.float32)/16))   # [T,16]
        self.register_buffer('cos',phase.cos()[None,None],persistent=False)
        self.register_buffer('sin',phase.sin()[None,None],persistent=False)
        self.strength=c['scale']
    def spin(self,x):
        a,b=x.chunk(2,dim=-1)                                          # [B,H,T,16]
        cs=self.cos[:,:,:x.size(2)].to(x.dtype)
        sn=self.sin[:,:,:x.size(2)].to(x.dtype)
        return torch.cat((a*cs-b*sn,a*sn+b*cs),-1)
    def forward(self,x,y=None):
        b,t=x.shape
        fields=[]
        for j,e in enumerate(self.lookup):
            h=e(x)                                                      # [B,T,dj]
            fields.append(h if not j else F.pad(h,(0,0,j,0))[:,:t])
        z=torch.cat(fields,-1)*self.strength                            # [B,T,D]
        for m in self.layers:
            q,k,v=m.qkv(m.an(z)).view(b,t,3,m.mix//32,32).permute(2,0,3,1,4).unbind(0)
            a=F.scaled_dot_product_attention(self.spin(q),self.spin(k),v,is_causal=True,dropout_p=0.)
            z=z+m.out(a.transpose(1,2).reshape(b,t,m.mix))
            if m.ff:z=z+m.down(F.relu(m.fc(m.n(z))).square())
        u=self.head(self.n(z))                                         # [B,T,V]
        return u if y is None else F.cross_entropy(u.float().flatten(0,1),y.flatten())
