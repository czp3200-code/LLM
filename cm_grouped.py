"""Training-only aggregation of repeated short contexts, followed by normal causal updates.
A two-token student sees one probability distribution per context. There is no table in the model.
"""
import torch,numpy as np
from torch.nn import functional as F
from cm_review import require

def groups(ids,v,smooth,device):
    require(v==1024 and len(ids)<3000000,'this dense-label probe is limited to the research fixture')
    z=np.asarray(ids,dtype=np.int64)
    pairs=z[:-1]*v+z[1:]
    hist=np.bincount(pairs,minlength=v*v).reshape(v,v)
    base=(np.bincount(z,minlength=v)+.1)/(len(z)+.1*v)
    types=np.maximum(1,(hist>0).sum(1))[:,None]                   # [V,1]
    prior=(hist+types*base)/(hist.sum(1,keepdims=True)+types)      # [V,V]
    keys,rev,n=np.unique(pairs[:-1],return_inverse=True,return_counts=True)
    labels=np.zeros((len(n),v),dtype=np.float32)
    np.add.at(labels,(rev,z[2:]),1.)
    require(labels.sum()==len(z)-2,'event count')
    for start in range(0,len(n),2048):
        j=slice(start,start+2048)
        target=labels[j]                                           # [K,V]
        mass=smooth*np.count_nonzero(target,axis=1)[:,None]
        target[:]=(target+mass*prior[keys[j]%v])/(n[j,None]+mass)
    require(np.allclose(labels.sum(1),1.,rtol=1e-6),'probabilities')
    a=np.stack([keys//v,keys%v],axis=1)
    return (torch.tensor(a,dtype=torch.long,device=device),
            torch.from_numpy(labels).to(device),torch.tensor(n,dtype=torch.float32,device=device))

def prepare_batch(g,nrows,cap,seed,alpha):
    keys,labels,n=g
    # Importance correction for the chosen proposal; aggregate each context before encoding it.
    gen=torch.Generator(device='cpu').manual_seed(seed+718)
    w=n.cpu().double().pow(alpha)
    proposal=w/w.sum()
    idx=torch.multinomial(proposal,nrows*cap,generator=gen,replacement=True).view(cap,nrows)
    return idx.to(n.device),((n.cpu().double()/n.sum().item())/proposal).float().to(n.device)

def grouped_update(net,opt,g,idx,coeff,rate):
    opt.zero_grad(set_to_none=True)
    keys,labels,n=g
    for grp in opt.param_groups:grp['lr']=grp['mult']*rate
    x=keys.index_select(0,idx)                                     # [K,2]
    h=torch.cat([net.lookup[0](x[:,1]),net.lookup[1](x[:,0])],dim=-1)
    pred=net.head(net.n(h))                                        # [K,V]
    loss=(F.cross_entropy(pred,labels.index_select(0,idx),reduction='none')*coeff[idx]).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    return loss.item()
