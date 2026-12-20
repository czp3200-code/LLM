"""Independent score export in an empty working directory with only validation inputs and weights."""
import torch, json, numpy as np
from model import LM
from safetensors.torch import load_file

@torch.inference_mode()
def score():
    spec=json.load(open('jobs.json'))
    torch.set_num_threads(spec['threads'])
    torch.use_deterministic_algorithms(True)
    data={'center':np.fromfile('valid.bin','<u4')[20480:20480+16385].reshape(1,16385)}
    for key in spec['books']:
        data[key]=np.fromfile(key+'.bin','<u4').reshape(4,4097)
    result=[]
    for job in spec['jobs']:
        net=LM(job['cfg']).to(dtype=torch.float32,device='cpu').eval()
        net.load_state_dict(load_file(job['weights']),strict=True)
        metrics={}
        for name,a in data.items():
            ids=torch.tensor(a.astype('int64'),dtype=torch.int64,device='cpu')   # [4,4097] or [1,16385]
            xs=ids[:,:-1].reshape(8,16,128)
            ys=ids[:,1:].reshape(8,16,128)
            total=[];correct=0
            for x,y in zip(xs,ys,strict=True):
                pred=net(x)                                                     # [16,128,1024]
                correct+=int((pred.argmax(-1)==y).sum())
                nll=torch.nn.functional.cross_entropy(pred.reshape(-1,1024),y.reshape(-1),reduction='none')
                total.append(nll.double())                                      # [2048]
            v=torch.cat(total).reshape(4,4096).mean(1)
            metrics[name]=dict(nll=v.tolist(),ppl=float(v.mean().exp()),n=ys.numel(),correct=correct)
        result.append(metrics)
    print(json.dumps(result,allow_nan=False))
if __name__=='__main__':score()
