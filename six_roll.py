"""Compile local source in a private temporary directory. CPU FP32 only."""
import ctypes,subprocess,tempfile
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(None)
def lib():
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'roll.so'
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(so)],check=True)
        obj=ctypes.CDLL(str(so))
        for fn,n in [(obj.scan,4),(obj.back,5)]:
            fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*n
            fn.restype=None
        return obj
class Roll(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,s,local):
        if h.ndim!=3 or h.size(-1)!=32 or s.shape!=(2,32) or h.shape!=local.shape or not 0<h.numel()<2**31-1024:
            raise ValueError('shape')
        if any(t.device.type!='cpu' or t.dtype!=torch.float32 or t.layout!=torch.strided for t in (h,s,local)):
            raise ValueError('CPU float32 required')
        h,s,local=[t.contiguous() for t in (h,s,local)]
        out=torch.empty_like(h)
        lib().scan(*h.shape[:2],*[t.data_ptr() for t in (h,s,local,out)])
        ctx.save_for_backward(h,s)
        return out
    @staticmethod
    def backward(ctx,grad):
        h,s=ctx.saved_tensors
        grad=grad.contiguous()
        dh=torch.empty_like(h);ds=torch.zeros_like(s)
        lib().back(*h.shape[:2],*[t.data_ptr() for t in (h,s,grad,dh,ds)])
        return dh,ds,grad
