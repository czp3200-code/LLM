import torch,unittest
from six_route import Sparse,Roll,batch,rolling,domain_rate
from six_head import weights
torch.set_num_threads(1)
class TestSix(unittest.TestCase):
    def test_backward(self):
        for t in [1,8,31,32,173,933]:
            torch.manual_seed(t)
            h=torch.randn(3,t,32,requires_grad=True);s=torch.randn(2,32,requires_grad=True)
            local=torch.randn_like(h,requires_grad=True)
            a=local+rolling(h,8)*s[0]+rolling(h,32)*s[1]
            b=Roll.apply(h,s,local)
            torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
            g=torch.randn_like(a)
            x,y=(torch.autograd.grad(z,(h,s,local),g) for z in (a,b))
            for l,r in zip(x,y):torch.testing.assert_close(l,r,atol=2e-4,rtol=1e-4)
    def test_model(self):
        torch.manual_seed(11)
        x,y=batch([b'abc'*15,b'12345'*16])
        m=Sparse('original')
        with torch.no_grad():m.scales.fill_(.3)
        pred=m(x,y!=-100)[0]
        for a in ('packed','fused'):
            m.variant=a
            torch.testing.assert_close(m(x,y!=-100)[0],pred,rtol=1e-5,atol=1e-5)
    def test_causal(self):
        m=Sparse('domain')
        s=bytes(range(80))
        def f(row):
            x,y=batch([row]);return m(x,y!=-100)
        with torch.no_grad():
            a,_,b,_=f(s)
            for i in range(len(s)):
                z,_,fire,_=f(s[:i]+b'23'*60)
                torch.testing.assert_close(a[:i+1],z[:i+1],atol=2e-5,rtol=2e-4)
                self.assertTrue(torch.equal(b[:,:i+1],fire[:,:i+1]))
    def test_weights(self):
        n=torch.randn(3,64)
        q=torch.randn(3,64)
        a=weights(n,q)
        for t in range(64):
            z=q.clone();z[:,t:]=100
            torch.testing.assert_close(a[:,t],weights(n,z)[:,t])
    def test_domain(self):
        r=domain_rate(torch.tensor([list(b'9'*50),list(b'('*50),list(b'a'*50)]))
        self.assertTrue(r[0,-1]>r[1,-1]>r[2,-1])
    def test_type(self):
        x=torch.zeros(1,5,32,dtype=torch.float64)
        with self.assertRaises(ValueError):Roll.apply(x,x[0,:2],x)
if __name__=='__main__':unittest.main()
