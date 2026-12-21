import unittest,torch
from five_route import Router,rolling,batch
from five_head import mix
torch.set_num_threads(1)
class Five(unittest.TestCase):
    def test_prefix(self):
        for arm in ('route','slow','multi'):
            torch.manual_seed(7421)
            m=Router(arm)
            with torch.no_grad():
                m.scales.fill_(.4)
                def predict(rows):
                    x,y=batch(rows)
                    logits,_,fire,_=m(x,y!=-100)
                    return logits[0],fire[0]
                s=bytes(range(65))
                a,b=predict([s])
                for i in range(len(s)):
                    z,f=predict([s[:i]+b'a'*(70-i),b'b'*90])
                    torch.testing.assert_close(z[:i+1],a[:i+1],atol=2e-5,rtol=1e-4)
                    self.assertTrue(torch.equal(f[:i+1],b[:i+1]))
    def test_unpenalized(self):
        m=Router('multi')
        x,y=batch([b'first second third'*4])
        logits,_,_,_=m(x,y!=-100)
        torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten()).backward()
        self.assertGreater(m.router.weight.grad.norm(),0.)
        self.assertTrue((m.scales.grad.norm(dim=1)>0).all())
    def test_scales(self):
        x=torch.arange(60).float().view(1,60,1)
        for n in (8,32):
            z=rolling(x,n)
            for j in range(60):self.assertAlmostEqual(float(z[0,j]),float(x[:,max(0,j+1-n):j+1].mean()))
    def test_mixture(self):
        gate=torch.tensor([[2.]],requires_grad=True)
        q=mix(torch.tensor([[.6,.4]]).log(),gate,torch.tensor([[0.,1.]]))
        torch.testing.assert_close(q.exp().sum(),torch.tensor(1.))
        q.sum().backward()
        self.assertTrue(torch.isfinite(gate.grad).all())
    def test_guard(self):
        from five_guard import guard
        prob=torch.tensor([.5,.5,0.])
        flag=prob.bool()
        n=torch.tensor([.2,.1,.7]).log()
        for prev in (0,2):
            out=guard(n,torch.tensor(prev),torch.arange(3),flag,prob)
            torch.testing.assert_close(out.exp().sum(),torch.tensor(1.))
            if prev==2:torch.testing.assert_close(out,n)
            else:torch.testing.assert_close(out.exp(),.25*n.exp()+.75*prob)
    def test_static_full_matches_target(self):
        from five_predict import distribution
        from five_guard import guard
        neural=torch.randn(6,4).log_softmax(1)
        last=torch.tensor([2,1,0,2])
        tab=torch.tensor([[0.,.3,.2,.5],[0.,.4,.4,.2],[0.,.8,.1,.1]])
        flag=torch.tensor([False,True,False,True])
        prob=flag.float()/2
        prev=torch.tensor([1,2,3,0,1,3])
        t=torch.tensor([0,1,2,3,1,2])
        full=distribution(neural,prev,tab,last,flag,prob)
        short=guard(mix(neural[torch.arange(6),t],torch.zeros(6),tab[last[prev],t]),prev,t,flag,prob)
        torch.testing.assert_close(full.exp().sum(1),torch.ones(6))
        torch.testing.assert_close(full[torch.arange(6),t],short)
if __name__=='__main__':unittest.main()
