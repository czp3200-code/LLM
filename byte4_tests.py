import unittest
import torch
from byte4 import Net,batch,route,ARMS
torch.set_num_threads(1)
class CausalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.cost=[[1. if c==97 else 9. for c in range(256)] for _ in range(257)]
    def test_density(self):
        self.assertEqual(route(b'a'*17,'learn',self.cost),[0,8,16])
        self.assertEqual(route(b'z'*17,'learn',self.cost),list(range(0,17,2)))
    def test_every_prefix(self):
        for arm in ARMS:
            m=Net(arm)
            def output(s):
                x,y,e,ix=batch([s],arm,self.cost)
                with torch.no_grad():return m(x,e,ix)
            s=b'abcdefghijzzaaaaaaaa12345'
            full=output(s)
            for t in range(len(s)):
                altered=s[:t]+b'a'*(len(s)-t+7)
                torch.testing.assert_close(full[:,:t+1],output(altered)[:,:t+1],rtol=1e-4,atol=1e-5)
    def test_padded_batch(self):
        for a in ARMS:
            m=Net(a)
            def one(rows):
                x,y,e,ix=batch(rows,a,self.cost)
                return m(x,e,ix)[0,:7]
            torch.testing.assert_close(one([b'abcdefg']),one([b'abcdefg',b'z'*90]),rtol=1e-4,atol=1e-5)
    def test_global_encoder_gradient(self):
        x,y,e,ix=batch([b'aaaazzzzaa'], 'learn',self.cost)
        m=Net('learn')
        m(x,e,ix)[:,-1].sum().backward()
        self.assertGreater(m.enc.weight.grad.norm(),0)
        self.assertGreater(m.global_layer.linear1.weight.grad.norm(),0)
if __name__=='__main__':unittest.main()
