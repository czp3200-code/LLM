import unittest,copy
from joint_raw_audit import gate,paired
from joint_feedback import Multi
from vocab_tests import fixture

class RawTests(unittest.TestCase):
    def test_domain_veto(self):
        x={'zh':{'tokens':100},'en':{'tokens':100}}
        y={'zh':{'tokens':50},'en':{'tokens':101}}
        p={'1':[{'zh':5,'en':4},{'zh':2,'en':4.01}]}
        self.assertEqual(gate({'base':x,'both':y},p,list(x)),['length en','BPB 1 en'])
        p['1'][1]['en']=4
        y['en']['tokens']=100
        self.assertFalse(gate({'base':x,'both':y},p,list(x)))
    def test_raw_order(self):
        a=[dict(raw=str(i).zfill(64),step=i,bytes=40,tokens=12,loss=2,lr=.003,grad=1) for i in range(1,101)]
        b=copy.deepcopy(a)
        b[0]['tokens']=20
        paired(a,b)
        b[9]['raw']=b[8]['raw']
        with self.assertRaises(ValueError):paired(a,b)
    def test_context(self):
        v=Multi(fixture(),[{260:30},{}]).fit(['12345678ab']*10)
        self.assertEqual({len(k) for k in v.context},{2,4,8})
        self.assertLess(v.history_cost(260,b'12345678'),v.history_cost(260,b'00000000'))
        for s in ['12345678abc','\t🙂\r\n','<s>中文', 'a  b']:
            self.assertEqual(v.decode(v.encode(s)),s)
if __name__=='__main__':unittest.main()
