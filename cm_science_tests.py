import math, unittest
from cm_science_score import aggregate,summarize

class ScienceTests(unittest.TestCase):
    def test_partition(self):
        r=aggregate([1.,2.,3.,4.],['math','term','prose','math'],[True,False,True,False])
        self.assertEqual(r['total']['n'],4)
        self.assertEqual(r['total']['sum_nll'],10)
        self.assertAlmostEqual(r['total']['ppl'],math.exp(2.5))
        self.assertEqual(r['classes']['math']['nll'],2.5)
        self.assertEqual(r['classes']['unclassified']['n'],0)
        self.assertEqual(r['long_range']['True']['nll'],2.)
        self.assertEqual(r['total']['quantiles']['0.95'],4.)
    def test_rejections(self):
        for a,b,c in [([1],[],[True]),([1],['bad'],[True]),([1],['math'],[1]),
                      ([float('nan')],['math'],[True]),([-1],['math'],[True]),([],[],[])]:
            with self.assertRaises(ValueError):aggregate(a,b,c)
    def test_weighted(self):
        r=aggregate([1.,1.,1.,5.],['math']*3+['term'],[False]*4)
        self.assertEqual(r['total']['nll'],2.)
        self.assertNotAlmostEqual(r['total']['ppl'],(math.exp(1)+math.exp(5))/2)

if __name__=='__main__':unittest.main(verbosity=2)
