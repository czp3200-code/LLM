"""CPU four-arm schedule; original training schedule remains unchanged."""
import math
import unittest

def wsd(c, step):
    warm, end = c['warm'], c['steps']
    decay = end // 5
    stable_end = end - decay
    if not (0 < warm < stable_end < end and 0 <= c['min_ratio'] <= 1
            and math.isfinite(c['lr']) and c['lr'] > 0 and 1 <= step <= end):
        raise ValueError('invalid WSD schedule')
    if step <= warm:
        return c['lr'] * step / warm
    if step <= stable_end:
        return c['lr']
    return c['lr'] * (1 - (1-c['min_ratio']) * (step-stable_end)/decay)

class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(warm=40, steps=1000, lr=.005, min_ratio=.1)
    def test_boundaries(self):
        for step, ratio in [(1,.025),(40,1),(41,1),(800,1),(850,.775),(900,.55),(1000,.1)]:
            with self.subTest(step=step):
                self.assertAlmostEqual(wsd(self.c,step),self.c['lr']*ratio)
    def test_monotonic(self):
        x=[wsd(self.c,i) for i in range(1,1001)]
        self.assertTrue(all(a<=b for a,b in zip(x[:40],x[1:40])))
        self.assertTrue(all(a>=b for a,b in zip(x[799:],x[800:])))
        self.assertEqual(len(set(x[39:800])),1)
    def test_reject(self):
        for step in (0,1001):
            with self.assertRaises(ValueError):wsd(self.c,step)
        for bad in (dict(warm=800),dict(steps=4),dict(lr=float('nan')),dict(min_ratio=2)):
            with self.assertRaises(ValueError):wsd({**self.c,**bad},1)

if __name__=='__main__':
    unittest.main(verbosity=2)
