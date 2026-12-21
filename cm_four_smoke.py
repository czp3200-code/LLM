"""Fresh-process four-arm smoke; no scientific or deployment credit."""
import json, math, subprocess, sys, tempfile, unittest
from pathlib import Path
from cm_four_train import ARMS, SEEDS
from cm_bare_cost import stats

class FourSmoke(unittest.TestCase):
    def test_matched_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for seed in SEEDS:
                results={}
                for arm in ARMS:
                    out=root/f'{seed}-{arm}'
                    subprocess.run([sys.executable,'cm_four_train.py','--arm',arm,
                        '--seed',str(seed),'--steps','4','--out',str(out)],check=True)
                    r=json.loads((out/'result.json').read_text())
                    self.assertEqual((r['arm'],r['seed'],r['scope'],r['complete'],r['booked_multiplier']),
                        (arm,seed,'synthetic-smoke',True,1.0))
                    self.assertEqual([x['step'] for x in r['records']],[0,4])
                    self.assertEqual(r['records'][0]['estimated_matmul_flops'],0)
                    self.assertEqual(r['records'][0]['tokens'],0)
                    a,b=r['records']
                    for x in (a,b):
                        self.assertTrue(math.isfinite(x['nll']))
                        self.assertAlmostEqual(x['ppl'],math.exp(x['nll']))
                    self.assertGreater(b['train_seconds'],0)
                    self.assertGreaterEqual(b['wall_seconds'],b['train_seconds'])
                    self.assertEqual(b['tokens'],8192)
                    expected=stats(r['config'],int(ARMS[arm][0]=='muon'),4)
                    self.assertEqual(b['estimated_matmul_flops'],expected['combined_matmul'])
                    self.assertNotEqual(a['nll'],b['nll'])
                    results[arm]=r
                self.assertEqual(len({r['initial_sha256'] for r in results.values()}),1)
                self.assertEqual(len({r['records'][-1]['data_order_sha256'] for r in results.values()}),1)
                self.assertEqual(len({r['records'][0]['nll'] for r in results.values()}),1)
                for a,b in [('A','C'),('B','D')]:
                    self.assertEqual(results[a]['records'][-1]['nll'],results[b]['records'][-1]['nll'])
                self.assertGreater(results['B']['records'][-1]['estimated_matmul_flops'],
                                   results['A']['records'][-1]['estimated_matmul_flops'])
                print(json.dumps(results,allow_nan=False),flush=True)

if __name__=='__main__':
    unittest.main(verbosity=2)
