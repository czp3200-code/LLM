"""Cost, stopping and holdout challenges, offline on Linux and Windows."""
import json,shutil,tempfile,unittest
from pathlib import Path
from cm_tail_audit import load,parse,report,compare,Q

class TailControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'records'
        shutil.copytree('evidence/cm-tail',self.p)
    def reject(self,name,action,pattern):
        f=self.p/(name+'.json')
        r=parse(f)
        action(r)
        f.write_text(json.dumps(r),encoding='utf8')
        with self.assertRaisesRegex(ValueError,pattern):load(self.p)
    def test_sampler(self):
        self.reject('7363-lean',lambda r:r['config'].update(seed=7361),'profile')
    def test_opt(self):
        self.reject('7361-adam',lambda r:r['work'].update(ema_ops=0),'cost')
    def test_prefix(self):
        self.reject('7362-full',lambda r:[z.update(ppl=[2,3]) for z in r['history'][:2]],'stopping')
    def test_omission(self):
        self.reject('replay',lambda r:r['records'][-1]['scores'].pop('74'),'coverage')
    def test_contamination(self):
        self.reject('replay',lambda r:r['inventory'].append('lookup.bin'),'clean input')
    def test_relabel(self):
        self.reject('replay',lambda r:r['records'][0].update(arm='adam-ema'),'identity')
    def test_earlier_titles(self):
        self.reject('replay',lambda r:r['records'][3]['scores'].pop('30155'),'coverage')
    def test_drift(self):
        self.reject('replay',lambda r:r['records'][2].update(scores_sha='0'*64),'rescore')
    def test_unique(self):
        self.reject('7361-full',lambda r:r['files'].update(ema=r['files']['raw']),'invalid weight')
    def test_ema_veto(self):
        data=load(self.p)
        data[7362,'lean']['ema']['74']['ppl']=1.020001*data[7362,'adam']['ema']['74']['ppl']
        c=compare(data,'adam','ema')
        self.assertIn('7362/74',c['quality_failures'])
        self.assertFalse(c['passed'] or c['strong'])
        self.assertNotIn('median_work_ratio',c)
    def test_validation_veto(self):
        data=load(self.p)
        data[7361,'full']['qualified']=False
        c=compare(data,'full','ema')
        self.assertIn('7361/validation',c['quality_failures'])
        self.assertFalse(c['passed'])
    def test_boundary(self):
        self.reject('7363-lean',lambda r:r.update(wall_s=0),'duration')
    def test_gpu_reject_cpu(self):
        from cm_tail_gpu import pack,verify
        p=Path(self.tmp.name)
        (p/'fresh').mkdir()
        shutil.copyfile('evidence/cm-bare-prep.json',p/'fresh'/'cost.json')
        path=pack(p,dict(available=False,cuda=None))
        with self.assertRaisesRegex(ValueError,'CUDA unavailable'):verify(path)
    def test_gpu_wrong_records(self):
        host=dict(available=True,device='NVIDIA GeForce RTX 3090',cuda='12.6',
                  capability=[8,6],vram=24*2**30,ram_bytes=64*2**30,bf16=True,cpu='AMD Ryzen 7 5700X')
        with self.assertRaisesRegex(ValueError,'integrity'):load(self.p,serial_host=host)
    def test_cost_recovery(self):
        import cm_net
        obj=cm_net.ledger()
        self.assertEqual(len(obj['comparisons']),4)
        for k,row in obj['comparisons'].items():
            if row['passed']:
                x,y=row['mean_base'],row['mean_candidate']
                m=row['first_net_saving_at']
                self.assertGreater(m*x,obj['work']+m*y)
                self.assertLessEqual((m-1)*x,obj['work']+(m-1)*y)
                if x<=2*y:self.assertIsNone(row['first_net_double_at'])
            else:
                self.assertIsNone(row['first_net_saving_at'])
                self.assertIsNone(row['first_net_double_at'])
    def test_no_production(self):
        r=report(self.p)
        self.assertEqual(r['booked_multiplier'],1.)
        self.assertTrue(r['no_wall_credit'])
        self.assertFalse(r['deployment'])
        self.assertEqual(len(r['comparisons']),4)
        self.assertEqual(len(r['ema_over_raw']),9)
if __name__=='__main__':unittest.main()
