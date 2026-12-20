"""Reject doctored evidence. Runs without torch on Windows and Linux."""
import unittest, tempfile, shutil, json
from pathlib import Path
from cm_gain import validate_matrix,validate_restart,locked_rerun
from cm_bare_audit import load_runs,parse,compare
from cm_bare_device import replay,export

E=Path('evidence')
LOG=E/'cm-bare'
PROOF=E/'cm-bare-replay.json'
CUT=E/'cm-bare-boundary.json'

def save(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False),encoding='utf8')

class TrialEvidence(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.logs=self.root/'records'
        shutil.copytree(LOG,self.logs)
        self.proof=self.root/'replay.json'
        shutil.copyfile(PROOF,self.proof)
        self.last=self.logs/'7333-lean.json'
    def read(self):
        return load_runs(self.logs,self.proof,boundary=CUT)
    def alter(self,action,pattern):
        x=parse(self.last)
        action(x)
        save(self.last,x)
        with self.assertRaisesRegex(ValueError,pattern):self.read()
    def test_inventory(self):
        x=parse(self.proof)
        x['files'].append('train.bin')
        save(self.proof,x)
        with self.assertRaisesRegex(ValueError,'isolated'):self.read()
    def test_copy_decode(self):
        x=parse(self.proof)
        x['records'][1]['decoded']='0'*64
        save(self.proof,x)
        with self.assertRaisesRegex(ValueError,'rescore'):self.read()
    def test_skip_cost(self):
        self.alter(lambda x:x['work'].update(ns_matmul=0),'omitted optimizer')
    def test_bad_time(self):
        self.alter(lambda x:x.update(wall_s=1),'wrong order')
    def test_extra_boundary(self):
        x=parse(CUT)
        x['first_fresh_seed']=7332
        save(self.root/'reset.json',x)
        with self.assertRaisesRegex(ValueError,'clock boundary'):
            load_runs(self.logs,self.proof,boundary=self.root/'reset.json')
    def test_rewrite_early_block(self):
        q=self.logs/'7331-lean.json'
        x=parse(q)
        x['training_losses'][0]-=.1
        save(q,x)
        with self.assertRaisesRegex(ValueError,'old evidence'):self.read()
    def test_flag(self):
        self.alter(lambda x:x.update(confirmed=False),'early stop')
    def test_spurious_early_stop(self):
        self.alter(lambda x:[k.update(ppl=[10,10]) for k in x['history'][:2]],'early stop')
    def test_missing_panel(self):
        self.alter(lambda x:x['scores'].pop('345'),'missing external')
    def test_invalid_ppl(self):
        self.alter(lambda x:x['scores']['center'].update(ppl=1),'inconsistent probability')
    def test_lookup(self):
        self.alter(lambda x:x.update(external_index_bytes=1024),'inference dependency')
    def test_weight(self):
        self.alter(lambda x:x.update(weights_sha256='0'*64),'rescore')
    def test_quality_veto(self):
        r=self.read()
        a,b=r[7332]['adam'],r[7332]['lean']
        b['scores']['345']['ppl']=1.02001*a['scores']['345']['ppl']
        result=compare(r,'adam','lean',0)
        self.assertIn('7332/345',result['quality_failures'])
        self.assertFalse(result['passed'] or result['work_2x'] or result['wall_2x'])
        self.assertNotIn('medians',result)
    def test_time_veto(self):
        r=self.read()
        result=compare(r,'adam','lean',1e8)
        self.assertFalse(result['passed'])
        self.assertEqual(len([e for e in result['cost_failures'] if e.endswith('/time')]),3)
    def test_cpu_zip_not_3090(self):
        folder=self.root/'fresh'
        folder.mkdir()
        shutil.copyfile(E/'cm-bare-prep.json',folder/'cost.json')
        z=export(self.root,dict(available=False,device='cpu',cuda=None))
        with self.assertRaisesRegex(ValueError,'CUDA unavailable'):replay(z)
    def test_wrong_gram_verdict(self):
        e=parse(E/'cm-matrix-gloo.json')
        next(t for t in e['measurement']['ranks'][0]['gram'] if not t['ok'])['ok']=True
        with self.assertRaisesRegex(ValueError,'numerical gate'):validate_matrix(e)
    def test_wrong_restart(self):
        e=parse(E/'cm-pair-restart.json')
        e['measurement']['results']['muon']['resumed'][0]['lr']=0
        with self.assertRaisesRegex(ValueError,'resume drift'):validate_restart(e)
    def test_no_credit(self):
        s=locked_rerun()
        self.assertEqual(len(s['t1ratios']),12)
        self.assertEqual(len(s['comparisons']),6)
        self.assertEqual(s['booked_multiplier'],1.)
        self.assertFalse(s['hardware70B'])

if __name__=='__main__':
    unittest.main()
