"""Negative controls using immutable copies of reduced CPU results. No GPU or production credit."""
import unittest,hashlib,shutil,json,zipfile,tempfile
from pathlib import Path
from cm_depth import C,LOCK,PANEL
from cm_depth_review import check_runs,review,parse,compare,common_cost
from cm_machine import pack,replay,names_for,sha,experiment
from cm_release_audit import verify_result

class Depth(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.top=Path(td.name)
        self.jobs=self.top/'records'
        shutil.copytree('evidence/cm-depth',self.jobs)
    def rejected(self,func):
        f=self.jobs/'7321-grow.json'
        r=parse(f)
        func(r)
        f.write_text(json.dumps(r))
        with self.assertRaises(ValueError):check_runs(self.jobs)
    def test_copied_adam_time(self):
        self.rejected(lambda r:r['transition'].update(new_clock=r['step']))
    def test_loss_of_identity(self):
        self.rejected(lambda r:r['transition'].update(logits_max_abs=1e-5))
    def test_silent_dead_layer(self):
        self.rejected(lambda r:r['transition'].update(updated=False))
    def test_recorded_work(self):
        self.rejected(lambda r:r.update(train_F=0))
    def test_missing_title(self):
        self.rejected(lambda r:r['books'].pop('972'))
    def test_same_counts(self):
        self.rejected(lambda r:r.update(count_only=[39.5,33.4]))
    def test_overlap(self):
        self.rejected(lambda r:r.update(start_ns=1))
    def test_neural_score_mismatch(self):
        self.rejected(lambda r:r['books']['45']['neural'].update(ppl=2.))
    def test_no_incremental_credit(self):
        s=review(self.jobs,common_cost())
        verify_result(s,parse('evidence/cm-depth-summary.json'),'depth')
        self.assertTrue(s['verdict']['primary']['passed'])
        self.assertFalse(s['promote_fixture_growth'])
        self.assertNotIn('eligible_medians',s['verdict']['incremental'])
    def test_bad_domain_veto(self):
        runs=check_runs(self.jobs)
        x=runs[7322]
        x['grow']['books']['972']['system']['ppl']=1.021*x['shared']['books']['972']['system']['ppl']
        r=compare(runs,'grow','shared',common_cost())
        self.assertFalse(r['passed'])
        self.assertIn('7322/quality/972',r['rejected'])
    def test_archives_cannot_be_swapped(self):
        self.assertEqual(len(names_for('transfer') & names_for('depth')),0)
        with self.assertRaises(ValueError):experiment('70B')
        p=self.top/'test.zip'
        pack(self.jobs,dict(experiment='depth',protocol=LOCK,panels=PANEL,host=dict(available=False),
                           machine_script=sha('cm_machine.py')),p)
        with zipfile.ZipFile(p) as z:
            self.assertEqual(set(z.namelist()),names_for('depth')|{'machine.json'})
        with self.assertRaisesRegex(ValueError,'CUDA unavailable'):replay(p)
if __name__=='__main__':unittest.main(verbosity=2)
