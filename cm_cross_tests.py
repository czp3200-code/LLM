"""Portable negative tests on archived CPU results. Host-shape controls are synthetic."""
import json,unittest,shutil,zipfile,tempfile
from pathlib import Path
from cm_cross_review import load_runs,summarize,archived_cost,compare,parse
from cm_machine import require_3090,replay,pack,canonical_fixture,sha
from cm_cross import LOCK,PANEL,C
from cm_audit import verify_result

BASE=Path('evidence/cm-cross')
class Cross(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.jobs=self.root/'jobs'
        shutil.copytree(BASE,self.jobs)
        self.path=self.jobs/'7311-dense.json'

    def reject(self,change):
        d=parse(self.path)
        change(d)
        self.path.write_text(json.dumps(d))
        with self.assertRaises(ValueError):load_runs(self.jobs)
    def test_unseen_book_removed(self):
        self.reject(lambda r:r['books'].pop('120'))
    def test_counts_before_validation(self):
        self.reject(lambda r:r.update(count_only=[1,1]))
    def test_smuggled_duplicate(self):
        self.path.write_text('{"step":13,'+self.path.read_text()[1:])
        with self.assertRaises(ValueError):load_runs(self.jobs)
    def test_nan(self):
        self.reject(lambda r:r.update(center=float('nan')))
    def test_missing_seed(self):
        self.path.unlink()
        with self.assertRaises(ValueError):load_runs(self.jobs)
    def test_modified_segment(self):
        self.reject(lambda r:r['books']['35']['system']['nll'].__setitem__(0,2.))
    def test_forged_time(self):
        self.reject(lambda r:r.update(wall_s=r['wall_s']*5))
    def test_threshold_cherry_picking(self):
        self.reject(lambda r:r.update(step=20,history=r['history'][:1]))
    def test_preserve_failure(self):
        runs=load_runs(self.jobs)
        k='23'
        runs[7313]['joint']['books'][k]['system']['ppl']=runs[7313]['dense']['books'][k]['system']['ppl']*1.021
        m=compare(runs,'dense',archived_cost())
        self.assertIn('7313/book/23',m['failed'])
        self.assertNotIn('eligible_medians',m)
    def test_reconstruct_archive(self):
        r=summarize(self.jobs,archived_cost())
        verify_result(r,parse('evidence/cm-cross-summary.json'),'fresh')
        self.assertEqual(r['booked_multiplier'],1.)
        self.assertFalse(r['external_ability_proven'])
    def test_hardware_identity(self):
        m=dict(cpu='AMD Ryzen 7 5700X 8-Core Processor',ram_bytes=64*2**30,available=True,
               device='NVIDIA GeForce RTX 3090',vram=24*2**30,capability=[8,6],bf16=True,cuda='12.6')
        require_3090(m)
        require_3090({**m,'device':'NVIDIA GeForce RTX 3090 Ti'})
        for bad in (dict(device='NVIDIA GeForce RTX 4090'),dict(device='NVIDIA GeForce RTX 3080 Ti'),
                    dict(cpu='AMD Ryzen 7 5700X3D'),dict(available=False),dict(cuda=None),
                    dict(capability=[8,9]),dict(vram=23*2**30-1),dict(vram=25*2**30+1),
                    dict(ram_bytes=32*2**30),dict(ram_bytes=66*2**30+1),dict(bf16=False)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):require_3090({**m,**bad})
    def test_cpu_archive_is_not_gpu_proof(self):
        p=self.root/'demo.zip'
        pack(self.jobs,dict(host={'available':False},protocol=LOCK,panels=PANEL,machine_script=sha('cm_machine.py')),p)
        with zipfile.ZipFile(p) as f:self.assertEqual(len(f.namelist()),10)
        with self.assertRaisesRegex(ValueError,'CUDA unavailable'):replay(p)
    def test_no_extra_archive_content(self):
        p=self.root/'extra.zip'
        pack(self.jobs,{},p)
        with zipfile.ZipFile(p,'a') as z:z.writestr('unexpected.bin','x')
        with self.assertRaisesRegex(ValueError,'unknown archive'):replay(p)
    def test_windows_newline_exact_match(self):
        # Exercise the generated-sidecar rule with two tiny fixtures, no original token data.
        from unittest.mock import patch
        p=self.root/'t.json'
        p.write_bytes(b'{}\n')
        expected={'sha256':{'t.json':sha(p)}}
        def setup(b):
            p.write_bytes(b)
            (self.root/'meta.json').write_text(json.dumps(dict(sha256={'t.json':sha(p)})))
        with patch('cm_machine.parse',side_effect=lambda x:expected if str(x)=='evidence/prepare.log' else parse(x)):
            setup(b'{}\r\n')
            self.assertEqual(canonical_fixture(self.root),['t.json'])
            self.assertEqual(p.read_bytes(),b'{}\n')
            setup(b'{"changed":true}\r\n')
            with self.assertRaises(ValueError):canonical_fixture(self.root)

if __name__=='__main__':unittest.main(verbosity=2)
