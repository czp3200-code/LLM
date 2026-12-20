"""Offline falsification checks and controlled replay of arithmetic."""
from pathlib import Path
import json,unittest,tempfile
import token_reference as ref

class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.obj=json.loads(Path('evidence/token-reference.json').read_bytes())
    def test_sources(self):
        self.assertEqual(len(ref.SOURCES),52)
        self.assertEqual(len({x['sha256'] for x in ref.SOURCES.values()}),52)
        self.assertEqual(len(ref.REF),7)
        self.assertEqual(ref.SOURCES['gsm8k']['role'],'reserved')
        self.assertEqual(ref.SOURCES['eng_Latn-devtest']['role'],'reserved')
    def test_tamper(self):
        self.obj['results']['o200k']['domains']['zh']['tokens']+=1
        with self.assertRaisesRegex(ValueError,'ratio'):ref.audit(self.obj)
    def test_missing(self):
        del self.obj['results']['super128']
        with self.assertRaisesRegex(ValueError,'coverage'):ref.audit(self.obj)
    def test_record(self):
        ref.audit(self.obj)
        r=self.obj['results']
        for k in ref.LIMITS:
            winner=min(r,key=lambda n:r[n]['domains'][k]['tokens'])
            self.assertEqual(winner,'Qwen3.5-397B-A17B' if k=='zh' else 'super128')
            self.assertTrue(all(not x['domains'][k]['bad'] for x in r.values()))
        for k in ['Qwen3.5-397B-A17B','Qwen3-8B']:
            self.assertEqual(r[k]['failed_probes'],['combining','accent'])
    def test_development_only(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name)
            for k,d in ref.SOURCES.items():
                if d['role']=='development':
                    value='x'
                    if k=='gsmdev':value='{"question":"a","answer":"b"}\n'*1000
                    elif k.endswith('-dev'):value='x\n'*997
                    (p/k).write_text(value,encoding='utf8')
            self.assertEqual({k:len(v) for k,v in ref.samples(p).items()},ref.LIMITS)
if __name__=='__main__':unittest.main()
