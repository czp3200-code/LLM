"""Offline checks for vocabulary contracts and negative controls."""
import tempfile,unittest,math
from pathlib import Path
from byte_vocab import ByteVocab
from vocab_eval import probes,alphabet
from vocab_context import required
from vocab_audit import summary,read,select,main

def fixture():
    table={i+4:bytes([i]) for i in range(256)}
    for i in range(260,32768):table[i]=b'\xff'+i.to_bytes(2,'big')
    table.update({260:b'ab',261:b'bc',262:b'123',263:b'1234'})
    return table

class VocabularyTests(unittest.TestCase):
    def test_ascii_and_bytes(self):
        self.assertEqual(set(alphabet().values()),set(range(256)))
        m=ByteVocab(fixture())
        for x in probes():
            t=m.encode(x)
            self.assertEqual(m.decode(t),x)
            self.assertFalse(any(k<4 for k in t))
    def test_clamp(self):
        m=ByteVocab(fixture())
        self.assertEqual(m.encode('1234'),[262,ord('4')+4])
        self.assertEqual(m.encode('abc'),[260,ord('c')+4])
        self.assertEqual(m.encode('a\r\nb'),[101,17,14,102])
    def test_context_changes_tie(self):
        a=ord('a')+4
        t=ByteVocab(fixture(),[{a:1000,261:1000},{256:{a:1000},97:{261:1000}}])
        self.assertEqual(t.encode('abc'),[a,261])
        self.assertEqual(t.decode(t.encode('abc')),'abc')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'dict.json'
            t.save(p)
            self.assertEqual(ByteVocab.load(p).encode('abc'),[a,261])
    def test_byte_missing(self):
        table=fixture()
        table[4]=b'ok'
        with self.assertRaisesRegex(ValueError,'byte fallback'):ByteVocab(table)
    def test_duplicate(self):
        table=fixture()
        table[11]=table[10]
        with self.assertRaisesRegex(ValueError,'bijective'):ByteVocab(table)
    def test_controls(self):
        m=ByteVocab(fixture())
        with self.assertRaises(KeyError):m.decode([1])
    def test_han(self):
        self.assertEqual(len(required(False)),3755)
        self.assertEqual(len(required(True)),4855)
    def test_fail_length_drift(self):
        s=read('evidence/vocab32-fresh.json')
        s['results']['balanced-mix']['domains']['en']['tokens']-=1
        with self.assertRaisesRegex(ValueError,'segmentation'):summary(s)
    def test_fail_ideal(self):
        s=read('evidence/vocab32-fresh.json')
        s['results']['balanced-mix']['domains']['zh']['ideal_bits']*=2
        with self.assertRaisesRegex(ValueError,'cost'):summary(s)
    def test_bad_math(self):
        s=read('evidence/vocab32-fresh.json')
        s['results']['balanced']['domains']['math']['tokens']=s['results']['standard']['domains']['math']['tokens']+1
        self.assertNotIn('balanced',select(s)['admissible'])
    def test_ledger(self):
        main()
        s=read('evidence/vocab32-summary.json')
        self.assertFalse(s['goal'] or s['stretch'])
        self.assertEqual(s['production_credit'],1)
class MdlTests(unittest.TestCase):
    def parent(self):
        table=fixture()
        table.update(dict(enumerate(sorted(required(True)-{b'123'}),300)))
        return ByteVocab(table,[{260:10,103:20},{97:{261:12}}])
    def test_fit_remaps_and_cleans(self):
        from vocab_mdl import fit
        parent=self.parent()
        model,n=fit(parent,['abc']*16)
        self.assertEqual(n,1)
        self.assertEqual(len(model.encode('abc')),1)
        self.assertEqual(len(parent.encode('abc')),2)
        self.assertTrue(required(True)<=set(model.table.values()))
        self.assertNotIn(model.encode('abc')[0],model.counts[1][97])
        self.assertEqual(model.decode(model.encode('汉\nabc123🍊')),'汉\nabc123🍊')
    def test_reject_rare_or_across_barrier(self):
        from vocab_mdl import fit
        for rows in [['abc']*11,['a\nb']*50]:
            with self.assertRaises(ValueError):fit(self.parent(),rows)
if __name__=='__main__':unittest.main()
