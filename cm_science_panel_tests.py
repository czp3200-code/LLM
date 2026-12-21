"""Exercise actual trained tensors, UTF-8 offsets and strict score reload."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer,models,pre_tokenizers,trainers
from safetensors.torch import save_file
from model import LM
from cm_science_panel import build
from cm_science_score import score,digest

class PanelTest(unittest.TestCase):
    def test_trained_weights(self):
        torch.manual_seed(7350);torch.set_num_threads(2)
        training='ordinary words and short sentences for training only. '*100
        tok=Tokenizer(models.BPE(unk_token='[UNK]'))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator([training],trainers.BpeTrainer(vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['[UNK]']))
        raw=('Energy E = mc². 温度 changes molecular motion. '*12).encode()
        spans=[dict(start=0,end=len(raw),label='prose',long_range=False)]
        panel=build(raw,spans,tok)
        self.assertEqual(len(panel['ids']),len(panel['byte_offsets']))
        self.assertTrue(all(raw[:a].decode() is not None and raw[:b].decode() is not None
                            for a,b in panel['byte_offsets']))
        with self.assertRaises(ValueError):
            build(raw,[dict(start=0,end=raw.index('²'.encode())+1,label='math',long_range=False)],tok)
        c=json.loads(Path('cfg/compact0.json').read_text())
        c.update(vocab=tok.get_vocab_size(),d=32,heads=4,kv=2,layers=1,ff=64,recompute=False)
        net=LM(c);opt=torch.optim.AdamW(net.parameters(),lr=.001)
        before=net.lm_head.weight.detach().clone()
        ids=tok.encode(training).ids
        x=torch.tensor([ids[:128]]);y=torch.tensor([ids[1:129]])
        for _ in range(4):
            opt.zero_grad();net(x,y).backward();opt.step()
        self.assertFalse(torch.equal(before,net.lm_head.weight))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);tok.save(str(p/'tokenizer.json'))
            (p/'panel.json').write_text(json.dumps(panel))
            save_file(net.state_dict(),str(p/'weights.safetensors'))
            spec=dict(config=c,panel=str(p/'panel.json'),tokenizer=str(p/'tokenizer.json'),
                      weights=str(p/'weights.safetensors'))
            for k in ('panel','tokenizer','weights'):spec[k+'_sha256']=digest(spec[k])
            r=score(spec)
            self.assertFalse(r['independent_acceptance'])
            for ctx in ('16','32','64','128'):
                self.assertEqual(r['contexts'][ctx]['metrics']['total']['n'],len(panel['ids'])-128)
            with self.assertRaises(ValueError):score({**spec,'weights_sha256':'0'*64})
            print(json.dumps(r,allow_nan=False))
if __name__=='__main__':unittest.main(verbosity=2)
