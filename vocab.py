"""Append eligible BPE merges in parent order and prune a suffix. Retokenize before training."""
import argparse, json
from pathlib import Path
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from prepare import special
def combine(paths,size,dest):
    if size<260: raise ValueError('fewer than 256 bytes + 4 special symbols')
    docs=[json.loads(p.read_text(encoding='utf8')) for p in paths]
    base=docs[0]
    def root(d):
        assert d['model']['type']=='BPE'
        return {k:v for k,v in d['model']['vocab'].items() if v<260}
    chars=root(base)
    if len(chars)!=260 or [chars[x] for x in special]!=[0,1,2,3]: raise ValueError('root')
    vocab=dict(chars)
    pairs=[]
    for d in docs:
        if root(d)!=chars or any(d[k]!=base[k] for k in ['added_tokens','pre_tokenizer','normalizer','decoder','post_processor']): raise ValueError('incompatible BPE')
        for a,b in d['model']['merges']:
            if len(vocab)==size: break
            if a in vocab and b in vocab and a+b not in vocab:
                vocab[a+b]=len(vocab)
                pairs.append([a,b])
    if len(vocab)!=size: raise ValueError('insufficient compatible merges')
    base['model'].update(vocab=vocab,merges=pairs)
    tok=Tokenizer.from_str(json.dumps(base,ensure_ascii=False))
    hf=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token=special[0],bos_token=special[1],eos_token=special[2],unk_token=special[3],clean_up_tokenization_spaces=False)
    for sample in ('中文 Ωß 😃','a\nA', ' two words '):
        assert hf.decode(hf.encode(sample))==sample
    dest.mkdir(parents=True,exist_ok=False)
    hf.save_pretrained(dest)
    print('size',len(hf),'merges',len(pairs),'bytes',len(chars)-4)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('files',type=Path,nargs='+')
    ap.add_argument('--size',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    combine(a.files,a.size,a.out)

