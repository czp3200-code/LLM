"""Train-only byte BPE. A frozen download manifest or reviewed JSONL is required."""
import os, re, json, argparse, hashlib, itertools, urllib.request, unicodedata
from pathlib import Path
import numpy as np
os.environ['TOKENIZERS_PARALLELISM']='false'
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
from transformers import PreTrainedTokenizerFast

special=['<pad>','<s>','</s>','<unk>']
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).split())
def grams(s):
    w=s.casefold().split()
    for i in range(len(w)-12):
        yield hashlib.blake2b(' '.join(w[i:i+13]).encode(),digest_size=16).digest()
def books(root,split):
    root.mkdir(exist_ok=True,parents=True)
    for i,h in json.loads(Path('books.json').read_text()).items():
        if (i=='12') != (split=='valid'): continue
        p=root/(i+'.txt')
        if not p.exists():
            b=urllib.request.urlopen(f'https://www.gutenberg.org/files/{i}/{i}-0.txt',timeout=90).read()
            if hashlib.sha256(b).hexdigest()!=h: raise ValueError('edition changed '+i)
            p.write_bytes(b)
        if sha(p)!=h: raise ValueError('bad input '+str(p))
        t=p.read_text(encoding='utf-8-sig')
        m=re.search(r'(?ims)^\*\*\* START OF .*?\*\*\*\s*(.*?)^\*\*\* END OF ',t)
        if not m: raise ValueError(i)
        for s in re.split(r'\n\s*\n',m[1]):
            if len(norm(s))>=48: yield norm(s)
def reviewed(root,split):
    with (root/(split+'.jsonl')).open(encoding='utf-8') as f:
        for l in f:
            r=json.loads(l)
            if not r.get('source_id') or not r.get('rights_id') or r.get('review')!='approved':
                raise ValueError('unapproved input')
            yield norm(r['text'])
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--raw',type=Path,default=Path('raw'))
    a.add_argument('--out',type=Path,default=Path('data'))
    a.add_argument('--reviewed',action='store_true')
    a.add_argument('--vocab',type=int,default=1024)
    a.add_argument('--sample',type=int,default=2000000)
    args=a.parse_args()
    get=reviewed if args.reviewed else books
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if (out/'meta.json').exists(): raise FileExistsError('use a fresh --out')
    seen=set()
    deny=set()
    stat={'mode':'reviewed' if args.reviewed else 'books','duplicates':0,'overlap13':0,'filtered':0}
    for split in ('valid','train'):
        count=0
        with (out/(split+'.clean')).open('w',encoding='utf8',newline='\n') as f:
            for s in get(args.raw,split):
                if not s or any(t in s for t in special) or re.search(r'[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{10,19}(?!\d)',s):
                    stat['filtered']+=1
                    continue
                k=hashlib.sha256(s.casefold().encode()).digest()
                if k in seen:
                    stat['duplicates']+=1
                    continue
                if split=='valid': deny.update(grams(s))
                elif any(x in deny for x in grams(s)):
                    stat['overlap13']+=1
                    continue
                seen.add(k)
                f.write(s+'\n')
                count+=1
        stat[split+'_rows']=count
    def lines(split):
        with (out/(split+'.clean')).open(encoding='utf8') as f:
            for s in f: yield s.rstrip('\n')
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=args.vocab,special_tokens=special,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),min_frequency=2,show_progress=False)
    tok.train_from_iterator(itertools.islice(lines('train'),args.sample),trainer=trainer)
    if tok.get_vocab_size()!=args.vocab: raise ValueError('too few distinct pairs for requested vocabulary')
    sample='中文 Δ 😀\nZ'
    assert tok.decode(tok.encode(sample).ids)==sample and all(tok.token_to_id(t)==i for i,t in enumerate(special))
    hf=PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=special[0],bos_token=special[1],eos_token=special[2],unk_token=special[3],clean_up_tokenization_spaces=False)
    hf.save_pretrained(out)
    for split in ('train','valid'):
        size=0
        with (out/(split+'.bin')).open('wb') as f:
            for s in lines(split):
                ids=[1,*tok.encode(s).ids,2]
                if 3 in ids: raise ValueError('byte coverage')
                np.asarray(ids,dtype='<u4').tofile(f)
                size+=len(ids)
        stat[split+'_tokens']=size
        (out/(split+'.clean')).unlink()
    stat['vocab']=len(hf)
    stat['sha256']={name:sha(out/name) for name in ['train.bin','valid.bin','tokenizer.json','tokenizer_config.json','special_tokens_map.json']}
    (out/'meta.json').write_text(json.dumps(stat,indent=2))
    print(json.dumps(stat))
if __name__=='__main__': main()
