"""Pack a deterministic training-only sample and separate development stream for the existing trainer."""
from vocab_eval import Codec
from byte_vocab import ByteVocab
from vocab32 import texts,P
from token_reference import digest,stream,samples,check,verify
from pathlib import Path
import json,argparse,random
def get_codec(arm,model,folder):
    if arm=='standard':
        h=json.loads(Path('evidence/vocab32-dev.json').read_bytes())['index']['models']['standard']['sha256']
        check(digest(model.read_bytes())==h,'standard')
        return Codec(model),model
    h=json.loads(Path('evidence/vocab32-context-index.json').read_bytes())['models'][arm]['sha256']
    path=folder/(arm+'.json')
    check(digest(path.read_bytes())==h,arm)
    return ByteVocab.load(path),path
def run(a):
    import numpy as np
    verify(a.root)
    rows,meta=texts(a.root)
    check(meta==json.loads(Path('evidence/vocab32-dev.json').read_bytes())['index']['corpus'],'train')
    random.Random(P['seed']).shuffle(rows)
    # Keep complete original records. Do not oversample the development or test sets.
    rows=[s for _,s in rows[:24000]]
    dev=samples(a.root)
    valid=[v for k in P['domains'] for v in dev[k][:128]]
    random.Random(P['seed']).shuffle(valid)
    codec,file=get_codec(a.arm,a.standard,a.models)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'dictionary.json').write_bytes(file.read_bytes())
    counts={}
    for tag,items in [('train',rows),('valid',valid)]:
        with (a.out/(tag+'.bin')).open('xb') as f:
            for x in items:
                ids=codec.encode(x)
                check(codec.decode(ids)==x and min(ids)>=4,'loss')
                f.write(np.asarray([1,*ids,2],dtype='<u4').tobytes())
        counts[tag]=dict(records=len(items),raw=digest(stream(items)),ids=(a.out/(tag+'.bin')).stat().st_size//4)
    check(counts['train']['ids']>204800,'short train data')
    hashes={k:digest((a.out/k).read_bytes()) for k in ['train.bin','valid.bin','dictionary.json']}
    (a.out/'meta.json').write_bytes(stream(dict(mode='byte32',vocab=P['size'],sha256=hashes,arm=a.arm,counts=counts)))
    print(a.arm,counts)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ['root','standard','models','out']:cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--arm',choices=['standard','balanced','balanced-mix'],required=True)
    run(cli.parse_args())
