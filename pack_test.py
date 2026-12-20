"""Synthetic approval flags test plumbing only; no production rights implied."""
import sys, tempfile, subprocess,json,random
from pathlib import Path
from stream_pack import pack
from prepare import sha
def row(i,text):
    return json.dumps(dict(source_id=str(i),rights_id='synthetic',review='approved',text=text,domain='math'))+'\n'
def main():
    rng=random.Random(20261220)
    def phrase():
        return ' '.join(''.join(rng.choices('abcd',k=6)) for i in range(60))
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        pivot=''.join(rng.choices('abcd',k=300))
        valid=phrase()
        (root/'valid.jsonl').write_text(row('hold',pivot)+row('test',valid),encoding='utf8')
        train=[row(i,phrase()) for i in range(500)]
        (root/'train.jsonl').write_text(''.join(train),encoding='utf8')
        v=root/'v'
        subprocess.run([sys.executable,'prepare.py','--reviewed','--raw',str(root),'--out',str(v),'--vocab','512'],check=True)
        (root/'train.jsonl').rename(root/'train-000.jsonl')
        (root/'train-001.jsonl').write_text(train[0]+row('hold',phrase())+row(600,pivot+'zzz')+row(601,valid+' tail')+row(602,'address@example.com'),encoding='utf8')
        pack(v,root,root/'p',1000)
        stat=json.loads((root/'p/meta.json').read_text())
        assert stat['drops']==5 and stat['train_rows']==500
        for name in ['train.bin','valid.bin']:
            assert sha(root/'p'/name)==sha(v/name)
        print('cross-shard and held-out checks OK')
if __name__=='__main__':main()

