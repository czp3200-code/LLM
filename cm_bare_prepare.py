"""Clock fresh local preparation in subprocesses. Raw text download precedes both timers."""
import argparse,time,subprocess,os,json,sys
from pathlib import Path
from cm_bare import PANEL,read,sha
from cm_review import require

def run(raw,out,online):
    import urllib.request,hashlib
    source=read('books.json')
    for name in ['cm-cross','cm-depth','cm-bare-books']:
        for item in read('cfg/'+name+'.json')['inputs']:
            require(item['book'] not in source,'reused title')
            source[item['book']]=item['sha256']
    raw.mkdir(parents=True,exist_ok=True)
    for key,h in source.items():
        f=raw/(key+'.txt')
        if not f.exists():
            require(online,'missing input '+key+' in raw directory')
            with urllib.request.urlopen('https://www.gutenberg.org/files/'+key+'/'+key+'-0.txt',timeout=90) as resp:
                content=resp.read()
            require(hashlib.sha256(content).hexdigest()==h,'new source edition')
            with f.open('xb') as fd:fd.write(content)
        require(sha(f)==h,'wrong source '+key)
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONHASHSEED='7330',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    t=time.perf_counter()
    subprocess.run([sys.executable,'prepare.py','--raw',raw,'--out',out/'data'],env=env,check=True)
    from cm_machine import canonical_fixture
    changed=canonical_fixture(out/'data')
    train_s=time.perf_counter()-t
    t=time.perf_counter()
    subprocess.run([sys.executable,'cm_bare_data.py','--raw',raw,'--out',out/'panels','--data',out/'data'],env=env,check=True)
    panel_s=time.perf_counter()-t
    require(sha(out/'panels'/'manifest.json')==PANEL,'test manifest changed')
    record=dict(train_s=train_s,panels_s=panel_s,total=train_s+panel_s,raw_inputs=len(source),normalized=changed,
                data=read(out/'data'/'meta.json')['sha256'],panels=PANEL,source=sha(__file__),download_included=False)
    (out/'cost.json').write_text(json.dumps(record,indent=2)+'\n')
    return record
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=Path('raw'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.raw,a.out,a.download)))
