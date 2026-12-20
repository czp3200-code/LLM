"""New panels. Contrast context tie-breaking using independent lossless coding."""
import json,struct,time,urllib.request,argparse
from pathlib import Path
from vocab_eval import probes,Codec,provenance
from byte_vocab import ByteVocab
from token_reference import check,digest,stream
from vocab_audit import select

SOURCE=json.loads(Path('cfg/vocab32-fresh.json').read_bytes())
CONTRACT=json.loads(Path('cfg/vocab32-context.json').read_bytes())
def inputs(root,download):
    data={}
    for k,c in SOURCE.items():
        f=root/k
        if download and not f.exists():
            with urllib.request.urlopen(c['url'],timeout=70) as src:raw=src.read(c['bytes']+1)
            check(digest(raw)==c['sha256'],'edition '+k)
            with f.open('xb') as fd:fd.write(raw)
        raw=f.read_bytes()
        check(digest(raw)==c['sha256'],'source '+k)
        data[k]=raw.decode('utf8')
    def paragraphs(name):
        return [p['context'] for d in json.loads(data[name])['data'] for p in d['paragraphs']]
    m=[json.loads(x) for x in data['mathactual'].splitlines()]
    rows={'zh':paragraphs('cmrc'),'en':paragraphs('squad'),'python':[v for k,v in data.items() if k.startswith('extra-')],
          'math':[q['problem']+'\n'+q['solution'] for q in m]}
    check([len(v) for v in rows.values()]==[848,2067,5,500],'panel coverage')
    return rows
def frame(xs):
    return b''.join(struct.pack('<I',len(s))+s for s in xs)
def assess(a):
    import zstandard as z
    c=z.ZstdCompressor(level=19,threads=0);dc=z.ZstdDecompressor()
    def size(b):
        packed=c.compress(b)
        check(dc.decompress(packed)==b,'frame loss')
        return len(packed)
    rows=inputs(a.fresh,a.download)
    desc,meta=provenance(a.root,rows)
    index=json.loads((a.models/'index.json').read_bytes())
    check(index==json.loads(Path('evidence/vocab32-context-index.json').read_bytes()) and meta['rows_sha']==index['corpus'],'unfrozen data')
    held=json.loads(Path('evidence/vocab32-dev.json').read_bytes())
    check(digest(a.standard.read_bytes())==held['index']['models']['standard']['sha256'],'baseline')
    for k,v in index['models'].items():check(digest((a.models/(k+'.json')).read_bytes())==v['sha256'],'weight drift')
    pred=ByteVocab.load(a.models/'balanced-mix.json')
    report=dict(inputs=desc,manifest=digest(stream(SOURCE)),contract=digest(stream(CONTRACT)),results={},
        zstandard=z.__version__,raw_zstd=size(frame([x.encode() for v in rows.values() for x in v])))
    for name in CONTRACT['arms']:
        p=a.standard if name=='standard' else a.models/(name+'.json')
        enc=Codec(p) if name=='standard' else ByteVocab.load(p)
        for x in probes():
            ids=enc.encode(x)
            check(all(4<=i<32768 for i in ids) and enc.decode(ids)==x,'probe')
        result=dict(domains={},table_zstd=size(p.read_bytes()),probe_count=len(probes()))
        wire=bytearray()
        for domain,docs in rows.items():
            lengths=[];bits=0.;partial=0
            table=enc.by_id if name=='standard' else enc.table
            for s in docs:
                ids=enc.encode(s)
                check(enc.decode(ids)==s and min(ids)>=4,'lossy')
                wire.extend(struct.pack('<I',len(ids)))
                wire.extend(struct.pack('<%dH'%len(ids),*ids))
                lengths.append(len(ids))
                partial+=sum(128<=table[i][0]<192 for i in ids)
                if name.startswith('balanced'):
                    prev=256
                    for i in ids:
                        bits+=pred.bits(i,prev)
                        prev=table[i][-1]
            result['domains'][domain]=dict(tokens=sum(lengths),counts_sha=digest(stream(lengths)),checks=len(lengths),
                split_utf8=partial,ideal_bits=bits if bits else None)
        result.update(ids_sha=digest(wire),ids_zstd=size(bytes(wire)))
        report['results'][name]=result
        print(name,[q['tokens'] for q in result['domains'].values()],result['ids_zstd'],flush=True)
    report['diagnostic']=select(report)
    print(report['diagnostic'],flush=True)
    with a.out.open('xb') as f:f.write(json.dumps(report,indent=2).encode())
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for n in ['root','fresh','models','standard','out']:cli.add_argument('--'+n,required=True,type=Path)
    cli.add_argument('--download',action='store_true')
    assess(cli.parse_args())
