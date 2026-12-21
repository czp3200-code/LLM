"""Offline audit from the shipped evidence. Standard library only. No models or network."""
import statistics, json, hashlib, math, ast
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok,name):
    if not ok: raise ValueError(name)
def h(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def doc(p): return json.loads((root/p).read_text(encoding='utf8'))
def lines(p): return [json.loads(l) for l in (root/p).read_text(encoding='utf8').splitlines()]
def close(u,v): return math.isclose(u,v,abs_tol=1e-10,rel_tol=1e-10)
def train(n): return [l for l in lines('evidence/traces/'+n+'.jsonl') if l['event']=='train']
def main():
    listed=(root/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for line in listed:
        digest,rel=line.split('  ',1)
        check(h(root/rel)==digest,rel)
    for p in root.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
    print('verified files',len(listed))
    for n,digest in doc('evidence/traces/A.run.json')['source'].items(): check(h(root/n)==digest,n)
    a,b,s,r=map(train,['A','B','S','R'])
    checks=doc('evidence/checks.json')
    for name,arr in [('A',a),('B',b)]:
        check([z['step'] for z in arr]==list(range(1,1001)),name)
        vals=[z['loss'] for z in arr]
        for t in lines('evidence/traces/'+name+'.jsonl'):
            check(t['event'] in ('train','eval','finish'),'unexpected spike')
        early=statistics.mean(vals[:20])
        end=statistics.mean(vals[80:100])
        check(close(early,checks[name]['first20']) and close(end,checks[name]['last20_at100']),'T1')
        check(end<=early*.85,'T1 ratio')
        check(close(statistics.mean(vals[-100:]),checks[name]['last100']),'last100')
        print(name,'T1 first20,last20,ratio,last100',early,end,end/early,statistics.mean(vals[-100:]))
    delta=abs(checks['A']['last100']-checks['B']['last100'])/checks['A']['last100']
    check(delta<=.01 and close(delta,checks['relative_delta']),'T3')
    check(len(s)==len(r)==100 and all(x['loss']==y['loss'] and x['lr']==y['lr'] and x['step']==y['step'] for x,y in zip(a,s+r)),'resume loss')
    print('T3 relative delta',delta,'T5 matching loss steps',len(r))
    f=lines('evidence/traces/fault.jsonl')
    check([t['event'] for t in f if t['event'] not in ('train','eval','finish')]==['skip','skip','rollback','restored'],'T7')
    for k in doc('evidence/budget.json'):
        check(k['steps']*k['batch']==k['actual_tokens'],'budget tokens')
        check(k['actual_tokens']*k['flops_token']==k['work'],'budget work')
        check(close(k['work']/(k['peak_TF']*1e12*k['mfu']*3600),k['GPU_h']),'GPU h')
    cm=doc('evidence/cm.json')
    check(cm['protocol']==h(root/'protocol.json') and max(cm['count_only'])>37,'CM control')
    for key,z in doc('evidence/sensitivity.json').items():
        vals=[]
        for i in range(3):
            f=lines(f'evidence/traces/sw-{i}-{key}.jsonl')
            vals.append([j for j in f if j['event']=='eval'][-1]['ppl'])
        check(all(close(x,y) for x,y in zip(vals,z['ppl'])),'T14 '+key)
        check(close(statistics.mean(vals),z['avg']),'T14 mean')
    for group in ['','serial/']:
        ratios=[]
        flops=[]
        common=[]
        prep=float((root/'evidence/prepare_seconds.txt').read_text())
        for i in range(3):
            z=doc(f'evidence/{group}confirm{i}.json')
            b0,b1=z['base'],z['compact+count']
            for a0,cost in [(b0,4401408),(b1,1954944)]:
                hit=0
                first=None
                for j,t in enumerate(a0['history'],1):
                    check(t['step']==20*j,'CM missing checkpoint')
                    hit=hit+1 if max(t['ppl'])<=37 else 0
                    if hit==2 and first is None:first=t['step']
                check(a0['confirmed'] and first==a0['step'] and max(a0['service'])<=37,'CM stop')
                check(a0['training_F']==first*2048*cost,'CM FLOPs')
            ratios.append(b0['wall_s']/b1['wall_s'])
            flops.append(b0['training_F']/b1['training_F'])
            common.append((b0['wall_s']+prep)/(b1['wall_s']+prep))
            check(close(ratios[-1],z['wall_ratio']) and close(common[-1],z['with_common_rebuild_ratio']),'CM cost')
        print('CM',group or 'concurrent','median wall,training proxy,with prep',*[statistics.median(q) for q in (ratios,flops,common)])
    device=doc('evidence/device-pair.json')
    previous=doc('evidence/serial/confirm0.json')
    for key in ['base','compact+count']:
        d=device[key]
        check(d['source']==h(root/'device_cm.py') and d['device_name']=='cpu','device check')
        check(d['step']==previous[key]['step'] and d['confirmed'],'device timing')
        check(all(close(x,y) for x,y in zip(d['service'],previous[key]['service'])),'device score')
    print('Independent single-pair CPU replay matched both confirmation steps.')
    from cm_audit import main as audit_cm
    audit_cm()
    from cm_release_audit import main as audit_transfer
    audit_transfer()
    from cm_gain import main as audit_gain
    audit_gain()
    from cm_tail_audit import main as audit_tail
    audit_tail()
    from cm_net import main as audit_net
    audit_net()
    from vocab_audit import main as audit_vocab
    from vocab_smoke_audit import main as audit_smoke
    audit_vocab()
    audit_smoke()
    from vocab_joint_audit import main as audit_joint
    audit_joint()
    from vocab_mdl_audit import main as audit_mdl
    audit_mdl()
    from joint_raw_audit import main as audit_raw
    audit_raw()
    from byte4_audit import main as audit_byte4
    audit_byte4()
    from five_audit import main as audit_five
    audit_five()
    from six_audit import main as audit_six
    audit_six()
    print('Evidence replay OK. CPU records only, including pinned native Gloo CI. No GPU credit.')
if __name__=='__main__':main()

