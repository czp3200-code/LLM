"""Teacher local loss for splits and pair proposals. No benchmark access."""
from collections import Counter,defaultdict
from pathlib import Path
import json,math
from byte_vocab import ByteVocab,BREAK
from joint_raw import plan,parent,ROOT
from vocab_context import required
from token_reference import check,stream,digest

def events(v,s):
    prev=256;history=[]
    for part in BREAK.split(s):
        if not part:continue
        raw=part.encode()
        ids=list(v.block(raw,prev))
        if not BREAK.fullmatch(part):
            for j,t in enumerate(ids):
                yield t,ids[j+1] if j+1<len(ids) else None,tuple(([1]+history)[-12:])
                history.append(t)
        else:history.extend(ids)
        prev=raw[-1]

def local_cost(m,examples):
    import torch
    out=[]
    with torch.inference_mode():
        for i in range(0,len(examples),128):
            chunk=examples[i:i+128]
            x=torch.nn.utils.rnn.pad_sequence([torch.tensor(p,dtype=torch.long) for p,a,b in chunk],batch_first=True) # [B,T]
            h=m.model(x)[torch.arange(len(chunk)),[len(p)-1 for p,a,b in chunk]] # [B,D]
            nll=-m.lm_head(h).log_softmax(-1)/math.log(2) # [B,V]
            out.extend(float(nll[j,a]) for j,(_,a,_) in enumerate(chunk))
    return out

def propose(rows,v):
    import torch
    from vocab_joint import load
    torch.set_num_threads(2)
    m,h=load('balanced-mix')
    check(h==json.loads(Path('evidence/vocab32-bpb.json').read_bytes())['arms']['balanced-mix']['checkpoint'],'teacher')
    keep=required(True)
    rev={b:i for i,b in v.table.items()}
    counts=Counter();pairs=Counter();first={};contexts={}
    for s in rows:
        for a,b,p in events(v,s):
            counts[a]+=1
            first.setdefault(a,p)
            if b is not None:
                pairs[a,b]+=1
                contexts.setdefault((a,b),p)
    trials=[];queries=[]
    def add(kind,key,p,a,b,old=None):
        pos=len(queries)
        queries.extend([(p,a,None),((p+(a,))[-12:],b,None)])
        if old is not None:queries.append((p,old,None))
        trials.append((kind,key,pos))
    for (a,b),n in pairs.items():
        word=v.table[a]+v.table[b]
        if n<6 or word in rev or len(word)>32:continue
        try:word.decode()
        except UnicodeDecodeError:continue
        add('merge',(a,b),contexts[a,b],a,b)
    for t,n in counts.items():
        word=v.table[t]
        if n>4 or len(word)<2 or word in keep:continue
        choices=[(rev[word[:j]],rev[word[j:]]) for j in range(1,len(word)) if word[:j] in rev and word[j:] in rev]
        if choices:
            a,b=max(choices,key=lambda x:(counts[x[0]]+1)*(counts[x[1]]+1))
            add('split',t,first[t],a,b,t)
    scores=local_cost(m,queries)
    merges=[];splits=[];total=sum(counts.values())
    for kind,key,j in trials:
        two=scores[j]+scores[j+1]
        if kind=='merge':
            a,b=key;n=pairs[key];word=v.table[a]+v.table[b]
            estimated=math.log2((total+32768)/(n+1))
            gain=n*(two-estimated)-8*len(word)-32
            if gain>0:merges.append((gain,a,b,two,estimated,n))
        else:
            one=scores[j+2]
            if one>two:splits.append((one-two,key,one,two))
    # Preserve the parts required to realize a split and all merge components.
    locked={t for _,a,b,*_ in merges for t in (a,b)}
    for kind,key,j in trials:
        if kind=='split' and scores[j+2]>scores[j]+scores[j+1]:
            locked.update([queries[j][1],queries[j+1][1]])
    slots=[s for s in sorted(splits,reverse=True) if s[1] not in locked]
    # Unused entries are fallback capacity only, never counted as loss-driven splits.
    unused=[t for t,w in v.table.items() if len(w)>1 and w not in keep and not counts[t] and t not in locked]
    unused.sort(key=lambda t:(v.counts[0].get(t,0),t))
    slots.extend((0,t,0,0) for t in unused)
    changes=[];seen=set()
    for gain,a,b,two,estimated,n in sorted(merges,reverse=True):
        word=v.table[a]+v.table[b]
        if word in seen:continue
        if len(changes)>=min(256,len(slots)):break
        delta,t,old,alt=slots[len(changes)]
        seen.add(word)
        changes.append(dict(slot=t,a=a,b=b,pair_bits=two,estimate=estimated,n=n,gain=gain,old_bits=old,split_bits=alt))
    return dict(teacher=h,queries=len(queries),splits_tested=sum(k=='split' for k,_,_ in trials),
                favorable=len(splits),changes=changes)

def main():
    rows=[s for step in plan() for block in step for s in block]
    report=propose(rows,parent())
    print({k:v for k,v in report.items() if k!='changes'},len(report['changes']),flush=True)
    (ROOT/'feedback.json').write_bytes(stream(report))
if __name__=='__main__':main()

class Multi(ByteVocab):
    """Strictly preceding UTF-8 bytes, reset at record boundaries."""
    def fit(self,rows):
        records=defaultdict(Counter)
        for s in rows:
            raw=s.encode();pos=0
            for t in super().encode(s):
                for n in (2,4,8):
                    if pos>=n:records[raw[pos-n:pos]][t]+=1
                pos+=len(self.table[t])
        self.context={k:(sum(v.values()),dict(v)) for k,v in records.items() if sum(v.values())>=3}
        return self

    def history_cost(self,t,past):
        p=2**(-super().bits(t,past[-1] if past else 256))
        for n in (2,4,8):
            rec=self.context.get(past[-n:]) if len(past)>=n else None
            if rec:
                total,hist=rec
                p=(hist.get(t,0)+16*p)/(total+16)
        return -math.log2(p)

    def encode(self,text):
        raw=text.encode();pos=0;out=[]
        for part in BREAK.split(text):
            if not part:continue
            x=part.encode();n=len(x)
            costs=[(n+1,0)]*n+[(0,0)];choice=[None]*n
            for i in range(n-1,-1,-1):
                node=self.root
                for j in range(i,n):
                    node=node.get(x[j])
                    if node is None:break
                    if -1 not in node:continue
                    length,val=costs[j+1]
                    if length+1>costs[i][0]:continue
                    t=node[-1]
                    past=raw[max(0,pos+i-8):pos+i]
                    key=(length+1,val+round(1e6*self.history_cost(t,past)))
                    if key<=costs[i]:costs[i]=key;choice[i]=(t,j+1)
            i=0
            while i<n:
                t,i=choice[i];out.append(t)
            pos+=n
        return out

def codec(root,arm):
    check(arm in ('multi','both','swap'),'arm')
    v=parent()
    if arm!='multi':
        changes=json.loads((root/'feedback.json').read_bytes())['changes']
        table=v.table.copy()
        uni,ctx=v.counts
        used=set()
        for c in changes:
            t=c['slot']
            check(t not in used and c['gain']>0,'slot')
            used.add(t)
            table[t]=v.table[c['a']]+v.table[c['b']]
            uni[t]=c['n']
        check(required(True)<=set(table.values()),'protected words')
        for hist in ctx.values():
            for t in used:hist.pop(t,None)
        v=ByteVocab(table,[uni,ctx])
    if arm=='swap':return v
    return Multi(v.table,v.counts).fit(s for step in plan() for block in step for s in block)
