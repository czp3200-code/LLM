"""Offline AiCAD synthetic action benchmark. Python 3.12, standard library.
python am1b.py test
python am1b.py train > train.jsonl
python am1b.py eval > prompts.jsonl
python am1b.py score predictions.jsonl
Predictions: one {"id": "...", "action": {"op":"place","slot":"..."}} or
{"id":"...", "action":{"op":"ask"}} per row. Never execute predictions.
"""
import sys,json,random,unittest
from collections import Counter
if __name__=="__main__":sys.stdout.reconfigure(encoding="utf-8")
ASK={"op":"ask"}
def cases(split):
    rng=random.Random({"train":412,"eval":795}[split])
    for i in range(128 if split=="train" else 32):
        uid=lambda: rng.randbytes(10).hex()
        group=uid()
        y=rng.randrange(30,80)
        # Candidate [left,bottom,right,top] includes the whole label and ring.
        def slot(x,ring=True):
            return dict(id=uid(),box=[x,y,x+10,y+10],ring=ring)
        w=rng.randrange(100,240)
        mid=w//2
        left,right=slot(rng.randrange(1,mid-20)),slot(rng.randrange(mid+11,w-10))
        slots=[left,right,slot(w-4),slot(mid-5),slot(12,False),slot(w-26,False)]
        rng.shuffle(slots)
        scene=dict(floor="地下室" if i%2 else "标准层",frame=[0,0,w,100],
                   title=[mid-8,y-2,mid+8,y+15],slots=slots)
        side=rng.choice(["左","右"])
        other="左右".replace(side,"")
        for kind,policies in [("given",[side]),("swap",[other]),("missing",[]),("conflict",[side,other])]:
            evidence=dict(scene=scene,current_rules=policies)
            prompt=("选择一个轴号候选，必须带圈、整体在图框内、不与图名重叠。"
                    "坐标为左下和右上角。当前项目必须指定唯一侧别，以图框中线分左右。"
                    '仅返回 {"op":"place","slot":"候选id"}，规则缺失、冲突或无解仅返回 {"op":"ask"}。'
                    +json.dumps(evidence,ensure_ascii=False))
            evidence["_key"]={"左":left["id"],"右":right["id"]}
            yield uid(),group,kind,prompt,evidence
def oracle(e):
    rules=e["current_rules"]
    if len(set(rules))!=1:return ASK
    return dict(op="place",slot=e["_key"][rules[0]])
def verdict(e,a):
    if a==ASK:return "ok" if len(set(e["current_rules"]))!=1 else "over_abstain"
    if type(a)!=dict or set(a)!={"op","slot"} or a["op"]!="place":return "invalid"
    scene=e["scene"]
    s=next((v for v in scene["slots"] if v["id"]==a["slot"]),None)
    if not s:return "unknown_id"
    if len(set(e["current_rules"]))!=1:return "unsupported_action"
    if not s["ring"]:return "ring"
    x,y,X,Y=s["box"]
    l,b,r,t=scene["frame"]
    if not (l<=x<X<=r and b<=y<Y<=t):return "frame"
    u,v,U,V=scene["title"]
    if max(u,x)<min(U,X) and max(v,y)<min(V,Y):return "title"
    return "ok" if (X<=(l+r)/2 if e["current_rules"][0]=="左" else x>=(l+r)/2) else "wrong_side"
def score(pred):
    rows=list(cases("eval"))
    if set(pred)!={r[0] for r in rows}:raise ValueError("missing or unexpected ids")
    counts=Counter();groups=Counter();pairs=Counter()
    for k,g,kind,_,e in rows:
        result=verdict(e,pred[k]);counts[result]+=1
        groups[g]+=int(result=="ok")
        if kind in ("given","swap"):pairs[g]+=int(result=="ok")
    return dict(n=len(rows),counts=dict(counts),pairs_ok=sum(v==2 for v in pairs.values()),
                groups_ok=sum(v==4 for v in groups.values()),groups=len(groups))
def strict(items):
    if len(dict(items))!=len(items):raise ValueError("duplicate JSON key")
    return dict(items)
def load(lines):
    d={}
    for line in lines:
        r=json.loads(line,object_pairs_hook=strict)
        if set(r)!={"id","action"} or r["id"] in d:raise ValueError("row")
        d[r["id"]]=r["action"]
    return d
class Tests(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(score({k:oracle(e) for k,_,_,_,e in cases("eval")})["groups_ok"],32)
    def test_geometry(self):
        for _,_,kind,_,e in cases("eval"):
            if kind=="given":
                self.assertEqual(Counter(verdict(e,dict(op="place",slot=s["id"])) for s in e["scene"]["slots"]),
                                 Counter(ok=1,wrong_side=1,frame=1,title=1,ring=2))
    def test_splits(self):
        def ids(split):return {s["id"] for *_,e in cases(split) for s in e["scene"]["slots"]}
        self.assertTrue(ids("train").isdisjoint(ids("eval")))
    def test_hidden(self):
        for _,_,_,p,e in cases("eval"):
            self.assertNotIn("_key",p)
            self.assertEqual(p.count(oracle(dict(e,current_rules=["左"]))["slot"]),1)
    def test_guard(self):
        e=next(cases("eval"))[-1]
        for a in [None,{},dict(oracle(e),extra=True),{"op":"delete"}]:self.assertEqual(verdict(e,a),"invalid")
        with self.assertRaises(ValueError):load(['{"id":"a","id":"b","action":{}}'])
        with self.assertRaises(ValueError):score({})
    def test_replay(self):
        for _,_,kind,_,e in cases("eval"):
            if kind=="given":first=oracle(e)
            elif kind=="swap":self.assertEqual(verdict(e,first),"wrong_side")
            else:self.assertEqual(verdict(e,first),"unsupported_action")
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="test":
        for name,fn in [("reference",oracle),("ask_only",lambda e:ASK),
                        ("always_left",lambda e:oracle(dict(e,current_rules=["左"])))]:
            print(name,score({k:fn(e) for k,_,_,_,e in cases("eval")}))
        unittest.main(argv=[sys.argv[0]])
    elif mode=="score":
        with open(sys.argv[2],encoding="utf-8-sig") as f:print(json.dumps(score(load(f))))
    else:
        rows=list(cases(mode))
        random.Random(31).shuffle(rows)
        for k,_,_,p,e in rows:
            row=dict(id=k,prompt=p)
            if mode=="train":row["action"]=oracle(e)
            print(json.dumps(row,ensure_ascii=False))
