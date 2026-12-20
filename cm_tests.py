"""CPU tests for reduced shapes only. Full 70B tensors are never materialized."""
import unittest,torch,numpy as np,json,math,copy,hashlib,tempfile
from pathlib import Path
from torch.nn import functional as F
from safetensors.torch import load_file
from model import LM
from cm import Count3
from cm_policy import next_distribution,observed,weight
from sparse import Sparse
from cm_experts import HybridLM,Experts,layout,owned_forward,window_sdpa
from cm_plan import load,count,topology,ranks,pairs,plan
from cm_guard import evaluate,COMPONENTS,sealed
from cm_growth import transfer,lift
from cm_review import review

def mini():
    q=load()
    return dict({**q['common'],**q['conditional']},d=64,ff=96,expert_ff=32,layers=6,
                heads=4,kv=2,seq=16,vocab=128,window=5,tile=4,experts=8,ce_chunk=9)
def logit_source():
    return np.array([1,5,6,7,4,1,5,3,7,1,5,6,7,2,1,2,4,3,1])
class Numerical(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(70003)
        torch.use_deterministic_algorithms(True)
    def test_distribution_matches_every_target(self):
        v=8
        p=json.loads(Path('cfg/cm-v2.json').read_text())['gate']
        for tab in (Count3(logit_source(),v),Sparse(logit_source(),v)):
            for prefix in ([1],[0,0],[1,5,6],[5,3,7]):
                x=np.tile(prefix,(v,1))
                y=np.tile(np.arange(v)[:,None],(1,len(prefix)))
                neural=np.arange(1,v+1)/36.
                for gate in [p,None]:
                    obs=observed(tab,x,y,np.broadcast_to(neural[:,None],y.shape),320,gate)[:,-1]
                    gen=next_distribution(tab,prefix,neural,320,gate)
                    np.testing.assert_allclose(gen,obs,rtol=0,atol=1e-12)
                    self.assertAlmostEqual(float(gen.sum()),1.)
    def test_gate_never_reads_suffix(self):
        tab=Sparse(logit_source(),8)
        p=json.loads(Path('cfg/cm-v2.json').read_text())['gate']
        x=np.array([[1,5,6,7,2],[1,5,6,1,0]])
        z=weight(tab,x,42,p)
        np.testing.assert_array_equal(z[0,:3],z[1,:3])
        self.assertTrue((z>=0).all() and (z<=1).all())
    def test_window_reference_and_gradients(self):
        for length,window,tile in [(17,4,3),(16,1,5),(9,16,2)]:
            x=[torch.randn(2,4,length,8,requires_grad=True) for _ in range(3)]
            pos=torch.arange(length)
            diff=pos[:,None]-pos[None,:]
            mask=(diff>=0)&(diff<window)
            self.assertEqual(mask.sum().item(),pairs(length,window))
            ref=F.scaled_dot_product_attention(*x,attn_mask=mask)
            out=window_sdpa(*x,window,tile)
            torch.testing.assert_close(out,ref,atol=1e-6,rtol=1e-5)
            for a,b in zip(torch.autograd.grad(ref.sum(),x),torch.autograd.grad(out.sum(),x)):
                torch.testing.assert_close(a,b,atol=3e-6,rtol=1e-5)
    def test_exact_topk_backward(self):
        m=Experts(mini())
        x=torch.randn(24,64,requires_grad=True)
        y,c=m(x)
        ids,w=m.select(x)
        raw=torch.stack([q(x) for q in m.routed],dim=1)
        expected=m.shared(x)+(raw[torch.arange(len(x))[:,None],ids]*w[:,:,None]).sum(1)
        torch.testing.assert_close(y,expected,atol=1e-6,rtol=1e-5)
        self.assertEqual(int(c.sum()),48)
        self.assertTrue(torch.all(ids[:,0]!=ids[:,1]))
        for u,v in zip(torch.autograd.grad(y.sum(),[x,m.router.weight]),torch.autograd.grad(expected.sum(),[x,m.router.weight])):
            torch.testing.assert_close(u,v,atol=2e-6,rtol=1e-5)
    def test_ep_pack_return_with_empty_owner(self):
        # Pure tensor oracle. A destination receives no routes. This does not test NCCL.
        experts=Experts(mini()).routed
        x=torch.randn(9,64,requires_grad=True)
        idx=torch.tensor([[0,2],[0,1],[2,3],[0,3],[1,3],[4,5],[5,0],[2,4],[5,3]])
        data,labels,n,inv=layout(x,idx,2,4)
        self.assertEqual(int(n[-1]),0)
        moved=torch.cat([owned_forward(a,b,experts[2*i:2*i+2]) for i,(a,b) in
                         enumerate(zip(data.split(n.tolist()),labels.split(n.tolist())))])[inv]
        direct=owned_forward(x.repeat_interleave(2,0),idx.flatten(),experts)
        torch.testing.assert_close(moved,direct)
        torch.testing.assert_close(torch.autograd.grad(moved.sum(),x)[0],torch.autograd.grad(direct.sum(),x)[0])
    def test_bias_is_delayed_clipped_and_not_a_weight(self):
        m=Experts(mini())
        with torch.no_grad():m.router.weight.zero_()
        x=torch.randn(8,64)
        ids,w=m.select(x)
        self.assertEqual(ids[0].tolist(),[0,1])
        _,c=m(x)
        for _ in range(200):m.rebalance(c)
        self.assertLessEqual(float(m.correction.abs().max()),.100001)
        new,w2=m.select(x)
        self.assertEqual(new[0].tolist(),[2,3])
        torch.testing.assert_close(w,w2)
    def test_whole_model_causality_and_recompute(self):
        c=mini()
        m=HybridLM(c)
        direct=HybridLM({**c,'recompute':False,'ce_chunk':0})
        direct.load_state_dict(m.state_dict())
        x=torch.randint(0,128,(2,16))
        y=torch.randint(0,128,(2,16))
        z=x.clone()
        z[:,9:]=(z[:,9:]+11)%128
        m.eval()
        with torch.no_grad():
            torch.testing.assert_close(m(x)[0][:,:9],m(z)[0][:,:9],atol=1e-6,rtol=1e-6)
        with self.assertRaises(ValueError):m.update_bias(m(x)[1])
        m.train()
        one,h=m(x,y)
        two,g=direct(x,y)
        torch.testing.assert_close(one,two)
        torch.testing.assert_close(h,g)
        self.assertTrue(torch.all(h.sum(-1)==64))
        one.backward()
        two.backward()
        for v,w in zip(m.parameters(),direct.parameters()):
            if v.grad is None:self.assertIsNone(w.grad)
            else:torch.testing.assert_close(v.grad,w.grad,atol=3e-6,rtol=1e-4)
        self.assertTrue(all(t.count_nonzero()==0 for n,t in m.named_buffers() if n.endswith('correction')))
        with self.assertRaises(ValueError):m.update_bias(h[:-1])
        m.update_bias(h)
        self.assertTrue(any(t.count_nonzero()>0 for n,t in m.named_buffers() if n.endswith('correction')))
    def test_mesh_is_partition_and_rejects_invalid(self):
        q=load()
        for k in ('dense','conditional'):
            c={**q['common'],**q[k]}
            ids,g=ranks(c)
            self.assertEqual(len(ids),512)
            for group in g['ep'].values():self.assertEqual(len(set(ids[i]['node'] for i in group)),1)
            self.assertEqual(len(g['pp']['0/0/0']),8)
            with self.assertRaises(ValueError):topology({**c,'global_tokens':1},k=='conditional')
        self.assertEqual(plan(False)['profiles'],json.loads(Path('evidence/cm-70b-plan.json').read_text())['profiles'])
    def test_no_hardware_credit(self):
        r=json.loads(Path('evidence/cm-70b-plan.json').read_text())
        self.assertTrue(r['meta_verified'] and r['booking']==1 and not r['allow_launch'])
        for row in r['profiles']:
            for a in row['alternatives']:
                self.assertLess(a['active_including_embeddings'],a['parameters'])
                self.assertEqual(a['grid_size'],648)
                self.assertEqual(a['equal_token_cells'],81)
    def test_no_v2_score_tampering(self):
        path=Path('evidence/cm-v2')
        with tempfile.TemporaryDirectory() as root:
            for f in path.glob('*.json'):(Path(root)/f.name).write_bytes(f.read_bytes())
            fn=Path(root)/'7301-v1.json'
            d=json.loads(fn.read_text())
            d['history'][0]['ppl']=[1.,1.]
            d['history'][1]['ppl']=[1.,1.]
            fn.write_text(json.dumps(d))
            with self.assertRaises(ValueError):review(root)
def synthetic():
    # Deliberately artificial numbers for rejection tests, never published as observations.
    req=load()['requirements']
    key=lambda t:hashlib.sha256(t.encode()).hexdigest()
    proto={n:key(n) for n in ('data_hash','tokenizer_hash','split_hash','pricing_hash','workload_hash')}
    proto.update(n_requests=1,tokens_per_request=1,vocab=32768,columns='model_only')
    arm=dict(**proto,completed=True,checkpoint_verified=True,safety_reviewed=True,decontaminated=True,topology_ranks=512,
             declared_cost_coverage='all_in',total_params=69_000_000_000,active_params=69_000_000_000,
             kwh=1.,gpu_seconds=512.,processed_tokens=2,unique_tokens=2,read_bytes=1,checkpoint_bytes=1,
             wall_seconds=1.,memory_margin=.20,expert_ratio_p99=1.15,dropped_routes=0,safety_failures=0,p99_ms=100.)
    ctxs=[str(j) for j in req['required_contexts']]
    proto.update(paired_seeds=[1,2,3,4,5],baseline_commit_hash=key('b'),candidate_commit_hash=key('a'),
        thresholds={d:{c:dict(sample_hash=key(d+c),max_nll=4.,min_acc_pp=50.) for c in ctxs} for d in req['domains']})
    arm['quality']={d:{c:dict(examples=1100,sample_hash=key(d+c),nll_upper=3.,accuracy_lower_pp=55.,
                             paired_delta_nll_upper=.002,paired_delta_accuracy_lower_pp=-.1) for c in ctxs} for d in req['domains']}
    pairs=[]
    for seed in proto['paired_seeds']:
        row=dict(seed=seed)
        for name,factor in [('base',5.),('candidate',1.)]:
            obj=copy.deepcopy(arm)
            obj.update(seed=seed,trace_hash=key(name+str(seed)),commit_hash=key('b' if name=='base' else 'a'),
                       cost_usd={k:factor for k in COMPONENTS})
            row[name]=obj
        pairs.append(row)
    return dict(schema=1,scope='offline_review',protocol=proto,pairs=pairs)
class Guard(unittest.TestCase):
    def test_positive_control_cannot_book_credit(self):
        out=evaluate(synthetic())
        self.assertTrue(out['eligible_for_independent_review'])
        self.assertFalse(out['hardware_accepted'] or out['auto_promote'])
        self.assertEqual(out['booked_multiplier'],1.)
    def test_bad_data_rejected(self):
        for field,value in [('dropped_routes',1),('safety_failures',1),('memory_margin',.14),('p99_ms',106),('expert_ratio_p99',1.3)]:
            b=synthetic()
            b['pairs'][3]['candidate'][field]=value
            self.assertFalse(evaluate(b)['eligible_for_independent_review'])
    def test_missing_cost_and_unmatched_workload(self):
        for k in ('training','service','communication_extra','recovery','review','synthetic'):
            b=synthetic()
            del b['pairs'][1]['candidate']['cost_usd'][k]
            with self.assertRaises(ValueError):evaluate(b)
        b=synthetic()
        b['pairs'][0]['candidate']['n_requests']=2
        with self.assertRaises(ValueError):evaluate(b)
    def test_duplicate_and_nan_rejected(self):
        b=synthetic()
        b['pairs'][0]['candidate']['trace_hash']=b['pairs'][1]['base']['trace_hash']
        with self.assertRaises(ValueError):evaluate(b)
        b=synthetic()
        b['pairs'][0]['base']['cost_usd']['training']=float('nan')
        with self.assertRaises(ValueError):evaluate(b)
    def test_cherry_picking_rejected(self):
        b=synthetic()
        del b['pairs'][4]
        with self.assertRaises(ValueError):evaluate(b)
        b=synthetic()
        b['pairs'][2]['candidate']['quality']['tail']['4096']['paired_delta_accuracy_lower_pp']=-.501
        self.assertFalse(evaluate(b)['eligible_for_independent_review'])
        b=synthetic()
        b['pairs'][2]['candidate']['quality']['zh']['2048']['paired_delta_nll_upper']=.01
        self.assertFalse(evaluate(b)['eligible_for_independent_review'])
        b=synthetic()
        b['pairs'][1]['candidate']['cost_usd']['recovery']=1e4
        self.assertFalse(evaluate(b)['eligible_for_independent_review'])
    def test_unsealed_plan_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'bundle.json'
            f.write_text(json.dumps(synthetic()))
            with self.assertRaises(ValueError):sealed(f,'0'*64)
if __name__=='__main__':unittest.main(verbosity=2)

