import unittest, tempfile, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_dose68 as m
from mnsd_prospective_width import analyze_hull, CFG
from test_mnsd_crossmodel_width import ToyEncoder,Toy
from mnsd_metric_certificate import helmert

class Tests(unittest.TestCase):
    def test_pair_bounds(self):
        A=np.array([[0.,4.],[4.,0.]]);R=np.array([[0.,.01],[.01,0.]]);H=np.array([[0.,1.],[1.,0.]])
        a=m.bound_pair(A,R,H,1.,100.)
        self.assertAlmostEqual(a['k0_pair_lower'],1.5);self.assertAlmostEqual(a['all_rank_pair_lower'],1.)
        self.assertEqual(m.bound_pair(A,R,H,1.,500.)['k0_pair_lower'],0.)
    def test_known_dimensions(self):
        for d,b in [(2,16),(3,32),(4,64),(5,180)]:
            p=m.plan(np.ones(d),b,margin=1e6);X=p['vertices'];z=np.zeros((len(X),1));de=np.zeros((d,1))
            for k in [d-1,d]:
                Y=X[:,:k]@helmert(16)[:k];a,_=m.certificate(X,Y,X,1.,1.,p['cells'],z,z,de,(0.,1e-3))
                self.assertEqual(a['gains']['fixed_500']['rank_excluded'],k==d,(d,k,a['gains']['fixed_500']['q_int']))
                if k==d:self.assertEqual(a['gains']['fixed_500']['exact_dimension'],d)
                self.assertGreaterEqual(a['relative_scale_upper'],1.)
    def test_constant(self):
        p=m.plan(np.ones(2),16,margin=1e6);X=p['vertices'];z=np.zeros((len(X),1));a,_=m.certificate(X,np.zeros((len(X),16)),X,1.,1.,p['cells'],z,z,np.zeros((2,1)),(0.,.001));self.assertEqual(a['gains']['fixed_500']['raw_lower'],0.);self.assertEqual(a['gains']['fixed_500']['k0_pair_lower'],0.);self.assertEqual(a['gains']['intrinsic']['status'],'zero_scale')
    def test_leak(self):
        p=m.plan(np.ones(2),16,margin=1e6);X=p['vertices'];a,_=m.certificate(X,X@helmert(16)[:2],X,1.,1.,p['cells'],X,np.zeros_like(X),np.eye(2),(0.,.001));self.assertFalse(a['gains']['fixed_500']['rank_excluded']);self.assertEqual(a['gains']['fixed_500']['k0_pair_lower'],0.)
    def test_lp(self):
        D=np.vstack([np.eye(2),-np.eye(2)]);c=np.full(4,.125);cost=np.ones(4);co,info=m.lp_extremes(c,D,D[:,0][None,:],cost,1.,1.,np.array([0.,1.]));self.assertEqual(info['status'],'ok');self.assertAlmostEqual(info['relaxed_objective_span'],2.);self.assertTrue(np.allclose(co@D[:,0],0.));self.assertTrue(np.all(co>=0));self.assertTrue(np.all(co.sum(1)<=1.+1e-9))
    def test_support_cuts(self):
        D=np.vstack([np.eye(2),-np.eye(2)]);c=np.full(4,.125);cost=np.ones(4);B=np.stack([D[:,0],4*D[:,1]]);z=np.array([2.,0.]);co,info=m.lp_extremes(c,D,B[[0]],cost,1.,1.,np.array([0.,1.]),(z,B,[0]));self.assertEqual(info['status'],'ok');self.assertTrue(any(t['cuts']>0 for t in info['solver_traces'][0]));self.assertLessEqual((z+B@co[0])[1],2.+1e-8);self.assertGreater((co[0]@D)[1],.49)
    def test_unit_resume_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json';link={'a':1};a=m.unit(p,link,lambda:({'status':'ok'},{'x':1}));self.assertEqual(a,m.unit(p,link,lambda:self.fail('recomputed')))
            with self.assertRaises(ValueError):m.unit(p,{'a':2},lambda:None)
            e=json.loads(p.read_text());e['payload']['raw']['x']=2;p.write_text(json.dumps(e))
            with self.assertRaises(ValueError):m.unit(p,link,lambda:None)
    def test_end_to_end(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r=analyze_hull(lm,enc,dict(text='toy'),[0,1],h,D,CFG,1.,2.,'qwen',{4:16,5:20});self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1]);old={'common_radius':r['panels']['5']['radius']}
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);link={'test':1};progress=[];a=m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',old,t,link,lambda *x:progress.append(x),budgets={2:8,3:12,4:16,5:20})
            self.assertEqual(len(progress),13);self.assertEqual(a['boundary']['status'],'ok');self.assertEqual(a['boundary']['objectives'],32);self.assertGreater(a['boundary']['groups']['all']['gains']['fixed_500']['k0_pair_lower'],0.)
            for dim,v in a['panels'].items():
                for label,p in v['doses'].items():
                    self.assertEqual(p['status'],'ok');self.assertEqual(p['excluded_rank'],int(dim)-1)
            before=lm.calls;after=m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',old,t,link,lambda *x:None,budgets={2:8,3:12,4:16,5:20});self.assertEqual(before,lm.calls);self.assertEqual(a,after);json.dumps(a,allow_nan=False);self.assertEqual(m.counts({'qwen/000':a})['eligible'],1)
    def test_counts_failures(self):
        a=m.counts({'a':dict(status='ineligible')});self.assertEqual(a['observed'],1);self.assertEqual(a['eligible'],0)
if __name__=='__main__':unittest.main()
