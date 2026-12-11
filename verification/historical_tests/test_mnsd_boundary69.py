import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_boundary69 as m
import mnsd_dose68 as dose
from mnsd_prospective_width import analyze_hull,CFG
from test_mnsd_crossmodel_width import ToyEncoder,Toy
from mnsd_metric_certificate import helmert

class Tests(unittest.TestCase):
    def test_lp_recentering(self):
        c=np.array([.1,.3,.1,.1]);M=np.vstack([np.eye(2),-np.eye(2)])*.5
        z=np.array([2.,0.]);B=np.zeros((2,4));cost=np.ones(4)
        x,trace=m.center_lp(c,M,z,B,[0],cost,1.,1.)
        self.assertAlmostEqual(x[-1],.5);self.assertTrue(np.allclose(x[:-1],.25))
        self.assertEqual(trace[-1]['status'],0)
    def test_lp_support_cuts(self):
        c=np.array([.15,.15,.15,.15]);M=np.vstack([np.eye(2),-np.eye(2)])*.5
        B=np.array([[0.,0.,0.,0.],[4.,0.,-4.,0.],[-4.,0.,4.,0.]])
        x,t=m.center_lp(c,M,np.array([1.,0.,0.]),B,[0],np.ones(4),1.,1.)
        self.assertAlmostEqual(x[-1],.25);self.assertGreater(t[-1]['cuts'],0)
        self.assertLessEqual(np.max(B[1:]@x[:-1]+x[-1]*np.linalg.norm(B[1:]@M,axis=1)),1.+1e-9)
    def test_asymmetric_ray(self):
        c=np.array([.1,.3]);M=np.eye(2);V=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        B=np.zeros((2,2));q=m.ray_limits(c,M,V,np.array([2.,0.]),B,[0],np.ones(2),1.,1.)
        np.testing.assert_allclose(q,[.6,.1,.6,.3]);self.assertNotEqual(q[0],q[1])
    def test_ray_support(self):
        c=np.array([.2,.2]);M=np.eye(2);V=np.array([[1.,0.],[-1.,0.]])
        B=np.array([[0.,0.],[5.,0.]])
        q=m.ray_limits(c,M,V,np.array([2.,0.]),B,[0],np.ones(2),1.,1.)
        np.testing.assert_allclose(q,[.2,.2])
    def test_asymmetric_certificate_known_rank(self):
        p=m.plan(np.ones(4),64,margin=1e6);W=p['vertices'];X=W*(1+.12*W[:,0,None]);zero=np.zeros((len(X),1));de=np.zeros((4,1))
        for rank in (3,4):
            Y=X[:,:rank]@helmert(16)[:rank];a,_=dose.certificate(X,Y,X,1.,1.,p['cells'],zero,zero,de,(0.,.001))
            self.assertEqual(a['gains']['fixed_500']['rank_excluded'],rank==4)
            if rank==4:self.assertEqual(a['gains']['fixed_500']['exact_dimension'],4)
    def test_surrogate(self):
        p=m.plan(np.ones(4),48,margin=1e6);V=p['vertices'];a=m.surrogate(V,np.ones(4),p['cells'],1.);b=m.surrogate(2*V,np.ones(4),p['cells'],1.);self.assertGreater(a,0.);self.assertAlmostEqual(b,2*a)
    def test_radial(self):
        p=m.plan(np.ones(2),16,margin=1e6);V=p['vertices'];c=np.array([.1,.2]);M=np.eye(2);P=.09*V
        B=np.zeros((2,2));Q,meta=m.radial_design(c,M,P,np.array([2.,0.]),B,[0],np.ones(2),dict(rho=1.,cap=1.),np.ones(2),p['cells'],1.)
        self.assertEqual(Q.shape,P.shape);self.assertTrue(np.all(np.linalg.norm(Q,axis=1)>=.09-1e-12));self.assertTrue(np.all(c+Q>=-1e-12));self.assertTrue(np.all((c+Q).sum(1)<=1.+1e-12));self.assertFalse(np.allclose(Q[::2],-Q[1::2]))
    def test_end_to_end(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r=analyze_hull(lm,enc,dict(text='toy'),[0,1],h,D,CFG,1.,2.,'qwen',{4:16,5:20});self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1]);old={'common_radius':r['panels']['5']['radius']}
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);link={'test':1};budgets={4:16,5:20};prev=dose.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',old,p/'v68',link,lambda *x:None,budgets=budgets)
            progress=[];a=m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',prev,p/'v69',link,lambda *x:progress.append(x),budgets=budgets)
            self.assertEqual(len(progress),8)
            for dim,v in a['panels'].items():
                self.assertTrue(v['baseline_reproduced'])
                for arm,o in v['arms'].items():self.assertEqual(o['status'],'ok',(dim,arm,o));self.assertEqual(o['pairs'],budgets[int(dim)])
            before=lm.calls;b=m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',prev,p/'v69',link,lambda *x:None,budgets=budgets);self.assertEqual(a,b);self.assertEqual(before,lm.calls);json.dumps(a,allow_nan=False)
            c=m.counts({'qwen/000':a});self.assertEqual(c['panels']['5/radial']['completed'],1)
            path=p/'v69'/'dim5_radial.json';e=json.loads(path.read_text());e['payload']['summary']['pairs']=0;path.write_text(json.dumps(e))
            with self.assertRaises(ValueError):m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',prev,p/'v69',link,lambda *x:None,budgets=budgets)
    def test_counts_ineligible(self):
        self.assertEqual(m.counts({'x':dict(status='source_no_reference_panel')})['eligible'],0)
if __name__=='__main__':unittest.main()
