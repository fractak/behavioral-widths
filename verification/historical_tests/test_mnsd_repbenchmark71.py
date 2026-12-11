import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_repbenchmark71 as m
from test_mnsd_crossmodel_width import ToyEncoder,Toy

class Tests(unittest.TestCase):
    def test_behavior_enclosures(self):
        rng=np.random.default_rng(67);Y=rng.normal(size=(12,16)).astype(np.float32).astype(float);a,b=m.behavior_intervals(Y);z=Y-Y.mean(1,keepdims=True);d=np.linalg.norm(z[:,None]-z[None,:],axis=2);self.assertTrue(np.all(a<=d+1e-15));self.assertTrue(np.all(b>=d-1e-15))
    def test_linear_intervals_and_scale(self):
        rng=np.random.default_rng(67);X=rng.normal(size=(10,12));U=np.linalg.qr(rng.normal(size=(12,5)))[0];l,h,s=m.linear_distances(X,U);z=(X-X[0])@U/s;d=np.linalg.norm(z[:,None]-z[None,:],axis=2);self.assertTrue(np.all(l<=d+1e-14));self.assertTrue(np.all(h>=d-1e-14));self.assertGreaterEqual(s,1)
        with self.assertRaises(ValueError):m.linear_distances(X,U*2)
    def test_width0(self):
        X=np.array([[0.],[1.],[-1.]]);Y=np.zeros((3,16));Y[:,0]=X[:,0];Y[:,1]=-X[:,0];A,Ah=m.behavior_intervals(Y);Hlo,Hhi=m.phys.squared_interval(X);r=np.zeros_like(A);a=m.width0(A,Ah,r,r,Hhi,1.,2.);self.assertGreater(a['lower'],1.4);self.assertGreaterEqual(a['upper'],a['lower']);l,h,_=m.linear_distances(X,np.eye(1));b=m.width0(A,Ah,l,h,Hhi,1.,2.);self.assertTrue(b['exact_zero']);self.assertEqual(b['upper'],0.);c=m.width0(A,Ah,l,h,Hhi,1.,.5);self.assertGreater(c['lower'],.9);self.assertLess(c['upper']-c['lower'],1e-10)
    def test_critical_gain(self):
        X=np.array([[0.],[1.],[-1.]]);Y=np.zeros((3,16));Y[:,0]=X[:,0];Y[:,1]=-X[:,0];A,Ah=m.behavior_intervals(Y);l,h,_=m.linear_distances(X,np.eye(1));c=m.critical_gain(A,Ah,l,h,1.);self.assertLessEqual(c['lower'],np.sqrt(2));self.assertGreaterEqual(c['upper'],np.sqrt(2));z=np.zeros_like(A);c=m.critical_gain(A,Ah,z,z,1.);self.assertTrue(c['lower_infinite']);self.assertTrue(c['upper_unbounded'])
    def test_fit_determinism(self):
        D=np.vstack([np.eye(20),-np.eye(20)]);V=np.eye(20)[:,:15];X=np.vstack([V.T,-V.T]);Y=X@np.eye(20,16);a,info=m.basis_fit(D,X,Y,V,0,16);b,inf=m.basis_fit(D,X,Y,V,0,16);self.assertEqual(info,inf)
        for k in a:np.testing.assert_array_equal(a[k],b[k]);np.testing.assert_allclose(a[k].T@a[k],np.eye(a[k].shape[1]),atol=1e-12)
    def test_neutral_fixed_geometry(self):
        D=np.vstack([np.eye(20),-np.eye(20)]);h=np.zeros(20);c=np.ones(len(D))*.5/len(D);cost=np.ones(len(D));a=m.neutral_design(h,D,c,cost,1.,0,20);b=m.neutral_design(h,D,c,cost,1.,0,20);self.assertEqual(a,b);self.assertEqual(a['status'],'ok');self.assertEqual(len(set(a['state_hashes'])),40)
    def test_native_support_changes(self):
        class Enc:
            k=1;Wd=torch.eye(2,dtype=torch.float64)
            def encode(self,x):return np.asarray(x)+1
        e=Enc();X=np.array([[2.,0.],[0.,2.]]);r=m.native_codes(e,X,'qwen',1.,1.);self.assertEqual(r['status'],'ok');l,h=m.native_distances(r);d=3*np.sqrt(2);self.assertLessEqual(l[0,1],d);self.assertGreaterEqual(h[0,1],d)
        r=m.native_codes(e,np.array([[1.,1.],[0.,2.]]),'qwen',1.,1.);self.assertEqual(r['status'],'uncertain_native_support');self.assertEqual(r['uncertain'],[0])
    def test_topology_known_rank(self):
        p=m.plan(np.ones(5),128,margin=1e6);X=p['vertices'];Y=X@m.dose.helmert(16)[:5];A,Ah=m.behavior_intervals(Y);_,Hhi=m.phys.squared_interval(X);R=np.zeros_like(A);a,w=m.topology(A,Ah,R,Hhi,1.,.75,p['cells'],2.,True);self.assertTrue(a['direct']['0.001']);self.assertTrue(a['exact5']['0.001']);self.assertIsNotNone(w)
        _,r,_=m.linear_distances(X,np.eye(5));a,w=m.topology(A,Ah,r,Hhi,1.,.75,p['cells'],2.,True);self.assertFalse(a['direct']['0.0'])
    def test_missing_reference_denominator(self):
        a=m.summary({'qwen/003':dict(task='ioi',fiber=dict(status='not_reference_eligible'))});g=a['fiber/all/all'];self.assertEqual(g['observed'],1);self.assertEqual(g['planned'],64);self.assertEqual(g['completed'],0)
    def test_hooked_cached_and_neutral(self):
        d=20;enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];base=ToyEncoder(d);enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        v=m.v;r,raw=v.setup_hull(lm,enc,dict(text='toy'),[0,1],h,D,1.,2.,'qwen');self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1],clean_margin=1.,setup_forwards=lm.calls,gradients=lm.grads)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);v.unit(p/'reference.json',dict(test=1,stage='reference'),lambda:(r,raw));row=v.analyze(lm,enc,r,raw,1.,2.,'qwen',p,dict(test=1),lambda *x:None,budget=20)
            r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=m.context_reference(p,row);fit,_=m.make_fit(D,rx,ry,D.T@M,0,1)
            before=lm.calls;res,w=m.fiber_eval(p,row,r,raw,h,D,W,DE,ref,M,cost,fit,1);self.assertEqual(before,lm.calls);self.assertEqual(res['status'],'ok');self.assertEqual(res['representations']['sae']['topology']['500.0']['method'],'verified_v70_reuse');json.dumps(res,allow_nan=False)
            de=m.neutral_design(h,D,c,cost,r['cap'],0,20);self.assertEqual(de['status'],'ok');s,b=m.neutral_measure(lm,enc,r,h,D,cost,de,'qwen',1.,2.);self.assertEqual(s['forwards'],81);res,w=m.neutral_eval(r,h,D,cost,de,dict(summary=s,raw=b),fit,1);self.assertEqual(res['status'],'ok');self.assertEqual(res['new_forwards'],81);self.assertEqual(res['representations']['sae']['status'],'ok');json.dumps(res,allow_nan=False)
    def test_checkpoint_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.json';a=m.v.unit(p,dict(stage='test'),lambda:(dict(status='ok'),{}));self.assertEqual(a,m.v.unit(p,dict(stage='test'),lambda:self.fail('repeated')));self.assertRaises(ValueError,m.v.read_unit,p,dict(stage='other'))
if __name__=='__main__':unittest.main()
