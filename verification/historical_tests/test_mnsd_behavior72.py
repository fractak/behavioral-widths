import unittest,tempfile,json,math
from pathlib import Path
from decimal import Decimal,localcontext
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_behavior72 as m
from test_mnsd_crossmodel_width import ToyEncoder,Toy

class Tests(unittest.TestCase):
    def test_exp_enclosures(self):
        with localcontext() as c:
            c.prec=80
            for g in [0.,1e-20,.1,1.,32.,63.999,64.,65.,100.,1e4]:
                l,h=m.exp_neg(np.array([g]),np.array([g]));t=(-Decimal.from_float(g)).exp();self.assertLessEqual(Decimal.from_float(float(l[0])),t);self.assertGreaterEqual(Decimal.from_float(float(h[0])),t)
    def test_probability_entropy_enclosures(self):
        rng=np.random.default_rng(67)
        for Y in [np.array([0.,0.,0.]),np.array([0.,-100.,-1e30]),np.array([1.,2.,-8.,-70.]),rng.normal(size=64)*20]:
            l,h,e=m.prob_bounds(Y,True)
            with localcontext() as c:
                c.prec=80;a=[(Decimal.from_float(float(y))-Decimal.from_float(float(Y.max()))).exp() if Y.max()-y<1000 else Decimal(0) for y in Y];p=[x/sum(a) for x in a];ent=-sum(x*x.ln() for x in p if x)
                for i,x in enumerate(p):self.assertLessEqual(Decimal.from_float(float(l[i])),x);self.assertGreaterEqual(Decimal.from_float(float(h[i])),x)
                self.assertLessEqual(Decimal.from_float(e[0]),ent);self.assertGreaterEqual(Decimal.from_float(e[1]),ent)
    def test_scalar_width_exact(self):
        Y=np.array([[0.],[1.],[3.]]);a,h=m.distances((Y,Y));r=np.abs(Y-Y.T);q=m.scalar_width(a,h,r,r,1.,.5);self.assertLessEqual(q['lower'],.75);self.assertGreaterEqual(q['upper'],.75);self.assertLess(q['upper']-q['lower'],1e-12);self.assertEqual(m.scalar_width(a,h,r,r,1.,2.)['upper'],0.)
        z=np.zeros_like(r);q=m.scalar_width(a,h,z,z,1.,2.);self.assertLessEqual(q['lower'],1.5);self.assertGreaterEqual(q['upper'],1.5)
    def test_vector_distance(self):
        rng=np.random.default_rng(67);Y=rng.normal(size=(8,16));O=m.outputs(Y,[0,1]);l,h=O['panel_prob'];a,b=m.distances((l,h));p=np.exp(Y-Y.max(1,keepdims=True));p/=p.sum(1,keepdims=True);d=np.linalg.norm(p[:,None]-p[None,:],axis=2);self.assertTrue(np.all(a<=d+1e-15));self.assertTrue(np.all(b>=d-1e-15))
    def test_shared_fit_training_and_split(self):
        D=np.vstack([np.eye(20),-np.eye(20)]);X=D[:30];Y=X[:,:16];f={'pca':np.eye(20)[:,:15],'supervised':np.eye(20)[:,5:20]};a,info=m.shared_fit([(D,X,Y,f)],0);b,inf=m.shared_fit([(D,X,Y,f)],0);self.assertEqual(info,inf)
        for k in a:np.testing.assert_array_equal(a[k],b[k]);np.testing.assert_allclose(a[k].T@a[k],np.eye(15),atol=1e-12)
        self.assertEqual([m.train_split(i) for i in range(32)].count('heldout'),16)
    def test_matched_full_hooked_pipeline(self):
        d=20;enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];base=ToyEncoder(d);enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r,raw=m.v.setup_hull(lm,enc,dict(text='toy'),[0,1],h,D,1.,2.,'qwen');self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1],clean_margin=1.)
        hh,D,W,DE,c,ref,M,sv,cost=m.v.geometry(r,raw);rx,ry,_=m.phys.states(raw['reference'],h,D,cost,m.v.CFG,r['cap']);before=lm.calls;de=m.matched_design(enc,r,h,D,c,M,cost,ref,1.,2.,budget=20);self.assertEqual(de['status'],'ok');self.assertTrue(m.verify_design(de,h,D,c,cost,r['cap'],20));self.assertEqual(lm.calls,before);rf=m.measure_full(lm,r,rx,ry);O,_=m.full_outputs(rf,r['tokens'],r['candidate_tokens']);S=m.reference_scales(rx,O);fit,_=m.b.make_fit(D,rx,ry,D.T@M,0,1)
        for a in m.ARMS:
            dd=de['arms'][a];X=m.states_from_design(h,D,dd);Y=m.measure_full(lm,r,X);O,t=m.full_outputs(Y,r['tokens'],r['candidate_tokens']);native=m.b.native_codes(enc,X,'qwen',1.,2.);res,w=m.evaluate(X,O,S,m.b.native_distances(native),fit,None,np.asarray(dd['basis']),de['radius'],de['mesh']['cells'],t,r['candidate_tokens']);self.assertEqual(res['status'],'ok');self.assertEqual(res['states'],40);self.assertIn('correct_prob',res['representations']['sae']['metrics']);json.dumps(res,allow_nan=False)
        self.assertEqual(lm.calls-before,220);self.assertLess(abs(de['arms']['guided']['dose_median']/de['arms']['random']['dose_median']-1),.01)
    def test_probability_rank_five(self):
        p=m.b.plan(np.ones(5),128,margin=1e6);X=p['vertices'];Y=.1*X@m.dose.helmert(16)[:5];A,Ah=m.distances(m.outputs(Y,[0,1])['panel_prob']);Hlo,Hhi=m.phys.squared_interval(X);R=np.zeros_like(A);scale=.75*.1/16
        # Explicit identity projection upper, not assumed.
        dx,_=m.b.linear_distances(X,np.eye(5))[:2];i,j=np.triu_indices(len(X),1);self.assertTrue(np.all(Ah[i,j]<=m.lo(m.lo(2*scale)*dx[i,j])))
        z,w=m.b.topology(A,Ah,R,Hhi,1.,scale,p['cells'],2.,True);self.assertTrue(z['exact5']['0.001']);self.assertIsNotNone(w)
    def test_cached_adapters(self):
        d=20;enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];base=ToyEncoder(d);enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r,raw=m.v.setup_hull(lm,enc,dict(text='toy'),[0,1],h,D,1.,2.,'qwen');self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1],clean_margin=1.,setup_forwards=lm.calls,gradients=lm.grads)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'v70';dest=Path(tmp)/'v71';folder.mkdir();dest.mkdir();m.v.unit(folder/'reference.json',dict(test=1,stage='reference'),lambda:(r,raw));row=m.v.analyze(lm,enc,r,raw,1.,2.,'qwen',folder,dict(test=1),lambda *x:None,budget=20);row['files']={}
            r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=m.b.context_reference(folder,row);fit,_=m.b.make_fit(D,rx,ry,D.T@M,0,1);st={};lk=dict(settings_sha=m.batch.digest(st),context='qwen/000',source_files={})
            de=m.b.neutral_design(h,D,c,cost,r['cap'],0,20);m.v.unit(dest/'neutral_design.json',dict(**lk,stage='neutral_design'),lambda:(de,{}));m.v.unit(dest/'neutral_measure.json',dict(**lk,stage='neutral_measure',design_sha=m.batch.digest(de)),lambda:m.b.neutral_measure(lm,enc,r,h,D,cost,de,'qwen',1.,2.))
            before=lm.calls;apos=[r['tokens'].index(x) for x in r['candidate_tokens']];sc=m.reference_scales(rx,m.outputs(ry,apos))
            for domain in ('fiber','neutral'):
                X,Y,nat,V,rad,cells,hs=m.cached_data(domain,folder,dest,row,r,raw,h,D,W,DE,ref,M,cost,st,'qwen/000');res,w=m.evaluate(X,m.outputs(Y,apos),sc,nat,fit,None,V,rad,cells);self.assertEqual(res['states'],40);self.assertEqual(res['status'],'ok');self.assertNotIn('correct_prob',res['output_stats']);json.dumps(res,allow_nan=False)
            self.assertEqual(lm.calls,before)
    def test_full_logits_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'logits.npz';x=np.array([[1,2]],np.float32);s=m.save_logits(p,x);np.testing.assert_array_equal(m.read_logits(p,s),x)
            with p.open('ab') as f:f.write(b'corrupt')
            with self.assertRaises(ValueError):m.read_logits(p,s)
    def test_aggregate_incomplete(self):
        r={'llama/000':dict(task='ioi',split='train',fiber=dict(status='not_reference_eligible')),'llama/008':dict(task='ioi',split='heldout')};g,p=m.aggregate(r);self.assertEqual(g['fiber/all/all/all']['planned'],2);self.assertEqual(g['fiber/all/all/all']['observed'],1);self.assertEqual(g['fiber/all/all/all']['completed'],0)
    def test_robust_decision_switch(self):
        Y=np.array([[2,0,1],[0,2,1],[0,0,5],[0,0,6]],np.float32);O,t=m.full_outputs(Y,[0,1,2],[0,1]);z=m.decision_stats(O,t,[0,1]);self.assertTrue(z['robust_pair_reversal']);self.assertTrue(z['robust_candidate_switch']);self.assertEqual(z['robust_antipodal_reversals'],1)
if __name__=='__main__':unittest.main()
