import unittest,json
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_matched67 as m
from mnsd_prospective_width import analyze_hull, CFG
from mnsd_metric_certificate import helmert
from test_mnsd_crossmodel_width import ToyEncoder,Toy
class Tests(unittest.TestCase):
    def test_directions(self):
        d=20;D=np.vstack([np.eye(d),-np.eye(d)]);enc=ToyEncoder(d);z,B=enc.affine(np.zeros(d),D);c=np.full(2*d,1/(4*d));P=m.reachable(D,B[[0]],c);a=m.directions(D,B,[0],c,P[:,:5],0);b=m.directions(D,B,[0],c,P[:,:5],0)
        for k in m.ARMS:
            self.assertTrue(np.array_equal(a[k],b[k]));self.assertTrue(np.allclose((D.T@a[k]).T@(D.T@a[k]),np.eye(5)));self.assertLess(np.max(abs(B[[0]]@a[k])),1e-8)
    def test_fixed_mesh(self):
        a=m.fixed_mesh(32);b=m.fixed_mesh(32);self.assertEqual(len(a['vertices']),64);self.assertEqual(a['cells'],b['cells']);self.assertTrue(np.array_equal(a['vertices'],b['vertices']))
    def test_known_ranks(self):
        # Same fixed topology with maps whose exact completion dimension at L=2 is <= rank.
        mesh=m.fixed_mesh(180);X=mesh['vertices'];z=np.zeros((len(X),1));e=z.copy();D=np.zeros((5,1));H=helmert(16)
        for k in (0,1,3,4,5):
            Y=X[:,:k]@H[:k];out,_,_=m.certificate(X,Y,X,1.,1.,mesh['cells'],z,e,D)
            if k==5:self.assertTrue(out['gains']['500.0']['exact5'])
            else:self.assertFalse(out['gains']['500.0']['rank4_excluded'])
            self.assertTrue(out['projection']['pass_all'])
    def test_leakage_calibration(self):
        mesh=m.fixed_mesh(32);X=mesh['vertices'];Y=X@helmert(16)[:5];out,_,_=m.certificate(X,Y,X,1.,1.,mesh['cells'],X,np.zeros_like(X),np.eye(5));self.assertFalse(out['gains']['500.0']['rank4_excluded']);self.assertEqual(out['gains']['500.0']['k0_pair_lower'],0.)
    def test_end_to_end(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r=analyze_hull(lm,enc,dict(text='toy'),[0,1],h,D,CFG,1.,2.,'qwen',{4:16,5:20});self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1]);plans=[];arms={}
        mesh=m.fixed_mesh(20);g=lm.grads;out=m.analyze(lm,enc,r,h,D,CFG,1.,2.,'qwen',mesh,plans.append,lambda k,v:arms.update({k:v}));self.assertEqual(out['status'],'ok');self.assertEqual(lm.grads,g);self.assertEqual(len(plans),1);self.assertEqual(len(arms),3)
        for k in m.ARMS:self.assertEqual(out['arms'][k]['pairs'],20);self.assertEqual(out['arms'][k]['radius'],out['common_radius']);self.assertEqual(out['arms'][k]['forwards'],80)
        json.dumps(out,allow_nan=False);json.dumps(arms,allow_nan=False);self.assertEqual(m.counts({'llama/000':out})['all/all']['matched'],1)
    def test_failure_retained(self):
        v=m.counts({'llama/000':dict(status='no_common_dose',task='ioi')});self.assertEqual(v['all/all']['observed'],1);self.assertEqual(v['all/all']['matched'],0)
if __name__=='__main__':unittest.main()
