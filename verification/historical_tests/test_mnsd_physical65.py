import unittest
from fractions import Fraction
from types import SimpleNamespace
import copy
import numpy as np
import torch
import mnsd_review64 as ar
from mnsd_physical65 import *
from mnsd_prospective_width import analyze_hull,CFG
from test_mnsd_crossmodel_width import ToyEncoder,Toy

class Tests(unittest.TestCase):
    def test_distance_interval(self):
        X=np.random.default_rng(67).normal(size=(9,20)).astype(np.float32).astype(float);lo,hi=squared_interval(X)
        for i in range(len(X)):
            for j in range(len(X)):
                exact=sum((Fraction(a)-Fraction(b))**2 for a,b in zip(X[i],X[j]))
                self.assertLessEqual(Fraction(lo[i,j]),exact);self.assertGreaterEqual(Fraction(hi[i,j]),exact)
    def test_affine_interval(self):
        rng=np.random.default_rng(67);X=rng.normal(size=(5,20));c=rng.normal(size=20);W=rng.normal(size=(3,20));z,e=affine_enclosure(X,c,W)
        for i in range(len(X)):
            for j in range(len(W)):
                val=sum((Fraction(a)-Fraction(b))*Fraction(w) for a,b,w in zip(X[i],c,W[j]));self.assertLessEqual(Fraction(ar.down(z[i,j]-e[i,j])),val);self.assertGreaterEqual(Fraction(ar.up(z[i,j]+e[i,j])),val)
    def test_projection_contraction(self):
        X=np.eye(4);H,_=squared_interval(X);Y=np.zeros((4,16));Y[:,0]=np.arange(4)*.1;Z=X*1.001
        a=projection_check(H,Y,Z,1.,1.);self.assertTrue(a['pass_all']);self.assertGreater(a['contraction'],1.001)
        self.assertFalse(projection_check(H,Y*100,Z,1.,1.)['pass_all'])
    def test_toy_reconstruction(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r=analyze_hull(lm,enc,dict(text='toy'),[0,1],h,D,CFG,1.,2.,'qwen',{4:16,5:20});r.update(index=0,task='ioi',text='toy');self.assertEqual(r['status'],'ok');v=ar.audit(r,1e-9,[1e-5]);a,arrays=verify_geometry(lm,enc,r,h,D,CFG,1.,2.,'qwen',v,1e-9,True)
        self.assertEqual(a['code_failures'],0);self.assertTrue(a['arithmetic_inputs_verified']);self.assertEqual(a['max_logit_replay_error'],0);self.assertTrue(a['union_projection']['pass_all']);self.assertEqual(len(arrays['X']),r['union']['endpoints'])
        bad=copy.deepcopy(r);bad['panels']['5']['B'][0][0][1]=0;bad['panels']['5']['B'][0][1][0]=0
        x,_=verify_geometry(lm,enc,bad,h,D,CFG,1.,2.,'qwen',v,1e-9);self.assertFalse(x['arithmetic_inputs_verified'])
if __name__=='__main__':unittest.main()
