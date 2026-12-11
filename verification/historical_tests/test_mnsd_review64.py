import unittest
import numpy as np
from mnsd_review64 import *

class Test(unittest.TestCase):
    def test_spd(self):
        self.assertTrue(positive_definite([[2,1],[1,2]]))
        self.assertFalse(positive_definite([[1,2],[2,1]]))
        self.assertFalse(positive_definite([[0,0],[0,0]]))
    def test_exact(self):
        C=np.array([[4,1],[1,4]],dtype=np.int64)*S
        self.assertEqual(exact_witness(C,[.5,.5],3*S),5*S//2)
        self.assertLessEqual(exact_witness(-C,[.5,.5],-3*S),-4*S)
    def test_wrong_guess(self):
        C=np.array([[1,4],[4,1]],dtype=np.int64)*S
        self.assertLessEqual(exact_witness(C,[.5,.5],100*S),S)
    def test_random(self):
        rng=np.random.default_rng(67)
        for n in (4,5):
            for _ in range(100):
                C=rng.integers(-1000,1000,(n,n));C=C+C.T;u=rng.dirichlet(np.ones(n));q=lower(C[None],u[None])[0]
                x=rng.dirichlet(np.ones(n),2000);self.assertLessEqual(q,np.min(np.einsum('ij,jk,ik->i',x,C,x))+1e-8)
    def test_norm(self):
        x=np.array([[3.,4.],[0.,0.]]);l,h=norm(point(x));self.assertTrue(np.all(l<=np.array([5,0])) and np.all(h>=np.array([5,0])))
    def test_behavior(self):
        rng=np.random.default_rng(67);x=rng.normal(size=(10,16));i,j=np.triu_indices(10,1);d=x[i]-x[j];y=np.linalg.norm(d-d.mean(axis=1,keepdims=True),axis=1);lo,hi=behavior(x,i,j);self.assertTrue(np.all(lo<=y) and np.all(y<=hi))
    def test_decode(self):
        rng=np.random.default_rng(67);z=rng.normal(size=(5,4));e=np.full_like(z,.01);D=rng.normal(size=(7,4));l,h=decode_interval(z,e,D)
        for _ in range(100):
            v=(z+rng.uniform(-1,1,z.shape)*e)@D.T;self.assertTrue(np.all(l<=v) and np.all(v<=h))
    def test_matrix(self):
        A=np.ones((1,4,4));D=np.zeros_like(A);B=np.zeros_like(A);C=matrix_int(A,D,B,2,500,0.1);self.assertTrue((C<=.64*S).all() and (C>.639999*S).all())
    def test_upper(self):
        z=np.arange(5.)[:,None];l=np.zeros((5,16));l[:,0]=z[:,0];self.assertTrue(upper_check(l,z,1.,1.,2.)['pass_all']);self.assertFalse(upper_check(l,z,1.,1.,.5)['pass_all'])
    def test_panel(self):
        # One cell arithmetic fixture, NOT a closed antipodal sphere.
        logits=np.zeros((8,16));logits[::2,0]=1;logits[1::2,0]=-1
        a=dict(panel=[dict(logits=logits[i:i+2].tolist(),state_hashes=[str(i),str(i+1)]) for i in range(0,8,2)],plan={'cells':[[0,2,4,6]]},radius=1.,physical={'active_delta':np.zeros((8,1)).tolist(),'active_error':np.zeros((8,1)).tolist()},decoder_columns=[[1.]],B=np.zeros((1,4,4)).tolist(),bounds={'2.0':{'weights':[[.25]*4]}},projected_coordinates=[[float(i)] for i in range(8)])
        p,_,_=panel_audit(a,1.,1e-9,[.01]);self.assertTrue(p['gains']['500.0']['direct']['0.01']['excluded'])
if __name__=='__main__':unittest.main()
