import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mnsd_gram_audit as g

class AuditTests(unittest.TestCase):
    def test_demo(self):
        a=g.octagon_demo()['octagon'];self.assertEqual(a['all_two_pair_unions_feasible'],6);self.assertEqual(a['discovered_antipodal_path'][0],0);self.assertEqual(a['discovered_antipodal_path'][-1],4);self.assertGreater(a['path_q_lower'],0)
    def test_exact_pd(self):
        self.assertTrue(g.pd([[2,1],[1,2]]));self.assertFalse(g.pd([[1,1],[1,1]]));self.assertFalse(g.pd([[1,2],[2,1]]))
    def test_polarization_encloses(self):
        z=np.random.default_rng(67).normal(size=(20,4));E=np.sum((z[:,None]-z[None,:])**2,axis=-1);a,b=g.gram_interval(np.maximum(0,E-1e-12),E+1e-12);V=z[::2]-z[1::2];G=V@V.T;self.assertTrue(np.all(a<=G));self.assertTrue(np.all(b>=G))
    def test_known_rank5(self):
        X=np.stack([np.eye(5),-np.eye(5)],axis=1).reshape(10,5);H=np.sum((X[:,None]-X[None,:])**2,axis=-1);a,b=g.intervals(np.maximum(0,np.sqrt(H)-1e-12),np.zeros_like(H),H+1e-12,1.1,0,0);d=g.compare(a,b,[[0,2,4,6,8]]);self.assertTrue(d['local']);self.assertTrue(d['global_compression'])
    def test_rank4_negative(self):
        z=np.random.default_rng(67).normal(size=(30,4));H=np.sum((z[:,None]-z[None,:])**2,axis=-1);d=g.compare(np.maximum(0,H-1e-12),H+1e-12,[[0,2,4,6,8]]);self.assertFalse(d['local']);self.assertFalse(d['global_compression'])
    def test_rank_free_pair(self):
        self.assertEqual(g.compare(np.array([[0,2],[2,0.]]),np.array([[0,1],[1,0.]]),[])['status'],'all_rank_pair_contradiction')
    def test_uncertain_box(self):
        self.assertFalse(g.certify(np.array([[1,-4],[-4,1]]),np.array([[2,4],[4,2]])))
    def test_big_integer(self):
        A=np.eye(5,dtype=np.int64)*2**40;T=np.eye(5,dtype=np.int64)*2**20;self.assertTrue(g.certify(A,A,T))
    def test_missing_reference(self):
        row={'status':'no_reference_panel'}
        for arm in ('sphere','recentered'):
            self.assertEqual(g.arm_record(row,arm),{'status':'not_reference_eligible','reference_status':'no_reference_panel'})
    def test_missing_eligible_arm_rejected(self):
        with self.assertRaises(ValueError):g.arm_record({'status':'reference_eligible'},'sphere')
        self.assertEqual(g.arm_record({'status':'reference_eligible','arms':{'sphere':{'status':'no_complete_mesh'}}},'sphere')['status'],'no_complete_mesh')
    def test_legacy_checkpoint_settings(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'settings.json';new={'source':'new','rank':4,'manifest':'m'};old=dict(new,source=g.LEGACY_SOURCE)
            g.atomic(p,old);before=p.read_bytes();self.assertEqual(g.resume_settings(p,new),old);self.assertEqual(p.read_bytes(),before)
            self.assertEqual(g.digest(g.resume_settings(p,new)),g.digest(old))
            with self.assertRaises(ValueError):g.resume_settings(p,dict(new,rank=3))
            g.atomic(p,dict(old,source='unknown'))
            with self.assertRaises(ValueError):g.resume_settings(p,new)
    def test_fresh_settings(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'settings.json';new={'source':'new','rank':4}
            self.assertEqual(g.resume_settings(p,new),new);self.assertEqual(g.load(p),new);self.assertEqual(g.resume_settings(p,new),new)
if __name__=='__main__':unittest.main()
