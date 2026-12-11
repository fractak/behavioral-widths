import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mnsd_fullmetric66 as v

class TestFullMetric66(unittest.TestCase):
    def test_common_shift(self):
        A=v.behavior_lower(np.array([[1.,0.,0.],[3.,2.,2.],[0.,1.,0.]]))
        self.assertEqual(A[0,1],0.)
        self.assertLessEqual(A[0,2],np.sqrt(2))
        self.assertAlmostEqual(A[0,2],np.sqrt(2),places=12)
    def test_decoded_upper(self):
        z=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        e=np.full_like(z,1e-4);D=np.array([[1.,-2.],[3.,4.]])
        R=v.reconstruction_upper(z,e,D)
        rng=np.random.default_rng(67)
        for _ in range(20):
            X=(z+rng.uniform(-1,1,z.shape)*e)@D.T
            self.assertTrue(np.all(R>=np.sqrt(v.cdist(X,X,'sqeuclidean'))))
    def test_leakage_monotonic(self):
        A=np.array([[0.,1.],[1.,0.]])
        R=A/1000
        for beta in (0.,500.,1000.):
            D=v.demand(A,R,beta,0.,1.)
            self.assertLessEqual(D[0,1],max(0.,1-beta/1000))
            self.assertTrue(np.all(v.demand(A,R,beta,.1,1.)<=D))
    def test_isometric_rank(self):
        X=np.vstack([np.eye(5),-np.eye(5)]);H=v.cdist(X,X,'sqeuclidean')
        gaps=v.spectral(H+1e-12,2*np.sqrt(H),np.arange(len(X)),(4,5))
        self.assertGreater(gaps[4],0);self.assertLessEqual(gaps[5],0)
    def test_rank_free_incompatible(self):
        U=np.array([[0.,1.],[1.,0.]])
        a=v.evaluate(U,U*3,(4,),[])
        self.assertTrue(a['pair_incompatible'])
    def test_packing_line(self):
        # Exact isometry of a line cannot be excluded in dimension 1.
        X=np.arange(7.)[:,None];U=v.cdist(X,X,'sqeuclidean');D=2*np.sqrt(U)
        n=np.arange(len(X));self.assertLessEqual(v.pack(U,D,n,np.full(len(X),.999999),1),2.)
    def test_integration_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'root';phys=Path(t)/'phys';out=Path(t)/'out'
            (root/'llama').mkdir(parents=True);(phys/'llama').mkdir(parents=True)
            m=dict(seed=67,primary=[2.,500.],harder=[2.,1000.]);m['manifest_sha256']=v.ar.digest(m);v.atomic(root/'manifest.json',m)
            X=np.vstack([np.eye(5),-np.eye(5)]).astype(np.float32);Y=np.zeros((10,16));Y[:,:5]=X;Y[:,5:10]=-X
            hashes=[str(i) for i in range(10)];H=v.cdist(X,X,'sqeuclidean')
            cache=phys/'llama/000.npz';np.savez(cache,X=X,logits=Y,hashes=hashes,H_upper=H,active_delta=np.zeros((10,1)),active_error=np.zeros((10,1)),decoder_columns=np.zeros((5,1)))
            pairs=[dict(state_hashes=hashes[i:i+2],logits=Y[i:i+2].tolist()) for i in range(0,10,2)]
            r=dict(index=0,task='ioi',status='ok',L0=1.,panels={'4':dict(panel=pairs[:4]),'5':dict(radius=1.,panel=pairs)},union=dict(hashes=hashes))
            v.atomic(root/'llama/000.json',dict(record=r))
            g={str(b):dict(rank4_excluded=False,direct={str(e):dict(rank4_excluded=False) for e in v.EPS if e}) for b in v.BETA}
            rows={'llama/000':dict(index=0,task='ioi',status='ok',record_sha256=v.ar.digest(r),geometry_sha256=v.sha(cache),arithmetic_inputs_verified=True,endpoint_logit_replay=True,max_logit_replay_error=0.,gains=g,panels={'5':{'projection':{'pass_all':True}}},union_projection={'pass_all':True})}
            for i in range(1,64):
                k=f'llama/{i:03d}';r=dict(index=i,task='ioi',status='no_reference_panel')
                v.atomic(root/(k+'.json'),dict(record=r));rows[k]=dict(**r,record_sha256=v.ar.digest(r))
            v.atomic(phys/'summary.json',dict(settings=dict(manifest_sha256=m['manifest_sha256'],cache=True,replay_logits=True),rows=rows))
            argv=['mnsd_fullmetric66','--root',str(root),'--physical',str(phys),'--output-dir',str(out),'--limit','1']
            with patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                v.main();v.main()
            d=v.load(out/'summary.json');self.assertEqual(len(d['rows']),2)
            self.assertEqual(d['counts']['union']['500.0/0.0']['completed'],1)
            # Tampering with a receipt is rejected on resume.
            (out/'llama/000.json').write_text('{}')
            with patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):v.main()
if __name__=='__main__':unittest.main()
