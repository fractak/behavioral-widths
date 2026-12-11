import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import mnsd_prospective70 as m
from test_mnsd_crossmodel_width import ToyEncoder,Toy

class Tests(unittest.TestCase):
    def test_selection_deterministic_and_novel(self):
        lms={f:None for f in m.batch.FAMILIES}
        with patch.object(m.batch,'tokens',return_value=[1,2]),patch.object(m.batch,'donor_token_counts',return_value=[64,64]):
            s,e=m.select(lms,set(),set());self.assertEqual((s,e),m.select(lms,set(),set()));self.assertEqual(len(s),32)
            t,r=m.select(lms,{s[16]['text']},{frozenset(s[0]['entity'][:2])});self.assertEqual(len(t),32);self.assertNotIn(s[16]['text'],[v['text'] for v in t]);self.assertNotIn(frozenset(s[0]['entity'][:2]),[frozenset(v['entity'][:2]) for v in t if v['task']=='ioi']);self.assertGreaterEqual(len(r),2)
    def test_token_rejection_logged(self):
        with patch.object(m.batch,'tokens',side_effect=[None,[1,2]]+[[1,2]]*100),patch.object(m.batch,'donor_token_counts',return_value=[64,64]):
            s,e=m.select({f:None for f in m.batch.FAMILIES},set(),set(),1,0);self.assertEqual(len(s),1);self.assertEqual(e[0]['reason'],'tokenization')
    def test_counts_missing_not_zero(self):
        r=m.counts([dict(status='clean_wrong')],64);self.assertEqual(r['observed'],1);self.assertEqual(r['arms']['sphere']['primary_exact'],0);self.assertIsNone(r['arms']['sphere']['median_lower']);self.assertEqual(r['paired']['n'],0)
    def test_exact_requires_upper(self):
        a=dict(status='ok',gains={m.PRIMARY:dict(direct={m.TARGET:True},upper_dimension=None)});self.assertFalse(m.exact(a));a['gains'][m.PRIMARY]['upper_dimension']=5;self.assertTrue(m.exact(a))
    def test_unit_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json';lk={'a':1};a=m.unit(p,lk,lambda:({'status':'ok'},{'x':1}));self.assertEqual(a,m.unit(p,lk,lambda:self.fail('reran')))
            e=json.loads(p.read_text());e['payload']['raw']['x']=2;p.write_text(json.dumps(e));self.assertRaises(ValueError,m.read_unit,p,lk)
    def test_pending_recovery(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json';lk={'a':1}
            def fail(s,r):raise ValueError('verification failed')
            with self.assertRaises(ValueError):m.unit(p,lk,lambda:({'status':'ok'},{'x':1}),fail)
            self.assertFalse(p.exists());self.assertTrue(p.with_suffix('.unverified.json').exists())
            def verify(s,r):s['verified']=True
            v=m.unit(p,lk,lambda:self.fail('reran'),verify);self.assertTrue(v['summary']['verified']);self.assertFalse(p.with_suffix('.unverified.json').exists())
    def test_end_to_end(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r,raw=m.setup_hull(lm,enc,dict(text='toy'),[0,1],h,D,1.,2.,'qwen');self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1],clean_margin=1.,setup_forwards=lm.calls,gradients=lm.grads)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);lk={'test':1};m.unit(p/'reference.json',dict(**lk,stage='reference'),lambda:(r,raw));a=m.analyze(lm,enc,r,raw,1.,2.,'qwen',p,lk,lambda *x:None,budget=20,eps=m.EPS);self.assertEqual(a['status'],'reference_eligible')
            for x in a['arms'].values():self.assertEqual(x['status'],'ok');self.assertTrue(x['arithmetic_verified']);self.assertEqual(x['pairs'],20)
            before=lm.calls;b=m.analyze(lm,enc,r,raw,1.,2.,'qwen',p,lk,lambda *x:None,budget=20,eps=m.EPS);self.assertEqual(a,b);self.assertEqual(before,lm.calls)
            counts=m.counts([a],64);self.assertEqual(counts['paired']['n'],1);self.assertEqual(counts['arms']['recentered']['verified'],1)
            de=m.batch.load(p/'design.json')['payload'];mp=de['raw']['mesh'];mesh=dict(vertices=np.array(mp['vertices']),cells=mp['cells']);u=m.batch.load(p/'sphere.json')['payload'];self.assertTrue(m.verify_panel(r,raw,u['summary'],u['raw'],mesh));u['summary']['gains'][m.PRIMARY]['q_int']+=1;self.assertRaises(ValueError,m.verify_panel,r,raw,u['summary'],u['raw'],mesh)
    def test_positive_rank_five_synthetic(self):
        d=20;base=ToyEncoder(d);enc=ToyEncoder(d);enc.W=torch.as_tensor(enc.W);enc.Wd=torch.eye(d,dtype=torch.float64)[:,:enc.W.shape[0]];enc.encode=base.encode;enc.affine=base.affine
        model=Toy(d);W=np.zeros((16,d));W[:,1:16]=m.dose.helmert(16).T;model.W.copy_(torch.as_tensor(W,dtype=torch.float32))
        lm=SimpleNamespace(model=model,blocks=[model.block],layer=0,device='cpu',ids=lambda t:[1,2],calls=0,grads=0);D=np.vstack([np.eye(d),-np.eye(d)]);h=np.zeros(d)
        r,raw=m.setup_hull(lm,enc,dict(text='toy'),[0,1],h,D,1.,2.,'qwen');self.assertEqual(r['status'],'ok');r.update(index=0,task='ioi',text='toy',candidate_tokens=[0,1],clean_margin=1.,setup_forwards=lm.calls,gradients=lm.grads)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);lk={'test':2};m.unit(p/'reference.json',dict(**lk,stage='reference'),lambda:(r,raw));a=m.analyze(lm,enc,r,raw,1.,2.,'qwen',p,lk,lambda *x:None,budget=256,eps=(0.,.001));
            for x in a['arms'].values():self.assertEqual(x['status'],'ok');self.assertTrue(x['arithmetic_verified']);self.assertEqual(x['gains'][m.PRIMARY]['exact_dimension'],5);self.assertTrue(m.exact(x))
    def test_manifest_digest(self):
        with patch.object(m.batch,'tokens',return_value=[1,2]),patch.object(m.batch,'donor_token_counts',return_value=[64,64]):s,_=m.select({f:None for f in m.batch.FAMILIES},set(),set())
        d=dict(protocol=m.PROTOCOL,seed=67,budget=m.BUDGET,dimension=m.DIM,arms=list(m.ARMS),eps=list(m.EPS),cfg=m.CFG,primary=dict(L_factor=2.,K_factor=500.,epsilon=.001),training_sha256=m.TRAIN_SHA,prior_manifest_sha256=m.OLD_MANIFEST,specs=s);d['manifest_sha256']=m.batch.digest(d);m.validate(d);d['specs'][0]['text']='changed';self.assertRaises(ValueError,m.validate,d)
if __name__=='__main__':unittest.main()
