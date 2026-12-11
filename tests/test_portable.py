import ast, copy, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from behavioral_widths import portable as p
from behavioral_widths._portable_worker import bind
from behavioral_widths.report import digest, load
from behavioral_widths.workflow import canonical, frozen_root

ROOT=Path(__file__).resolve().parents[1]

class Portable(unittest.TestCase):
    def test_manifest_relocation(self):
        for label in ('v63','v70'):
            original=load(ROOT/'configs'/f'{label}_manifest.json');unchanged=copy.deepcopy(original)
            m=p.derived_manifest(original,'/other/location/models',**({'prior':'1'*64,'training':'2'*64} if label=='v70' else {}))
            self.assertEqual(original,unchanged);self.assertNotEqual(original['manifest_sha256'],m['manifest_sha256'])
            for f in p.FAMILY:
                for k in ('model','sae'):
                    self.assertEqual(m['identities'][f][k],'/other/location/models/'+Path(original['identities'][f][k]).name)
                    m['identities'][f][k]=original['identities'][f][k]
            for k in ('prior_manifest_sha256','training_sha256','manifest_sha256'):
                if k in original:m[k]=original[k]
            self.assertEqual(original,m)
    def test_bindings_match_original_code(self):
        # Read actual frozen assignments without importing the GPU stack.
        modules={}
        for f in frozen_root(ROOT).glob('*.py'):
            obj=SimpleNamespace();modules[f.stem]=obj
            for n in ast.parse(f.read_text()).body:
                if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant):
                    for t in n.targets:
                        if isinstance(t,ast.Name):setattr(obj,t.id,n.value.value)
        links={k:canonical(k) for k in (*p.ORDER,'nested_manifest','prospective_manifest')}
        changes=bind('optimization',links,modules.__getitem__)
        self.assertEqual(len(changes),7)
        self.assertEqual(modules['mnsd_prospective70'].TRAIN_SHA,links['boundary'])
        self.assertEqual(modules['mnsd_repbenchmark71'].SOURCE_SUMMARY,links['prospective'])
        self.assertEqual(modules['mnsd_behavior72'].SOURCE71,links['representation-neutral'])
        self.assertEqual(modules['mnsd_socp_pilot'].V72_SHA,links['behavior-matched'])
        # A second binding should refuse already altered constants.
        with self.assertRaises(ValueError):bind('optimization',links,modules.__getitem__)
    def test_inventory_and_links(self):
        with tempfile.TemporaryDirectory() as d:
            w=Path(d);f=w/'file';f.write_text('a');a=p.inventory(w,w);f.write_text('b');self.assertNotEqual(a,p.inventory(w,w));(w/'link').symlink_to(f)
            with self.assertRaises(ValueError):p.inventory(w,w)
    def test_pipeline_fixture(self):
        # Test all handoff/receipt schemas with historical summaries transformed
        # into synthetic new-run summaries. NOT an inference or kernel replay.
        with tempfile.TemporaryDirectory() as d:
            w=Path(d)/'work';w.mkdir();models=Path(d)/'models';models.mkdir();c=p.contract(ROOT,models,'/usr/bin/python3')
            for f in frozen_root(ROOT).glob('*.py'):(w/f.name).write_bytes(f.read_bytes())
            state={'contract':c,'contract_sha256':canonical(c),'runtime':{},'completed':{},'inflight':None};p.atomic(w/p.STATE,state)
            for stage in p.ORDER:
                with self.subTest(stage=stage):
                    p.prepare_stage(ROOT,w,stage,models)
                    data=load(ROOT/'data/reference'/f'{p.REFERENCE[stage]}.json');links=p.actual_links(w)
                    if stage=='nested':data['manifest_sha256']=links['nested_manifest']
                    if stage=='prospective':data.update(manifest_sha256=links['prospective_manifest'],training_sha256=links['boundary'])
                    for key in data.get('settings',{}):
                        if key in p.DYNAMIC:data['settings'][key]=links[p.DYNAMIC[key]]
                    if stage=='gram':data['settings']['source']=digest(frozen_root(ROOT)/p.STAGES[stage][0])
                    if stage=='representation-fiber':
                        for row in data['rows'].values():row.pop('neutral')
                        data.update(complete=False,domain_complete={'fiber':True,'neutral':False})
                    if stage=='representation-neutral':
                        # Materialize placeholder dependency files for linkage checks.
                        ref=load(ROOT/'data/reference/behavior.json')['settings']['v71_dependencies'];out=w/p.OUTPUT[stage]
                        for name in ref:
                            f=out/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text('synthetic fixture '+name)
                    if stage.startswith('behavior-'):
                        out=w/p.OUTPUT['representation-neutral'];data['settings']['v71_dependencies']={name:digest(out/name) for name in data['settings']['v71_dependencies']}
                        if stage=='behavior-cached':
                            for row in data['rows'].values():
                                for key in ('matched_guided','matched_random'):row.pop(key)
                            data.update(complete=False,domain_complete={'fiber':True,'neutral':True,'matched_guided':False,'matched_random':False})
                    p.atomic(p.summary_path(w,stage),data);p.validate_summary(ROOT,w,stage)
                    # Setting changes or wrong cohort must fail independently of the hash.
                    changed=copy.deepcopy(data)
                    if stage=='nested':changed['rows'].pop()
                    elif stage=='prospective':changed['training_sha256']='wrong'
                    else:changed['settings'][next(iter(changed['settings']))]='wrong'
                    p.atomic(p.summary_path(w,stage),changed)
                    with self.assertRaises(ValueError):p.validate_summary(ROOT,w,stage)
                    p.atomic(p.summary_path(w,stage),data)
                    r={'stage':stage,'inputs':{k:v['receipt_sha256'] for k,v in state['completed'].items()},'summary_sha256':digest(p.summary_path(w,stage)),'files':p.inventory(w/p.OUTPUT[stage],w)};r['receipt_sha256']=canonical(r);state['completed'][stage]=r;p.atomic(w/p.STATE,state)
                    self.assertEqual(p.check_receipts(ROOT,w,state),len(state['completed']))
            self.assertEqual(p.verify_run(ROOT,w,complete=True),len(p.ORDER))
            from behavioral_widths.report import generate
            report=generate(ROOT,Path(d)/'report',w);self.assertEqual(report['nested']['primary'],38)
            self.assertEqual(load(Path(d)/'report/comparison.json')['differences'],[])
            f=p.summary_path(w,'boundary');f.write_text(f.read_text()+' ')
            with self.assertRaises(ValueError):p.verify_run(ROOT,w)
    def test_workspace_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            models=Path(d)/'models';models.mkdir()
            with self.assertRaises(ValueError):p.check_workspace(ROOT,models/'work',models)


class Scheduler(unittest.TestCase):
    def test_interruption_and_resume(self):
        # The actual scheduler is exercised with a fake subprocess, not a
        # fake success flag. Only the known schema/receipt path is under test.
        import subprocess
        class Process:
            def __init__(self,cmd,cwd,**kwargs):
                self.stage=cmd[6];self.stdout=iter(['fixture stage '+self.stage+'\n']);self.returncode=0
                w=Path(cwd);data=load(ROOT/'data/reference'/f'{self.stage}.json');links=p.actual_links(w)
                if self.stage=='nested':data['manifest_sha256']=links['nested_manifest']
                else:data['settings']['manifest_sha256']=links['nested_manifest']
                if self.stage=='arithmetic' and fail[0]:self.returncode=17;return
                p.atomic(p.summary_path(w,self.stage),data)
            def wait(self):return self.returncode
            def poll(self):return self.returncode
            def terminate(self):self.returncode=1
        fail=[True]
        with tempfile.TemporaryDirectory() as d, patch.object(p,'verify_checkpoints'), patch.object(p,'runtime_probe',return_value={'fixture':True}), patch.object(p.subprocess,'Popen',Process):
            w=Path(d)/'work';models=Path(d)/'models';models.mkdir()
            with self.assertRaises(subprocess.CalledProcessError):p.reproduce(ROOT,w,models,'/usr/bin/python3',through='arithmetic')
            s=p.status(w);self.assertEqual(s['completed'],['nested']);self.assertEqual(s['inflight'],'arithmetic')
            old=load(w/p.STATE)['completed']['nested']['receipt_sha256'];fail[0]=False
            s=p.reproduce(ROOT,w,models,'/usr/bin/python3',through='arithmetic');self.assertEqual(s['completed'],['nested','arithmetic']);self.assertIsNone(s['inflight'])
            self.assertEqual(old,load(w/p.STATE)['completed']['nested']['receipt_sha256'])
            self.assertEqual(p.verify_run(ROOT,w),2)

if __name__=='__main__':unittest.main()
