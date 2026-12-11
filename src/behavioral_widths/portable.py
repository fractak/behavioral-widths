"""Fresh-run orchestration. Immutable kernels, explicit provenance rebinding.

The reference manifests and result files are never edited. Every new run has
its own path-adjusted manifests and content receipts; no historical summary
is substituted for a newly measured predecessor. Linux/CUDA paper runtime.
"""
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .report import RUNS, load, digest, require
from .workflow import STAGES, canonical, frozen_root, verify_sources, expected_checkpoints, verify_checkpoints

ORDER=tuple(STAGES)
FAMILY=('llama','qwen')
STATE='.behavioral-widths-fresh.json'
# The two split-stage trees are distinct so a partial later invocation never
# mutates a completed receipt of its predecessor.
OUTPUT={s:'runs/'+RUNS[s] for s in RUNS if s not in ('representation','behavior')}
OUTPUT.update(arithmetic='runs/v64_arithmetic_audit.json',
              **{'representation-fiber':'runs/representation_fiber',
                 'representation-neutral':'runs/'+RUNS['representation'],
                 'behavior-cached':'runs/behavior_cached',
                 'behavior-matched':'runs/'+RUNS['behavior']})
PARENT={'representation-neutral':'representation-fiber','behavior-matched':'behavior-cached'}
REFERENCE={s:s for s in ORDER}
REFERENCE.update({'representation-fiber':'representation','representation-neutral':'representation','behavior-cached':'behavior','behavior-matched':'behavior'})
DYNAMIC={
 'manifest_sha256':'nested_manifest', 'manifest':'prospective_manifest',
 'arithmetic_sha256':'arithmetic','physical_sha256':'physical',
 'controls_sha256':'direction','dose_sha256':'dose',
 'v70_summary':'prospective','v71_summary':'representation-neutral',
 'source71':'representation-neutral','source72':'behavior-matched',
}


def atomic(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    with q.open('w') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    q.replace(p)


def summary_path(w,s):
    p=Path(w)/OUTPUT[s];return p if s=='arithmetic' else p/'summary.json'


def manifest_path(w,s):return Path(w)/OUTPUT[s]/'manifest.json'


def derived_manifest(original,models,prior=None,training=None):
    m=copy.deepcopy(original);old=m.pop('manifest_sha256');require(canonical(m)==old,'invalid original manifest')
    for i in m['identities'].values():
        for k in ('model','sae'):i[k]=str(Path(models).resolve()/Path(i[k]).name)
    if prior is not None:
        require('prior_manifest_sha256' in m and training is not None,'invalid prospective lineage')
        m.update(prior_manifest_sha256=prior,training_sha256=training)
    m['manifest_sha256']=canonical(m);return m


def inventory(path,base):
    path=Path(path);base=Path(base);require(path.exists() and not path.is_symlink(),'missing or linked output '+str(path))
    files=[path] if path.is_file() else sorted(path.rglob('*'))
    out={}
    for p in files:
        require(not p.is_symlink(),'symlink in output '+str(p))
        if p.is_dir():continue
        require(p.is_file(),'unexpected output type '+str(p));require(not p.name.endswith('.tmp'),'unfinished atomic output '+str(p))
        out[str(p.relative_to(base))]={'bytes':p.stat().st_size,'sha256':digest(p)}
    return out


def expected_keys(m,indices=None):
    return {f'{f}/{s["index"]:03d}' for f in FAMILY for s in m['specs'] if indices is None or s['index'] in indices}


def actual_links(w):
    d={}
    for s in ORDER:
        p=summary_path(w,s)
        if p.is_file():d[s]=digest(p)
    for s in ('nested','prospective'):
        p=manifest_path(w,s)
        if p.is_file():d[s+'_manifest']=load(p)['manifest_sha256']
    return d


def validate_summary(root,w,s):
    """Check cohort, completeness, every static setting and all dynamic links.
    Does not assert that the scientific outcomes equal historical outcomes.
    """
    d=load(summary_path(w,s));ref=load(Path(root)/'data/reference'/f'{REFERENCE[s]}.json')
    m=load(manifest_path(w,'nested' if ORDER.index(s)<ORDER.index('prospective') else 'prospective'))
    keys=expected_keys(m);links=actual_links(w)
    if s=='nested':
        require(d['manifest_sha256']==links['nested_manifest'] and d['complete'],'nested manifest/completeness')
        require(len(d['rows'])==len(keys) and {f'{r["family"]}/{r["index"]:03d}' for r in d['rows']}==keys and all(r['status']!='pending' for r in d['rows']),'nested coverage')
    elif s=='prospective':
        require(d['manifest_sha256']==links['prospective_manifest'] and d['training_sha256']==links['boundary'] and d['protocol']==ref['protocol'],'prospective lineage')
    if s!='nested':
        if s in ('direction','dose','boundary'):keys=expected_keys(m,ref['settings']['indices'])
        elif s=='gram':keys={k+'/'+a for k in keys for a in m['arms']}
        elif s=='optimization':keys=set(ref['settings']['keys'])
        require(set(d['rows'])==keys,s+' cohort coverage')
        partial={'representation-fiber':('fiber',),'behavior-cached':('fiber','neutral')}
        if s in partial:
            require(all(d['domain_complete'][x] for x in partial[s]),s+' incomplete domains')
            require(all(all(x in r for x in partial[s]) for r in d['rows'].values()),s+' missing domains')
        elif s not in ('arithmetic','physical'):require(d.get('complete') is True,s+' incomplete')
    if 'settings' in ref:
        a=d['settings'];b=ref['settings'];require(set(a)==set(b),s+' settings fields')
        for k,v in b.items():
            if k in DYNAMIC:require(a[k]==links[DYNAMIC[k]],s+' input hash '+k)
            elif k=='v71_dependencies':
                # Verify precisely the files consumed by the behavioral runner.
                p=Path(w)/OUTPUT['representation-neutral'];rep=load(p/'summary.json');pr=load(summary_path(w,'prospective'))
                names=set()
                for key,r in pr['rows'].items():
                    ns=['fiber_result.json','neutral_result.json']
                    if r['status']=='reference_eligible':ns+=['fit.json','neutral_design.json']
                    if rep['rows'][key]['neutral']['status']=='ok':ns+=['neutral_measure.json']
                    names.update(key+'/'+n for n in ns)
                require(set(a[k])==names and all(digest(p/n)==h for n,h in a[k].items()),s+' representation dependencies')
            elif k=='source' and s=='gram':require(a[k]==digest(frozen_root(root)/STAGES[s][0]),'gram runner source')
            else:require(a[k]==v,s+' altered protocol setting '+k)
    if s=='physical':require(all(r['status']!='ok' or (r['arithmetic_inputs_verified'] and r['endpoint_logit_replay'] and r['max_logit_replay_error']==0) for r in d['rows'].values()),'physical replay failure')
    return d


def contract(root,models,python):
    root=Path(root);return {'schema':1,'mode':'fresh','models':str(Path(models).resolve()),'python':str(Path(python).absolute()),
        'inputs':{str(p.relative_to(root)):digest(p) for p in sorted((root/'configs').glob('*.json'))},
        'adapter':{n:digest(Path(__file__).parent/n) for n in ('portable.py','_portable_worker.py')},'order':list(ORDER)}


def runtime_probe(python,versions):
    code='import json,torch,numpy,scipy,transformers,platform; print(json.dumps(dict(versions=dict(torch=str(torch.__version__),numpy=numpy.__version__,scipy=scipy.__version__,transformers=transformers.__version__),python=platform.python_version(),cuda=torch.version.cuda,available=torch.cuda.is_available(),devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))'
    r=subprocess.run([str(python),'-c',code],capture_output=True,text=True,env=runtime_env())
    require(r.returncode==0,'paper interpreter probe failed: '+r.stderr[-4000:])
    d=json.loads(r.stdout.strip().splitlines()[-1]);require(d['versions']==versions,'paper runtime mismatch: '+str(d['versions']));require(d['available'],'CUDA unavailable in experiment interpreter');return d


def runtime_env():
    e=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONOPTIMIZE='0')
    # Do not inherit an unrelated research checkout on sys.path.
    e['PYTHONPATH']=str(Path(__file__).resolve().parents[1]);return e


def check_workspace(root,w,models):
    root,w,models=map(lambda p:Path(p).resolve(),(root,w,models))
    # Permit a gitignored workspace inside the new repo, not anywhere under the model tree.
    require(w!=root and w not in root.parents,'workspace would overwrite repository')
    require(w!=models and models not in w.parents and w not in models.parents,'workspace overlaps model tree')
    require(not any((w/p).exists() for p in ('src','configs','data','.git','models','.venv','runs')) or (w/STATE).is_file(),'workspace looks like an existing repository')


def check_receipts(root,w,state,check_files=True):
    require(state['contract_sha256']==canonical(state['contract']),'contract digest mismatch')
    require(state['contract']==contract(root,state['contract']['models'],state['contract']['python']),'run contract changed; use a new workspace')
    for n,h in load(Path(root)/'configs/reference_hashes.json').items():require(digest(Path(root)/n)==h,'reference hash '+n)
    audit=load(Path(root)/'configs/source_audit.json')['frozen_source_sha256']
    require({p.name for p in Path(w).glob('*.py')}==set(audit),'unexpected workspace source files')
    require(all(digest(Path(w)/n)==h for n,h in audit.items()),'workspace source mismatch')
    done=state['completed'];require(set(done)==set(ORDER[:len(done)]),'completed stages not a prefix')
    require(state['inflight'] is None or (len(done)<len(ORDER) and state['inflight']==ORDER[len(done)]),'invalid unfinished stage')
    for s in ORDER[:len(done)]:
        r=done[s];require(r['receipt_sha256']==canonical({k:v for k,v in r.items() if k!='receipt_sha256'}),'receipt digest '+s)
        require(r['inputs']=={p:done[p]['receipt_sha256'] for p in ORDER[:ORDER.index(s)]},'dependency receipts '+s)
        require(r['summary_sha256']==digest(summary_path(w,s)),'summary changed '+s)
        if check_files:require(r['files']==inventory(Path(w)/OUTPUT[s],w),'stage file inventory changed '+s)
    for s in ('nested','prospective'):
        if s in done:
            orig=load(Path(root)/'configs'/('v63_manifest.json' if s=='nested' else 'v70_manifest.json'))
            extra={'prior':load(manifest_path(w,'nested'))['manifest_sha256'],'training':digest(summary_path(w,'boundary'))} if s=='prospective' else {}
            require(load(manifest_path(w,s))==derived_manifest(orig,state['contract']['models'],**extra),'derived manifest mismatch '+s)
    return len(done)


def verify_run(root,workspace,check_files=True,complete=False):
    w=Path(workspace).resolve();state=load(w/STATE);verify_sources(root);n=check_receipts(root,w,state,check_files)
    if complete:require(n==len(ORDER),'fresh run is incomplete')
    return n


def status(workspace):
    w=Path(workspace).resolve();s=load(w/STATE);return {'workspace':str(w),'completed':[x for x in ORDER if x in s['completed']],'inflight':s.get('inflight'),'remaining':[x for x in ORDER if x not in s['completed']]}


def prepare_stage(root,w,s,models):
    if s in ('nested','prospective'):
        ref=load(Path(root)/'configs'/('v63_manifest.json' if s=='nested' else 'v70_manifest.json'))
        m=derived_manifest(ref,models,**({'prior':load(manifest_path(w,'nested'))['manifest_sha256'],'training':digest(summary_path(w,'boundary'))} if s=='prospective' else {}))
        path=manifest_path(w,s)
        if path.exists():require(load(path)==m,'derived manifest changed')
        else:atomic(path,m)
    if s in PARENT:
        src=w/OUTPUT[PARENT[s]];dest=w/OUTPUT[s]
        # Atomic directory installation: interruption leaves only a staging tree.
        if not dest.exists():
            tmp=dest.with_name(dest.name+'.copying')
            if tmp.exists():shutil.rmtree(tmp)
            shutil.copytree(src,tmp);tmp.rename(dest)


def arguments(w,s):
    args=list(STAGES[s][1]);models=load(w/STATE)['contract']['models']
    if s=='nested':
        m=load(manifest_path(w,s));args+=['--threads',str(m['threads']),'--device',m['device']]
        for f in FAMILY:
            for k in ('model','sae'):args+=['--'+f+'-'+k,m['identities'][f][k]]
    if s in ('representation-fiber','behavior-cached'):args+=['--output',OUTPUT[s]]
    return args


def reproduce(root,workspace,models,python=None,through=None):
    root=Path(root).resolve();w=Path(workspace).resolve();models=Path(models).resolve();python=Path(python or sys.executable).absolute()
    verify_sources(root);check_workspace(root,w,models);c=contract(root,models,python)
    # Historical paths are not consulted. Exact checkpoint bytes are required.
    for n,h in load(root/'configs/reference_hashes.json').items():require(digest(root/n)==h,'reference hash '+n)
    w.mkdir(parents=True,exist_ok=True)
    with (w/'.scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=w/STATE
        if p.exists():
            state=load(p);require(state['contract']==c,'workspace belongs to another configuration');check_receipts(root,w,state)
        else:
            require(not any(x.name!='.scheduler.lock' for x in w.iterdir()),'fresh workspace must be empty')
            verify_checkpoints(root,models);runtime=runtime_probe(python,load(root/'configs/v63_manifest.json')['versions'])
            for f in frozen_root(root).glob('*.py'):shutil.copy2(f,w/f.name)
            state={'contract':c,'contract_sha256':canonical(c),'runtime':runtime,'completed':{},'inflight':None};atomic(p,state)
        # Recheck weights on every continuation. Kernels independently check identity on load.
        if state['completed'] or state['inflight']:
            verify_checkpoints(root,models);runtime=runtime_probe(python,load(root/'configs/v63_manifest.json')['versions']);require(runtime==state['runtime'],'runtime/device changed on resume')
        end=ORDER.index(through)+1 if through else len(ORDER)
        for s in ORDER[:end]:
            if s in state['completed']:continue
            require(state['inflight'] in (None,s),'different unfinished stage')
            if state['inflight'] is None:
                require(not (w/OUTPUT[s]).exists(),'unexpected unreceipted output '+s);state['inflight']=s;atomic(p,state)
            prepare_stage(root,w,s,models)
            print('START',s,flush=True);logs=w/'logs';logs.mkdir(exist_ok=True)
            cmd=[str(python),'-u','-m','behavioral_widths._portable_worker',str(root),str(w),s,*arguments(w,s)]
            # Preserve a log and stream progress to terminal.
            with (logs/(s+'.log')).open('a') as log:
                proc=subprocess.Popen(cmd,cwd=w,env=runtime_env(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                    if proc.wait():raise subprocess.CalledProcessError(proc.returncode,cmd)
                except BaseException:
                    if proc.poll() is None:proc.terminate();proc.wait()
                    raise
            validate_summary(root,w,s)
            # Validate completed predecessors before accepting the new output.
            check_receipts(root,w,state)
            r={'stage':s,'inputs':{k:state['completed'][k]['receipt_sha256'] for k in ORDER[:ORDER.index(s)]},'summary_sha256':digest(summary_path(w,s)),'files':inventory(w/OUTPUT[s],w)}
            r['receipt_sha256']=canonical(r);state['completed'][s]=r;state['inflight']=None;atomic(p,state);print('COMPLETE',s,flush=True)
        return status(w)


SAMPLE_CONTEXTS=('000','001','005','006','007','013','015')

def independent(root,output,workspace=None,raw_root=None):
    root=Path(root).resolve();output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    require(bool(workspace)!=bool(raw_root),'specify exactly one independent replay input')
    if workspace:
        w=Path(workspace).resolve();verify_run(root,w);state=load(w/STATE);require('prospective' in state['completed'],'prospective stage not complete')
        source=w/OUTPUT['prospective'];inv=output.with_name(output.stem+'_inventory.json')
        require(w not in output.parents and w!=output,'output must be outside the fresh workspace')
        # The separate checker accepts the same inventory schema for newly
        # generated witnesses. Never compare their bytes to historical hashes.
        atomic(inv,{'trees':{RUNS['prospective']:{'files':state['completed']['prospective']['files']}}})
    else:
        source=Path(raw_root).resolve()/'runs'/RUNS['prospective'];inv=root/'data/provenance/inventory.json'
        require(source not in output.parents and source!=output,'output inside raw evidence')
    args=[sys.executable,'-u',str(root/'verification/replay_sample.py'),'--root',str(source),'--inventory',str(inv),'--output',str(output)]
    for context in SAMPLE_CONTEXTS:args+=['--context',context]
    subprocess.run(args,env=runtime_env(),check=True)
    d=load(output);require(set(d['contexts'])==set(SAMPLE_CONTEXTS) and all(set(x['arms'])=={'sphere','recentered'} for x in d['contexts'].values()),'independent sample coverage incomplete')
    print('independent replay:',len(d['contexts']),'contexts,',sum(len(x['arms']) for x in d['contexts'].values()),'panels')
    return d
