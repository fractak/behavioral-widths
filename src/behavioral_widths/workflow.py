"""Strict execution bridge to immutable historical experiment kernels.
No changes to scientific settings, manifest hashes or dependency checks.
"""
import os, sys, json, shutil, subprocess, tarfile, hashlib
from pathlib import Path
from .report import load, digest, require, RUNS

STAGES={
 'nested':('mnsd_batch63.py',[],None),
 'arithmetic':('mnsd_review64.py',[],None),
 'physical':('mnsd_physical65.py',['--output-dir','runs/v65_logits_67','--replay-logits'],None),
 'metric':('mnsd_fullmetric66.py',[],None),
 'direction':('mnsd_matched67.py',[],None),
 'dose':('mnsd_dose68.py',[],None),
 'boundary':('mnsd_boundary69.py',[],None),
 'prospective':('mnsd_prospective70.py',[],None),
 'gram':('mnsd_gram_audit.py',['--root','runs/v70_prospective_67'],None),
 'representation-fiber':('mnsd_repbenchmark71.py',['--domain','fiber'],None),
 'representation-neutral':('mnsd_repbenchmark71.py',['--domain','neutral'],None),
 'behavior-cached':('mnsd_behavior72.py',['--stage','cached'],None),
 'behavior-matched':('mnsd_behavior72.py',['--stage','matched'],None),
 'optimization':('mnsd_socp_pilot.py',[],None),
}
REPLAY={
 'nested':('mnsd_batch63.py',['--summary-only','--verify']),
 'prospective':('mnsd_prospective70.py',['--summary-only','--verify']),
 'representation':('mnsd_repbenchmark71.py',['--summary-only','--verify']),
 'behavior-cached':('mnsd_behavior72.py',['--stage','cached','--verify']),
 'behavior-matched':('mnsd_behavior72.py',['--stage','matched','--verify']),
}

def canonical(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def frozen_root(root): return Path(root)/'src/behavioral_widths/_frozen'
def verify_sources(root):
    root=Path(root);audit=load(root/'configs/source_audit.json');k=frozen_root(root)
    for n,h in audit['frozen_source_sha256'].items():require(digest(k/n)==h,'source hash '+n)
    for i in (63,70):
        m=load(root/f'configs/v{i}_manifest.json');h=m.pop('manifest_sha256');require(canonical(m)==h,'manifest hash');require(all(digest(k/n)==h for n,h in m['code_hashes'].items()),'manifest source')
    return {'frozen_sources':len(audit['frozen_source_sha256']),'manifest_counts':audit['manifest_counts']}

def expected_checkpoints(root):
    root=Path(root);ids=load(root/'configs/checkpoints.json');m=load(root/'configs/v70_manifest.json')
    for fam,v in ids.items():
        for kind,i in v.items():
            files=i['files_sha256'] if kind=='model' else {i['weight_path']:i['weight_sha256'],i['config_path']:i['config_sha256']}
            if kind=='model':require(files==m['identities'][fam]['files'],'model hashes')
            else:require(i['weight_sha256']==m['identities'][fam]['sae_weight_sha256'] and i['config_sha256']==m['identities'][fam]['sae_config_sha256'],'SAE hashes')
            yield fam,kind,i,Path(m['identities'][fam][kind]),files

def verify_checkpoints(root,models=None):
    out=[]
    for fam,kind,i,original,files in expected_checkpoints(root):
        p=Path(models)/original.name if models else original
        for name,h in files.items():
            q=p/name;require(q.is_file(),'missing checkpoint file '+str(q));actual=digest(q);require(actual==h,'checkpoint mismatch '+str(q));out.append(str(q));print('verified',fam,kind,name,flush=True)
    return out

def download(root,models):
    from huggingface_hub import snapshot_download
    root=Path(root);models=Path(models).resolve();models.mkdir(parents=True,exist_ok=True)
    for fam,kind,i,original,files in expected_checkpoints(root):
        p=models/original.name;p.mkdir(exist_ok=True)
        # Fail on unexpected existing bytes; do not overwrite original data.
        for name,h in files.items():
            if (p/name).exists():require(digest(p/name)==h,'existing file mismatch '+str(p/name))
        remote=[n for n in files if n!='mnsd_download.json']
        snapshot_download(repo_id=i['repository'],revision=i['revision'],local_dir=p,allow_patterns=remote,max_workers=1)
        if 'mnsd_download.json' in files:
            src=root/'configs/llama_download_receipt.json';require(digest(src)==files['mnsd_download.json'],'receipt mismatch');shutil.copy2(src,p/'mnsd_download.json')
    return verify_checkpoints(root,models)

def verify_raw(root,raw_root):
    inv=load(Path(root)/'data/provenance/inventory.json')['trees'];n=0
    for tree,r in inv.items():
        for rel,info in r['files'].items():
            p=Path(raw_root)/rel;require(p.is_file() and p.stat().st_size==info['bytes'] and digest(p)==info['sha256'],'raw mismatch '+rel);n+=1
        print('verified',tree,len(r['files']),flush=True)
    return n

def verify_samples(root,samples):
    inv=load(Path(root)/'data/provenance/inventory.json')['trees']['v70_prospective_67']['files'];seen=set()
    for name in ('mnsd_v70_verification_sample.tar.gz','mnsd_v70_remaining_positive.tar.gz'):
        with tarfile.open(Path(samples)/name,'r:gz') as t:
            for m in t:
                if m.isdir():continue
                require(m.isfile() and m.name in inv,'unexpected archive member');h=hashlib.sha256();f=t.extractfile(m)
                for b in iter(lambda:f.read(2**20),b''):h.update(b)
                require(m.size==inv[m.name]['bytes'] and h.hexdigest()==inv[m.name]['sha256'],'sample mismatch '+m.name);seen.add(m.name)
    require(len(seen)==37,'sample coverage');return len(seen)

def prepare(root,workspace,raw_root=None):
    root=Path(root).resolve();w=Path(workspace).resolve();require(w!=root and root not in w.parents,'workspace must be outside repository');require(not w.exists() or not any(w.iterdir()),'workspace must be empty')
    if raw_root:
        raw_root=Path(raw_root).resolve();require(w!=raw_root and raw_root not in w.parents and w not in raw_root.parents,'workspace must not overlap original evidence');verify_raw(root,raw_root)
        inv=load(root/'data/provenance/inventory.json')['trees'];size=sum(r['bytes'] for r in inv.values());w.mkdir(parents=True,exist_ok=True);require(shutil.disk_usage(w).free>size+2**30,'insufficient disk space')
        for r in inv.values():
            for rel in r['files']:
                dest=w/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(raw_root/rel,dest)
        # Pilot witnesses were archived separately from the original inventory.
        p=raw_root/'runs/v71_socp_pilot_67'
        if p.is_dir():shutil.copytree(p,w/'runs/v71_socp_pilot_67')
    w.mkdir(parents=True,exist_ok=True)
    for p in frozen_root(root).glob('*.py'):shutil.copy2(p,w/p.name)
    for i,run in [(63,RUNS['nested']),(70,RUNS['prospective'])]:
        p=w/'runs'/run/'manifest.json';p.parent.mkdir(parents=True,exist_ok=True);src=root/f'configs/v{i}_manifest.json'
        if p.exists():require(digest(p)==digest(src),'workspace manifest mismatch')
        else:shutil.copy2(src,p)
    (w/'.behavioral-widths.json').write_text(json.dumps({'source':load(root/'configs/source_audit.json')['original_archive_sha256'],'mode':'recorded-copy' if raw_root else 'fresh-frozen-stages'},indent=2)+'\n')
    return w

def run_stage(root,workspace,stage,replay=False):
    root=Path(root).resolve();w=Path(workspace).resolve();require(w!=root and root not in w.parents and (w/'.behavioral-widths.json').is_file(),'not a prepared workspace')
    audit=load(root/'configs/source_audit.json');require(load(w/'.behavioral-widths.json')['source']==audit['original_archive_sha256'],'workspace identity')
    for n,h in audit['frozen_source_sha256'].items():require(digest(w/n)==h,'workspace source changed '+n)
    for i,run in [(63,RUNS['nested']),(70,RUNS['prospective'])]:require(digest(w/'runs'/run/'manifest.json')==digest(root/f'configs/v{i}_manifest.json'),'frozen manifest missing or changed')
    if not replay and stage in ('nested','physical','direction','dose','boundary','prospective','representation-neutral','behavior-matched'):
        # Original kernels bind absolute paths and runtime identities; no hidden relocation.
        for fam,kind,i,original,files in expected_checkpoints(root):require(original.is_dir(),'strict runner needs original manifest path: '+str(original))
    script,args=REPLAY[stage] if replay else STAGES[stage][:2]
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    return subprocess.run([sys.executable,'-u',script,*args],cwd=w,env=env,check=True)
