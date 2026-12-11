#!/usr/bin/env python3
"""MNSD v63: matched, tokenizer-preflighted replication of unchanged v62.
Run from the v25 project directory, with v62 and its dependencies installed.
Default: 16 IOI + 16 subtraction prompts, both model families, seed 67.
"""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, ast, csv, fcntl, gc, hashlib, json, sys, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_prospective_width as v62
from mnsd_models_v251 import LM, Encoder, NAMES, PLACES, ITEMS, TEMPLATES, text
from mnsd_llama import LlamaLM, EleutherEncoder, HOOK
from mnsd_arithmetic import digit_tokens, prompt
from mnsd_reconstruction_width import stream_sha
from summarize_prospective_width import verify

PROTOCOL='v63-matched-replication-v62'
FAMILIES=('llama','qwen')
TASKS=('ioi','subtraction')
DEFAULTS={'llama':('models/llama31-8b','models/llama-sae64x'), 'qwen':('models/qwen35-9b-base-ms','models/qwen-scope-ms')}
PRIMARY='500.0'; HARDER='1000.0'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def load(p):return json.loads(Path(p).read_text())

def atomic(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(d,f,separators=(',',':'),allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def code_hashes():
    # Recursively fingerprint the actual local modules used by the runner.
    root=Path(__file__).resolve().parent;pending=[Path(__file__).resolve(),root/'mnsd_prospective_width.py',root/'summarize_prospective_width.py'];out={}
    while pending:
        p=pending.pop()
        if p.name in out:continue
        raw=p.read_bytes();out[p.name]=hashlib.sha256(raw).hexdigest()
        for node in ast.walk(ast.parse(raw)):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for n in names:
                q=root/(n.split('.')[0]+'.py')
                if q.is_file() and q.name not in out:pending.append(q)
    return out

class TokenizerOnly:
    def __init__(self,tok,family):self.tok=tok;self.family=family
    def ids(self,t):
        ids=self.tok.encode(t,add_special_tokens=False)
        if self.family=='llama':
            if self.tok.bos_token_id is None:raise ValueError('Llama tokenizer missing BOS')
            return [int(self.tok.bos_token_id)]+ids
        return ids
    continuation=LM.continuation

def tokens(lm,s):
    if s['task']=='ioi':
        e=s['entity'];ab=[lm.continuation(s['text'],e[e[3]]),lm.continuation(s['text'],e[1-e[3]])]
    else:
        d=digit_tokens(lm,s['text']);ab=[d[s['answer']-1],d[s['competitor']-1]] if d is not None else [None,None]
    return [int(x) for x in ab] if None not in ab and ab[0]!=ab[1] else None

def collect_history(root,excluded):
    """Exact string matches anywhere in prior JSON, including donor prompts."""
    seen=set();paths=[];root=Path(root);excluded=Path(excluded).resolve()
    if not root.is_dir():raise ValueError('historical run directory missing')
    for p in sorted(root.rglob('*.json')):
        if p.resolve().is_relative_to(excluded):continue
        d=load(p);paths.append(str(p.resolve()))
        stack=[d]
        while stack:
            x=stack.pop()
            if isinstance(x,dict):stack.extend(x.values())
            elif isinstance(x,list):stack.extend(x)
            elif isinstance(x,str) and (x.startswith(('When ','After ','While ')) or ' - ' in x and x.endswith(' = ')):seen.add(x)
    if not paths:raise ValueError('no historical run JSONs found')
    return seen,paths

def donor_token_counts(lm,s,ab):
    e=s['entity'];n=len(lm.ids(s['text']));counts=[0,0]
    for p in PLACES:
        for i in ITEMS:
            if (p,i)==(s['place'],s['item']):continue
            for side in (0,1):
                ee=(e[0],e[1],e[2],e[3] if side==0 else 1-e[3]);t=text(ee,p,i)
                if len(lm.ids(t))==n and [lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]==ab:counts[side]+=1
    return counts

def select_manifest(lms,history,nioi,nsub):
    rng=np.random.default_rng(np.random.SeedSequence([67,6301]));specs=[];reject=[];used=set()
    pairs=[(x,y) for j,x in enumerate(NAMES) for y in NAMES[j+1:]];rng.shuffle(pairs)
    # Unique unordered name pair; choose one template/place/item per pair without looking at outputs.
    for x,y in pairs:
        if len(specs)>=nioi:break
        if rng.integers(2):x,y=y,x
        e=[x,y,int(rng.integers(len(TEMPLATES))),int(rng.integers(2))];p=str(rng.choice(PLACES));i=str(rng.choice(ITEMS));t=text(e,p,i)
        s=dict(index=len(specs),task='ioi',entity=e,place=p,item=i,text=t)
        if t in history:reject.append(dict(spec=s,reason='historical_prompt'));continue
        ab={f:tokens(lms[f],s) for f in FAMILIES}
        if any(v is None for v in ab.values()):reject.append(dict(spec=s,reason='tokenization',tokens=ab));continue
        counts={f:donor_token_counts(lms[f],s,ab[f]) for f in FAMILIES}
        if any(min(v)<64 for v in counts.values()):reject.append(dict(spec=s,reason='donor_token_capacity',counts=counts));continue
        s.update(preflight_tokens=ab,preflight_donor_token_counts=counts);specs.append(s);used.add(t)
    if len(specs)!=nioi:raise ValueError(f'only {len(specs)} eligible IOI prompts')
    # Separate anchor operands (<2000) from v62 subtraction donor range (>=2000).
    rng=np.random.default_rng(np.random.SeedSequence([67,6302]));nums=rng.permutation(np.arange(1300,2000)).tolist();order=[]
    while len(order)<nsub:order.extend(rng.permutation(np.arange(1,10)).tolist())
    pos=0
    for ans in order[:nsub]:
        alt=int(rng.choice([v for v in (ans-1,ans+1) if 1<=v<=9]));accepted=False
        while pos<len(nums):
            num=int(nums[pos]);pos+=1;t=prompt(num,ans);s=dict(index=len(specs),task='subtraction',num=num,answer=int(ans),competitor=alt,text=t)
            if t in history or t in used:reject.append(dict(spec=s,reason='historical_or_duplicate_prompt'));continue
            ab={f:tokens(lms[f],s) for f in FAMILIES}
            if any(v is None for v in ab.values()):reject.append(dict(spec=s,reason='tokenization',tokens=ab));continue
            s['preflight_tokens']=ab;specs.append(s);used.add(t);accepted=True;break
        if not accepted:raise ValueError('insufficient eligible subtraction prompts')
    return specs,reject

def identity(model,sae,family):
    # Record actual local weight bytes, not just model names/configs.
    model=Path(model).resolve();sae=Path(sae).resolve()
    weights=sorted(model.glob('*.safetensors'))+sorted(model.glob('pytorch_model*.bin'))
    if not weights:raise ValueError('no local model weight files: '+str(model))
    aux=sorted({p for pat in ('config.json','generation_config.json','tokenizer*','*.model','*.tiktoken','special_tokens_map.json','added_tokens.json','vocab*','merges*','*.index.json','mnsd_download.json') for p in model.glob(pat) if p.is_file()})
    sp=sae/HOOK/'sae.safetensors' if family=='llama' else sae/'layer23.sae.pt'
    sc=sae/HOOK/'cfg.json' if family=='llama' else sae/'config.json'
    print('fingerprinting',family,'local model and SAE files',flush=True)
    return dict(model=str(model),sae=str(sae),files={p.name:stream_sha(p) for p in weights+aux},sae_weight_sha256=stream_sha(sp),sae_config_sha256=stream_sha(sc))

def make_manifest(a,root,paths):
    from transformers import AutoTokenizer
    import transformers, scipy
    ident={f:identity(*paths[f],f) for f in FAMILIES}
    lms={f:TokenizerOnly(AutoTokenizer.from_pretrained(paths[f][0],local_files_only=True),f) for f in FAMILIES}
    hist,hpaths=collect_history(a.history_dir,root);specs,reject=select_manifest(lms,hist,a.ioi,a.subtraction)
    m=dict(protocol=PROTOCOL,base_protocol=v62.PROTOCOL,seed=67,cfg=v62.CFG,alphas=list(v62.ALPHAS),betas=list(v62.BETAS),caps={str(k):v for k,v in v62.CAPS.items()},primary=[2.,500.],harder=[2.,1000.],counts=dict(ioi=a.ioi,subtraction=a.subtraction),specs=specs,preflight_rejections=reject,history_files=hpaths,history_prompt_count=len(hist),identities=ident,code_hashes=code_hashes(),device=a.device,threads=a.threads,versions=dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__))
    m['manifest_sha256']=digest(m);atomic(root/'manifest.json',m);return m

def validate_manifest(m):
    q=dict(m);h=q.pop('manifest_sha256')
    if h!=digest(q):raise ValueError('manifest hash mismatch')
    if m['protocol']!=PROTOCOL or m['seed']!=67 or m['cfg']!=v62.CFG or m['caps']!={str(k):v for k,v in v62.CAPS.items()} or m['alphas']!=list(v62.ALPHAS) or m['betas']!=list(v62.BETAS):raise ValueError('protocol mismatch')
    ss=m['specs'];ids=[s['index'] for s in ss]
    if ids!=list(range(len(ss))) or len({s['text'] for s in ss})!=len(ss) or Counter(s['task'] for s in ss)!=Counter({k:v for k,v in m['counts'].items() if v}):raise ValueError('manifest cohort mismatch')

def record_path(root,f,i):return root/f/f'{i:03d}.json'

def row_summary(f,s,r=None):
    row=dict(family=f,index=s['index'],task=s['task'],text=s['text'],status='pending',primary_strict=None,harder_strict=None,old_exact4_primary=None,union_exact5_primary=None,raw_lower_500=None,raw_lower_1000=None,relative_lower_500=None,L0=None,pairs4=None,pairs5=None,union_upper=None,forwards=None,gradients=None,seconds=None)
    if r is None:return row
    row.update(status=r['status'],forwards=r['forwards'],gradients=r['gradients'],seconds=r['seconds'])
    for d in ('4','5'):
        p=r.get('panels',{}).get(d,{})
        if p.get('status')=='ok':row['pairs'+d]=len(p['panel'])
    if r['status']=='ok':
        n=r['nested']['2.0'];g=r['panels']['5']['gain']['2.0'];row.update(primary_strict=n[PRIMARY]['strict_increase'],harder_strict=n[HARDER]['strict_increase'],old_exact4_primary=n[PRIMARY]['old_exact4'],union_exact5_primary=n[PRIMARY]['union_exact5'],raw_lower_500=g[PRIMARY]['raw_lower'],raw_lower_1000=g[HARDER]['raw_lower'],relative_lower_500=g[PRIMARY]['relative_lower'],L0=r['L0'],union_upper=r['union']['upper'])
    return row

def read_record(p,m,f,s,reverify=False):
    e=load(p);r=e['record'];expected=dict(manifest_sha256=m['manifest_sha256'],family=f,index=s['index'],record_sha256=digest(r),verified=True)
    if e['receipt']!=expected or any(r.get(k)!=v for k,v in s.items()):raise ValueError('checkpoint receipt/manifest mismatch: '+str(p))
    if reverify:verify(r)
    return r

def commit(root,m,f,s,r):
    p=record_path(root,f,s['index']);pending=p.with_suffix('.unverified.json')
    atomic(pending,dict(manifest_sha256=m['manifest_sha256'],family=f,record_sha256=digest(r),record=r)) # preserve raw evidence even if verification raises
    verify(r)
    atomic(p,dict(receipt=dict(manifest_sha256=m['manifest_sha256'],family=f,index=s['index'],record_sha256=digest(r),verified=True),record=r));pending.unlink()

def summary(root,m,reverify=False):
    rows=[]
    for f in FAMILIES:
        for s in m['specs']:
            p=record_path(root,f,s['index']);r=read_record(p,m,f,s,reverify) if p.exists() else None;rows.append(row_summary(f,s,r))
    return rows

def report(root,m,rows):
    groups=[]
    for f in (*FAMILIES,'all'):
        for task in (*TASKS,'all'):
            rr=[r for r in rows if (f=='all' or f==r['family']) and (task=='all' or task==r['task'])];ok=[r for r in rr if r['status']=='ok'];done=[r for r in rr if r['status']!='pending'];g=dict(family=f,task=task,planned=len(rr),observed=len(done),completed=len(ok),primary=sum(r['primary_strict'] is True for r in rr),harder=sum(r['harder_strict'] is True for r in rr),statuses=dict(Counter(r['status'] for r in rr)),forwards=sum(r['forwards'] or 0 for r in rr),gradients=sum(r['gradients'] or 0 for r in rr),pairs4=sum(r['pairs4'] or 0 for r in rr),pairs5=sum(r['pairs5'] or 0 for r in rr));groups.append(g)
    atomic(root/'summary.json',dict(manifest_sha256=m['manifest_sha256'],complete=all(r['status']!='pending' for r in rows),groups=groups,rows=rows))
    p=root/'summary.tsv';tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    tmp.replace(p)
    for g in groups:
        print(f"{g['family']:5} {g['task']:11} observed {g['observed']}/{g['planned']} completed {g['completed']} primary {g['primary']} harder {g['harder']} {g['statuses']}",flush=True)

def run_family(a,root,m,f,rows):
    todo=[s for s in m['specs'] if not record_path(root,f,s['index']).exists()]
    if not todo:return
    ident=m['identities'][f];model,sae=ident['model'],ident['sae']
    if identity(model,sae,f)!=ident:raise ValueError('model/SAE bytes changed since preflight')
    torch.manual_seed(67);torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=model,device=a.device,dtype='fp32',layer=23)
    if f=='llama':enc=EleutherEncoder(sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la);weight=enc.checkpoint_sha
    else:enc=Encoder(sae,23,a.device);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max());lm=LM(la);weight=stream_sha(Path(sae)/'layer23.sae.pt')
    if weight!=ident['sae_weight_sha256']:raise ValueError('loaded SAE hash mismatch')
    try:
        for s in todo:
            p=record_path(root,f,s['index']);pending=p.with_suffix('.unverified.json')
            if tokens(lm,s)!=s['preflight_tokens'][f]:raise ValueError('loaded tokenizer differs from preflight')
            if pending.exists():
                print('RECOVER saved unverified evidence',pending,flush=True);e=load(pending);r=e['record']
                if e['manifest_sha256']!=m['manifest_sha256'] or e['family']!=f or e['record_sha256']!=digest(r) or any(r.get(k)!=v for k,v in s.items()):raise ValueError('pending record manifest mismatch')
            else:
                print(f'\nSTART {f} {s["index"]+1}/{len(m["specs"])} {s["task"]}: {s["text"]}',flush=True);t=time.monotonic();before=lm.calls,lm.grads
                r=v62.analyze(lm,enc,s,wmax,bmax,f);r.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1],seconds=time.monotonic()-t)
            commit(root,m,f,s,r)
            ix=FAMILIES.index(f)*len(m['specs'])+s['index'];rows[ix]=row_summary(f,s,r);report(root,m,rows)
            print('SAVED',p,r['status'],flush=True);del r;gc.collect()
    finally:
        del lm,enc;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',default='runs/v63_batch_67');p.add_argument('--history-dir',default='runs');p.add_argument('--ioi',type=int,default=16);p.add_argument('--subtraction',type=int,default=16);p.add_argument('--threads',type=int,default=8);p.add_argument('--device',default='cuda')
    for f,(mo,sa) in DEFAULTS.items():p.add_argument('--'+f+'-model',default=mo);p.add_argument('--'+f+'-sae',default=sa)
    p.add_argument('--preflight-only',action='store_true');p.add_argument('--summary-only',action='store_true');p.add_argument('--verify',action='store_true',help='recheck saved certificates without model loading when used with --summary-only');a=p.parse_args()
    if min(a.ioi,a.subtraction)<0 or not 1<=a.ioi+a.subtraction<=120 or a.threads<1:p.error('invalid cohort or thread count')
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    with (root/'batch.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('another batch process is already running')
        paths={f:(getattr(a,f+'_model'),getattr(a,f+'_sae')) for f in FAMILIES};mp=root/'manifest.json'
        if mp.exists():m=load(mp);validate_manifest(m)
        elif a.summary_only:raise SystemExit('manifest does not exist')
        else:
            if any(root.glob('*/*.json')):raise ValueError('records exist without frozen manifest')
            m=make_manifest(a,root,paths);validate_manifest(m)
        if not a.summary_only:
            if m['counts']!=dict(ioi=a.ioi,subtraction=a.subtraction) or m['device']!=a.device or m['threads']!=a.threads or m['code_hashes']!=code_hashes():raise ValueError('frozen batch settings/code changed; use the original command')
            import transformers, scipy
            if m['versions']!=dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__):raise ValueError('library versions changed since preflight')
            for f in FAMILIES:
                if [str(Path(x).resolve()) for x in paths[f]]!=[m['identities'][f]['model'],m['identities'][f]['sae']]:raise ValueError('model paths changed')
        if a.verify and m['code_hashes']!=code_hashes():raise ValueError('verification code changed since preflight')
        print('FROZEN MANIFEST',m['manifest_sha256'],'prompts',len(m['specs']),'preflight rejections',dict(Counter(r['reason'] for r in m['preflight_rejections'])),flush=True)
        rows=summary(root,m,a.verify);report(root,m,rows)
        if a.summary_only or a.preflight_only:return
        for f in FAMILIES:run_family(a,root,m,f,rows)
        report(root,m,rows);print('BATCH COMPLETE',flush=True)

if __name__=='__main__':main()
