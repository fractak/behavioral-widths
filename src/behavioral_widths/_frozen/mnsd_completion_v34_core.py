"""Retrospective, split-fit Qwen representation completion audit. No model training."""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_replication import replay, state_hash, is_budget
from mnsd_topk import support
from mnsd_verify_fibers import code_check, bound_dot, bins, clearance
from mnsd_completion_lp import decision_lp

METHODS=('witness','random','residual_pca','gradient','donor_contrast')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(path):
    d=json.loads(Path(path).read_text())
    if not d.get('complete') or d['settings']['seed']!=67:raise ValueError('expected complete seed-67 source')
    return d

CONFIG_KEYS=('model_config_sha256','sae_config_sha256')
SOURCE_FIELDS=('seed','layer','rho','q','code_tol','tau','replay_tol','max_rounds','scales',*CONFIG_KEYS)

def resolved_settings(data,path,discovery=None):
    """Resolve v28's hash-linked discovery metadata, or use v30's direct hashes."""
    cfg=dict(data['settings'])
    if not all(k in cfg for k in CONFIG_KEYS):
        if not cfg.get('discovery') or not cfg.get('discovery_sha256'):
            raise ValueError(f'{path}: missing config hashes and discovery provenance')
        recorded=Path(cfg['discovery'])
        candidates=[Path(discovery)] if discovery else [recorded,Path(path).parent/recorded.name]
        parent=next((p for p in candidates if p.is_file() and sha(p)==cfg['discovery_sha256']),None)
        if parent is None:
            raise ValueError(f'{path}: cannot locate discovery JSON with recorded SHA256; restore {recorded} or pass --discovery PATH')
        old=source(parent)['settings']
        if old.get('dtype')!='fp32' or old.get('family')!='qwen' or old.get('layer')!=cfg.get('layer'):
            raise ValueError(f'{path}: incompatible discovery settings')
        for k in CONFIG_KEYS:
            if k not in old or (k in cfg and cfg[k]!=old[k]):
                raise ValueError(f'{path}: inconsistent discovery config hash {k}')
            cfg[k]=old[k]
    for k in CONFIG_KEYS:
        v=cfg[k]
        if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):
            raise ValueError(f'{path}: invalid SHA256 {k}')
    return cfg

def validate_sources(src,test,cli):
    cfg=resolved_settings(src,cli.train,cli.discovery)
    tc=resolved_settings(test,cli.test,cli.discovery)
    for f in SOURCE_FIELDS:
        if f not in cfg or f not in tc or cfg[f]!=tc[f]:
            raise ValueError('source settings missing or mismatch '+f)
    for path,key in [(cli.model,CONFIG_KEYS[0]),(cli.sae,CONFIG_KEYS[1])]:
        if sha(Path(path)/'config.json')!=cfg[key]:raise ValueError('checkpoint config mismatch '+key)
    return cfg

def basis(X,r,center=False,normalize=False):
    X=np.asarray(X,float)
    if center:X=X-X.mean(0)
    if normalize:X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30)
    _,s,V=np.linalg.svd(X,full_matrices=False)
    rank=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    if rank<r:raise ValueError(f'training rank {rank} < requested rank {r}')
    return V[:r],s[:r]

def extra_check(U,h1,h2,q,tol):
    if not len(U):return dict(extra_valid=True,extra_l2_upper=0.,extra_quantized=True)
    a,b=U@h1,U@h2; w=float(np.max(np.abs(U))); e1,e2=bound_dot(h1,w,0),bound_dot(h2,w,0)
    upper=float(np.linalg.norm(a-b)+np.sqrt(len(U))*(e1+e2)); S=np.arange(len(U)); same=bins(a,b,S,S,e1,e2,[q])[str(q)]
    return dict(extra_valid=bool(upper<=tol and same),extra_l2_upper=upper,extra_quantized=same)

def load_anchor(lm,r,tol):
    h,f,_,_=lm.run(r['text'],r['tokens']);h=h.astype(float)
    if abs(f-r['clean_margin'])>tol:raise RuntimeError('clean margin mismatch')
    D=[]
    for d in r['donors']:
        v,m,_,_=lm.run(d['text'],r['tokens'])
        if abs(m-d['margin'])>tol:raise RuntimeError('donor margin mismatch')
        D.append(v.astype(float)-h)
    return h,np.array(D)

def residual(enc,h):
    z=enc.encode(h); S=support(z,enc.k); v,_,_=enc.decoded_diff(z,np.zeros_like(z),S,np.empty(0,int))
    return h-v # common decoder bias cancels under PCA centering

def fit(lm,enc,rows,a,wmax,bmax,rng):
    W=[];G=[];P=[];C=[]; train=[]
    for r in rows:
        if r['status']!='ok':continue
        h,D=load_anchor(lm,r,a.replay_tol);t,ab=r['text'],r['tokens'];p=r['panel']
        P.append(residual(enc,h)); sides=np.array([d['role_contrast'] for d in r['donors']],bool)
        for side in (False,True):
            ids=np.flatnonzero(sides==side); ids=rng.choice(ids,min(8,len(ids)),replace=False)
            P.extend(residual(enc,h+D[j]) for j in ids)
        C.append(D[~sides].mean(0)-D[sides].mean(0))
        for cell in p['cells']:
            _,_,g,_=lm.run(t,ab,h+np.array(cell['center'])@D,True);G.append(g.astype(float))
        w=p['best']['local_decision']
        if w and w['confirmed'] and w['confirmed_clearance']>=a.tau:
            v,m,_,_=lm.run(t,ab,h+np.array(w['x'])@D);u,n,_,_=lm.run(t,ab,h+np.array(w['y'])@D);v,u=v.astype(float),u.astype(float)
            info,_=code_check(enc,v,u,[a.q],wmax,bmax)
            if [state_hash(v),state_hash(u)]!=w['state_hashes'] or max(abs(m-w['confirmed_margins'][0]),abs(n-w['confirmed_margins'][1]))>a.replay_tol or not info['quantized_equal'][str(a.q)] or info['code_l2_upper'] is None or info['code_l2_upper']>a.code_tol:raise RuntimeError('training witness mismatch')
            W.append((v-u) if m>n else (u-v));train.append(r['index'])
        print('fit anchor',r['index'],'witnesses',len(W),flush=True)
    R=max(a.ranks); U={}; spectra={}
    for name,X,center,norm in [('witness',W,False,True),('residual_pca',P,True,False),('gradient',G,False,True),('donor_contrast',C,False,True)]:
        U[name],s=basis(X,R,center,norm);spectra[name]=s.tolist()
    U['random']=np.linalg.qr(rng.normal(size=(U['witness'].shape[1],R)))[0].T
    return U,dict(training_witness_indices=train,counts=dict(witness=len(W),gradient=len(G),residual_pca=len(P),donor_contrast=len(C)),spectra=spectra)

def audit(lm,enc,r,a,U,wmax,bmax):
    h,D=load_anchor(lm,r,a.replay_tol);t,ab=r['text'],r['tokens'];p=r['panel'];z,B=enc.affine(h,D);cost=np.linalg.norm(D,axis=1);cap=p['cap'];rho=a.rho
    configurations=[('base',0,np.empty((0,len(h))))]+[(m,k,U[m][:k]) for m in getattr(a,'methods',METHODS) for k in a.ranks]
    out={f'{m}:{k}':[] for m,k,_ in configurations}
    for i,cell in enumerate(p['cells']):
        v=np.array(cell['center']);S=np.array(cell['support']);hh,fc,g,_=lm.run(t,ab,h+v@D,True);g=g.astype(float); b=float(fc+g@(h-hh)); gc=D@g
        zz=z+B@v;gap=float(zz[S].min()-np.max(np.delete(zz,S)));guard=min(1e-5,.1*gap)
        if guard<=0:raise RuntimeError('saved center not interior')
        for m,k,u in configurations:
            sol=decision_lp(z,B,S,gc,b,rho,cost,cap,guard,a.max_rounds,extra=u@D.T if k else None)
            rec={k1:v1 for k1,v1 in sol.items() if k1 not in ('x','y')};rec.update(cell=i,replays=[])
            for row in replay(lm,enc,t,ab,h,D,cost,rho,cap,sol,v,S,a,wmax,bmax):
                h1,h2=[(h+np.array(row[key])@D).astype(np.float32).astype(float) for key in ('x','y')]
                if [state_hash(h1),state_hash(h2)]!=row['state_hashes']:raise RuntimeError('cast prediction mismatch')
                ex=extra_check(u,h1,h2,a.q,a.code_tol); row.update(ex);row['augmented_valid']=bool(row['valid'] and ex['extra_valid']);rec['replays'].append(row)
            out[f'{m}:{k}'].append(rec)
    best={}
    for m,k,u in configurations:
        key=f'{m}:{k}';rr=[r1 for c in out[key] for r1 in c['replays']]; good=[r1 for r1 in rr if r1['augmented_valid']]; w=max(good,key=lambda x:(x['clearance'],x['gap'])) if good else None
        if w:
            states=[lm.run(t,ab,h+np.array(w[j])@D) for j in ('y','x')][::-1];v1,v2=[j[0].astype(float) for j in states]; margins=[j[1] for j in states];tops=[j[3] for j in states];info,_=code_check(enc,v1,v2,[a.q],wmax,bmax); ex=extra_check(u,v1,v2,a.q,a.code_tol)
            ok=bool([state_hash(v1),state_hash(v2)]==w['state_hashes'] and max(abs(x-y) for x,y in zip(margins,w['margins']))<=a.replay_tol and info['robust_support'] and info['quantized_equal'][str(a.q)] and info['code_l2_upper'] is not None and info['code_l2_upper']<=a.code_tol and ex['extra_valid'])
            best[key]=dict(w,confirmed=ok,confirmed_clearance=clearance(margins),confirmed_margins=margins,full_switch=bool(ok and clearance(margins)>=a.tau and tops==[ab[0] if x>0 else ab[1] for x in margins]))
        else:best[key]=None
    return dict(results=out,best=best,source_robust=bool(p['best']['local_decision'] and p['best']['local_decision']['confirmed'] and p['best']['local_decision']['confirmed_clearance']>=a.tau))

def run(cli):
    src=source(cli.train);test=source(cli.test);cfg=validate_sources(src,test,cli);fields=SOURCE_FIELDS
    a=SimpleNamespace(**{f:cfg[f] for f in fields},ranks=cli.ranks);train=src['anchors'][:cli.train_count]; train_text={r['text'] for r in train}|{d['text'] for r in train for d in r.get('donors',[])}
    rows=test['anchors'][cli.train_count:] if sha(cli.train)==sha(cli.test) else test['anchors']; rows=rows[:cli.anchors] if cli.anchors else rows
    if not rows or any(r['text'] in train_text or any(d['text'] in train_text for d in r.get('donors',[])) for r in rows):raise ValueError('train/test exact prompt leakage or empty evaluation')
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=cli.model,device=cli.device,dtype='fp32',layer=a.layer));enc=Encoder(cli.sae,a.layer,cli.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    settings={k:v for k,v in vars(cli).items() if k not in ('resume','output')};settings.update(train_sha=sha(cli.train),test_sha=sha(cli.test),source_settings={f:cfg[f] for f in fields}); out=Path(cli.output);data={'settings':settings,'anchors':[]}
    if out.exists():
        if not cli.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
        U={m:np.asarray(v) for m,v in data['bases'].items()}
    else:
        U,meta=fit(lm,enc,train,a,wmax,bmax,np.random.default_rng(np.random.SeedSequence([67,3301])));meta.update(forwards=lm.calls,gradients=lm.grads);data.update(bases={m:v.tolist() for m,v in U.items()},training=meta);atomic(out,data)
    for r in rows:
        if any(x['index']==r['index'] for x in data['anchors']):continue
        rec={k:r[k] for k in ('index','text','status')};before=(lm.calls,lm.grads)
        if r['status']=='ok':rec.update(audit(lm,enc,r,a,U,wmax,bmax))
        rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data);print('audit anchor',r['index'],flush=True)
    data.update(complete=True,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cli.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--discovery',help='optional relocated v26 discovery JSON (must match recorded SHA256)');p.add_argument('--test',required=True);p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--train-count',type=int,default=12);p.add_argument('--ranks',nargs='+',type=int,default=[1,2,4,8]);p.add_argument('--anchors',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.train_count<1 or a.anchors<0 or sorted(set(a.ranks))!=a.ranks or min(a.ranks)<1:p.error('invalid settings')
    run(a)
if __name__=='__main__':main()
