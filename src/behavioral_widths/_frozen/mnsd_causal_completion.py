"""Support-conditioned completion: fit shared directions in reachable SAE fibers.
Pilot: rank fixed in advance; no new prompts or iterative adversarial training.
"""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_completion_v34_core import (source, resolved_settings, SOURCE_FIELDS,
    CONFIG_KEYS, sha, audit, load_anchor, basis)
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_replication import state_hash
from mnsd_topk import support
from mnsd_verify_fibers import code_check

METHODS=('gradient','fiber_pca','conditional','random')

def row_basis(M):
    M=np.asarray(M,float)
    if not M.size: return np.empty((0,M.shape[1]))
    _,s,V=np.linalg.svd(M,full_matrices=False)
    return V[s>max(1e-12,1e-10*s[0])]

def fiber_basis(D,W):
    """Rows span range(D.T) intersect kernel(W), ignoring inequalities."""
    R=row_basis(D); A=np.asarray(W,float)@R.T
    if not A.size:return R
    _,s,V=np.linalg.svd(A,full_matrices=True)
    k=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    return V[k:]@R

def norm_grad(g):
    g=np.asarray(g,float);n=np.linalg.norm(g)
    if not np.isfinite(g).all() or n<=1e-12:raise ValueError('invalid gradient')
    return g/n

def qr(A):
    return np.linalg.qr(A,mode='reduced')[0]

def objective(A, samples, ridge=1e-4):
    """Variable projection: local regression weights are nuisance parameters.
    samples are (Q @ V.T, Q @ normalized_gradient, weight).
    """
    loss=0.; grad=np.zeros_like(A); I=np.eye(A.shape[1]); res=0.
    for Z,y,w in samples:
        H=Z@A;c=np.linalg.solve(H.T@H+ridge*I,H.T@y); e=H@c-y
        res+=w*float(e@e);loss+=w*float(e@e+ridge*(c@c))
        grad+=2*w*np.outer(Z.T@e,c)
    return loss,grad,res

def optimize(A,samples,steps=120,ridge=1e-4):
    A=qr(A); val,G,res=objective(A,samples,ridge);initial=val; n=0
    for _ in range(steps):
        H=A.T@G; T=G-A@((H+H.T)/2); size=float(np.sum(T*T))
        if size<1e-16:break
        step=1.;accepted=False
        for _ in range(24):
            C=qr(A-step*T); v,g,r=objective(C,samples,ridge)
            if v<=val-1e-4*step*size:
                A,val,G,res=C,v,g,r;accepted=True;n+=1;break
            step*=.5
        if not accepted:break
    return A,dict(initial_loss=initial,loss=val,residual=res,steps=n)

def fit_bases(samples,r,steps=120,seed=67):
    # Every anchor has equal total weight, independent of witness availability.
    counts={i:sum(j==i for j,_,_ in samples) for i,_,_ in samples};n=len(counts)
    weights=np.array([1/(n*counts[i]) for i,_,_ in samples]); G=np.array([norm_grad(g) for _,_,g in samples]);P=np.array([Q.T@(Q@g) for (_,Q,_),g in zip(samples,G)])
    # Same data and weights for both PCA baselines. Do not normalize P again.
    raw,_=basis(G*np.sqrt(weights[:,None]),r); projected,_=basis(P*np.sqrt(weights[:,None]),r)
    V=row_basis(np.concatenate([G,P]));
    if len(V)<r:raise ValueError('candidate span too small')
    small=[(Q@V.T,Q@g,w) for (_,Q,_),g,w in zip(samples,G,weights)]
    fits=[];log={}
    for name,U in [('gradient',raw),('fiber_pca',projected)]:
        A=qr(V@U.T);v,_,res=objective(A,small);log[name]=dict(loss=v,residual=res)
        C,meta=optimize(A,small,steps);fits.append((meta['loss'],C,meta,name))
    _,A,meta,start=min(fits,key=lambda x:x[0]);cond=A.T@V
    random=qr(np.random.default_rng(np.random.SeedSequence([seed,3501])).normal(size=(G.shape[1],r))).T
    log['conditional']=dict(meta,start=start);log['candidate_span_rank']=len(V)
    return dict(gradient=raw,fiber_pca=projected,conditional=cond,random=random),log

def collect(lm,enc,rows,a,wmax,bmax):
    samples=[];meta=[]
    for row in rows:
        if row['status']!='ok':raise ValueError('ineligible training anchor')
        h,D=load_anchor(lm,row,a.replay_tol);t,ab=row['text'],row['tokens'];p=row['panel']; cache={};i=row['index']
        def add(x,label,expected=None,expected_hash=None):
            hh,f,g,_=lm.run(t,ab,h+np.asarray(x)@D,True);hh=hh.astype(float)
            if expected is not None and abs(f-expected)>a.replay_tol:raise RuntimeError('training margin replay mismatch')
            if expected_hash is not None and state_hash(hh)!=expected_hash:raise RuntimeError('training witness hash mismatch')
            S=support(enc.encode(hh),enc.k);key=tuple(sorted(S.tolist()))
            if key not in cache:
                W=enc.W[torch.as_tensor(S.copy(),device=enc.device)].cpu().numpy();cache[key]=fiber_basis(D,W)
            Q=cache[key];samples.append((i,Q,g.astype(float)));return hh,f,g,Q,label
        for cell in p['cells']:
            add(cell['center'],'center',cell['center_margin'])
        w=p['best']['local_decision'];has=bool(w and w['confirmed'] and w['confirmed_clearance']>=a.tau);path_error=None
        if has:
            x,y=np.asarray(w['x']),np.asarray(w['y']); ends=[]
            for j,z in enumerate((x,y)):
                ends.append(add(z,'endpoint',w['confirmed_margins'][j],w['state_hashes'][j]))
            h1,h2=ends[0][0],ends[1][0]; info,_=code_check(enc,h1,h2,[a.q],wmax,bmax)
            if not info['robust_support'] or not info['quantized_equal'][str(a.q)] or info['code_l2_upper'] is None or info['code_l2_upper']>a.code_tol:raise RuntimeError('training witness no longer verifies')
            mid=add((x+y)/2,'midpoint'); approx=float((ends[0][2].astype(float)+4*mid[2].astype(float)+ends[1][2].astype(float))@(h1-h2)/6)
            path_error=abs(approx-(ends[0][1]-ends[1][1]))
        ss=[(Q,g) for j,Q,g in samples if j==i];meta.append(dict(index=i,text=t,witness=has,samples=len(ss),fiber_ranks=[len(Q) for Q,g in ss],projected_norm_fraction=float(np.mean([np.linalg.norm(Q@norm_grad(g)) for Q,g in ss])),simpson_gap_error=path_error))
        print('fit',i,'samples',len(ss),'witness',has,flush=True)
    return samples,meta

def run(cli):
    src=source(cli.source);cfg=resolved_settings(src,cli.source,cli.discovery)
    for key,path in zip(CONFIG_KEYS,(cli.model,cli.sae)):
        if sha(Path(path)/'config.json')!=cfg[key]:raise ValueError('checkpoint config mismatch '+key)
    train=src['anchors'][:12];test=src['anchors'][12:]
    if [r['index'] for r in train]!=list(range(12)) or [r['index'] for r in test]!=list(range(12,24)):raise ValueError('expected original Qwen IOI confirmation panel')
    tr_text={r['text'] for r in train}|{d['text'] for r in train for d in r['donors']}
    if any(r['text'] in tr_text or any(d['text'] in tr_text for d in r['donors']) for r in test):raise ValueError('exact train/eval leakage')
    test=test[:cli.anchors] if cli.anchors else test
    a=SimpleNamespace(**{f:cfg[f] for f in SOURCE_FIELDS},ranks=[cli.rank],methods=METHODS)
    settings={k:v for k,v in vars(cli).items() if k not in ('resume','output')};settings.update(task='ioi',ranks=a.ranks,methods=list(METHODS),source_settings={f:cfg[f] for f in SOURCE_FIELDS},source_sha256=sha(cli.source))
    out=Path(cli.output);data={'settings':settings,'anchors':[]}
    if out.exists():
        if not cli.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=cli.model,device=cli.device,dtype='fp32',layer=a.layer));enc=Encoder(cli.sae,a.layer,cli.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    if 'bases' in data:U={k:np.asarray(v) for k,v in data['bases'].items()}
    else:
        samples,meta=collect(lm,enc,train,a,wmax,bmax);U,log=fit_bases(samples,cli.rank,cli.steps)
        data.update(bases={k:v.tolist() for k,v in U.items()},training=dict(samples={'ioi':meta},fit=log,forwards=lm.calls,gradients=lm.grads));atomic(out,data);print('training fit',log,flush=True)
    for r in test:
        if any(v['index']==r['index'] for v in data['anchors']):continue
        rec={k:r[k] for k in ('index','text','status')};before=lm.calls,lm.grads
        if r['status']=='ok':rec.update(audit(lm,enc,r,a,U,wmax,bmax))
        rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data);print('audit',r['index'],flush=True)
    data.update(complete=True,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cli.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for f in ('source','model','sae','output'):p.add_argument('--'+f,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--rank',type=int,default=2);p.add_argument('--steps',type=int,default=120);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 1<=a.rank<=8 or a.steps<1 or not 0<=a.anchors<=12:p.error('invalid settings')
    run(a)
if __name__=='__main__':main()
