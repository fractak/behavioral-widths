#!/usr/bin/env python3
"""v65: read-only donor/SAE replay and full physical distance audit of v63.
Uses v64's independently checked arithmetic only after checking its input envelopes.
Optional endpoint logit replay; no new intervention directions or gradients.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, gc, hashlib, json, math, fcntl
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
import torch
import mnsd_batch63 as batch
import mnsd_review64 as ar
from mnsd_models_v251 import LM, Encoder
from mnsd_llama import LlamaLM, EleutherEncoder
from mnsd_replication import state_hash, is_budget
from mnsd_crossmodel_width import encode_state, compare_code
from mnsd_finite_modes import fixed_logits

SCOPE='FP32 recorded outputs; replayed donor states, inherited model hooks and SAE scorer, full endpoint support/bin checks, bounded physical distances and finite-coordinate nonexpansiveness; standard IEEE arithmetic assumptions'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def squared_interval(X):
    # Direct cdist, not a cancellation-prone Gram identity. Each squared
    # difference has 3 elementary operations (subtraction, square, sum).
    # Standard binary64 nearest arithmetic, no overflow/FTZ; generous gamma.
    X=ar.finite(X);n=X.shape[1];g=8*(n+4)*ar.EPS
    require(X.ndim==2 and g<.01,'distance shape')
    d=cdist(X,X,'sqeuclidean');require(np.isfinite(d).all(),'distance overflow')
    p=16*(n+4)*ar.TINY
    lo=np.maximum(0,ar.down(ar.down(d-p)/ar.up(1+g)))
    hi=ar.up(ar.up(d+p)/ar.down(1-g))
    # Enclose both evaluation orders, exact zero diagonal.
    lo=np.minimum(lo,lo.T);hi=np.maximum(hi,hi.T)
    np.fill_diagonal(lo,0);np.fill_diagonal(hi,0)
    return lo,hi

def B_upper(Hhi,cells,rad):
    s=np.asarray(cells,int);t=s^1
    hi=ar.up(ar.up(Hhi[s[:,:,None],s[:,None,:]]+Hhi[t[:,:,None],t[:,None,:]])*.5)
    return ar.up(hi/ar.down(rad*rad))

def affine_enclosure(X,center,W):
    # Direct active-score difference dot products. Bias and centering cancel.
    # Enclose subtraction and dot roundoff separately, under standard IEEE
    # arithmetic for BLAS (no reduced precision or overflow/FTZ).
    X,center,W=map(ar.finite,(X,center,W));d=X-center
    g=2*(X.shape[1]+4)*ar.EPS;require(g<.01,'dot too wide')
    ed=np.maximum(ar.up(d)-d,d-ar.down(d));A=np.abs(W).T
    absprod=ar.up(ar.up(np.abs(d)@A+16*X.shape[1]*ar.TINY)/ar.down(1-g))
    subprod=ar.up(ar.up(ed@A+16*X.shape[1]*ar.TINY)/ar.down(1-g))
    z=d@W.T;e=ar.up(ar.up(ar.up(g*absprod)+subprod)+16*X.shape[1]*ar.TINY)
    return z,e

def contained(z,e,stored_z,stored_e):
    return bool(np.all(ar.down(z-e)>=ar.up(stored_z-stored_e)) and np.all(ar.up(z+e)<=ar.down(stored_z+stored_e)))

def projection_check(Hlo,logits,Z,rad,L0):
    # No assumption about a global orthonormal matrix is needed: on a finite
    # domain all pair inequalities suffice. Contract saved coordinates by a
    # rigorously bounded scalar if they slightly exceed ambient distances.
    i,j=np.triu_indices(len(Z),1);_,zh=squared_interval(Z)
    if np.any(Hlo[i,j]<=0):return dict(pass_all=False,reason='zero ambient lower distance',contraction=None)
    ratio=ar.up(ar.up(zh[i,j]*ar.up(rad*rad))/Hlo[i,j]);s=float(max(1.,ar.up(np.sqrt(ratio.max(initial=0.)))))
    slope=ar.upper_check(logits,Z,rad,L0,float(ar.down(2./s)))
    return dict(pass_all=slope['pass_all'],contraction=s,failed_pairs=slope['failed_pairs'],ratio_upper=None if slope['ratio_upper'] is None else float(ar.up(ar.up(slope['ratio_upper'])*s)))

def replay_donors(lm,r,tol):
    ab=r['candidate_tokens'];h,m,_,top=lm.run(r['text'],ab);h=h.astype(float)
    require(abs(m-r['clean_margin'])<=tol and top==r['clean_top'],'clean model replay mismatch')
    D=[];err=0.
    for p in r['donors']:
        v,m,_,top=lm.run(p['text'],ab);err=max(err,abs(m-p['margin']))
        require(abs(m-p['margin'])<=tol,'donor margin mismatch')
        if 'top_token' in p:require(top==p['top_token'],'donor top mismatch')
        D.append(v.astype(float)-h)
    require(len(D)==128,'donor count');return h,np.asarray(D),err

def states(rows,h,D,cost,cfg,cap):
    X=[];logits=[];hashes=[]
    for p in rows:
        co=ar.finite(p['coefficients']);require(co.shape==(2,len(D)),'coefficient shape')
        x=np.asarray([(h+a@D).astype(np.float32).astype(float) for a in co]);hh=[state_hash(v) for v in x]
        require(hh==p['state_hashes'],'endpoint hash mismatch')
        require(is_budget(*co,*x,h,cost,cfg['rho'],cap),'budget mismatch')
        require(p['repeat_error']==0,'historical replay mismatch')
        X.extend(x);logits.extend(p['logits']);hashes.extend(hh)
    require(len(set(hashes))==len(hashes),'duplicate panel hashes')
    return ar.finite(X),ar.finite(logits),hashes

def verify_geometry(lm,enc,r,h,D,cfg,wmax,bmax,family,audit,pad,replay_logits=False):
    cost=np.linalg.norm(D,axis=1);cap=r['cap'];center=(h+np.asarray(r['center_coefficients'])@D).astype(np.float32).astype(float)
    require(state_hash(center)==r['center_hash'],'center hash mismatch')
    ref=encode_state(enc,center,wmax,bmax);S=np.sort(ref[2]);require(np.array_equal(S,np.sort(r['center_support'])) and compare_code(ref,ref,cfg) is not None,'center code mismatch')
    ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy()
    DE=(enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy())
    X0,Y0,H0=states(r['reference'],h,D,cost,cfg,cap);require(np.array_equal(X0,np.asarray(r['reference_X'])),'reference state mismatch')
    allsets={d:states(r['panels'][d]['panel'],h,D,cost,cfg,cap) for d in ('4','5')}
    lookup={};codefail=0;maxref=0.;logit_error=0.
    # Recompute every distinct reference/mesh endpoint's full SAE scores.
    # Reuses the existing scorer and guarded exact-rational bin test.
    for X,Y,HH in [ (X0,Y0,H0),*allsets.values() ]:
        for x,y,k in zip(X,Y,HH):
            if k in lookup:
                require(np.array_equal(lookup[k][0],x) and np.array_equal(lookup[k][1],y),'duplicate replay mismatch');continue
            u=compare_code(encode_state(enc,x,wmax,bmax),ref,cfg)
            if u is None or u>cfg['code_tol']/2:codefail+=1
            else:maxref=max(maxref,u)
            if replay_logits:
                yy=fixed_logits(lm,r['text'],r['tokens'],x);logit_error=max(logit_error,float(np.max(abs(yy-y))))
            lookup[k]=(x,y)
    out=dict(code_failures=codefail,max_ref_bound=maxref,distinct_SAE_checks=len(lookup),endpoint_logit_replay=bool(replay_logits),max_logit_replay_error=logit_error if replay_logits else None,panels={})
    uh=r['union']['hashes'];require(len(uh)==len(set(uh)) and set(uh)==set(allsets['4'][2]+allsets['5'][2]),'union membership')
    X=np.stack([lookup[k][0] for k in uh]);Y=np.stack([lookup[k][1] for k in uh]);Hlo,Hhi=squared_interval(X);ix={k:i for i,k in enumerate(uh)}
    # Reuse one all-pair physical distance matrix for both panels.
    for d,(xx,yy,hh) in allsets.items():
        p=r['panels'][d];rad=p['radius'];inds=[ix[k] for k in hh];hl=Hlo[np.ix_(inds,inds)];hh2=Hhi[np.ix_(inds,inds)]
        b=B_upper(hh2,p['plan']['cells'],rad);stored=ar.finite(p['B']);require(b.shape==stored.shape,'B shape')
        envelope=bool(np.all(b<=ar.down(stored+pad)))
        require(np.array_equal(DE,ar.finite(p['decoder_columns'])),'decoder columns mismatch')
        z,e=affine_enclosure(xx,center,W);sz=ar.finite(p['physical']['active_delta']);se=ar.finite(p['physical']['active_error']);active=contained(z,e,sz,se)
        out['panels'][d]=dict(B_enclosed=envelope,B_max_required_pad=float(max(0.,np.max(ar.up(b-stored)))),active_enclosed=active,active_max_center_difference=float(np.max(abs(z-sz))),active_max_new_error=float(e.max()),projection=projection_check(hl,yy,ar.finite(p['projected_coordinates']),rad,r['L0']))
    out['union_projection']=projection_check(Hlo,Y,ar.finite(r['union']['projected_coordinates']),r['panels']['5']['radius'],r['L0'])
    # Exact-integer audit inputs verified; the topology remains the v63
    # independently recomputed frozen stellar-split plan from batch.verify.
    eligible=codefail==0 and (not replay_logits or logit_error==0) and all(v['B_enclosed'] and v['active_enclosed'] for v in out['panels'].values())
    out['arithmetic_inputs_verified']=bool(eligible)
    out['gains']={}
    for b in ('0.0','500.0','1000.0'):
        old=eligible and audit['panel4']['gains'][b]['q_int']>0 and out['panels']['4']['projection']['pass_all'];new=eligible and audit['panel5']['gains'][b]['q_int']>0
        out['gains'][b]=dict(old_exact4=bool(old),rank4_excluded=bool(new),union_exact5=bool(new and out['union_projection']['pass_all']),strict_increase=bool(old and new and out['union_projection']['pass_all']),direct={e:dict(rank4_excluded=bool(eligible and v['excluded']),union_exact5=bool(eligible and v['excluded'] and out['union_projection']['pass_all'])) for e,v in audit['panel5']['gains'][b]['direct'].items()})
    # Lightweight geometry cache local to server, not intended for upload.
    z,e=affine_enclosure(X,center,W)
    arrays=dict(X=X.astype(np.float32),logits=Y,hashes=np.asarray(uh),active_delta=z,active_error=e,decoder_columns=DE,H_lower=Hlo,H_upper=Hhi)
    return out,arrays

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--arithmetic',default='runs/v64_arithmetic_audit.json');p.add_argument('--output-dir',default='runs/v65_physical_67');p.add_argument('--family',choices=batch.FAMILIES);p.add_argument('--limit',type=int,default=0);p.add_argument('--replay-logits',action='store_true');p.add_argument('--no-cache',action='store_true');a=p.parse_args()
    root=Path(a.root);dest=Path(a.output_dir);dest.mkdir(parents=True,exist_ok=True);m=batch.load(root/'manifest.json');batch.validate_manifest(m);au=batch.load(a.arithmetic)
    require(m['code_hashes']==batch.code_hashes(),'frozen source changed');require(au['settings']['manifest_sha256']==m['manifest_sha256'] and len(au['rows'])==64,'arithmetic manifest/incomplete')
    require(au['settings']['script_sha256']==hashlib.sha256(Path(ar.__file__).read_bytes()).hexdigest(),'arithmetic source hash mismatch')
    pad=float(au['settings']['B_pad']);require(math.isfinite(pad) and pad>=0,'invalid arithmetic pad')
    cfg=dict(manifest_sha256=m['manifest_sha256'],arithmetic_sha256=hashlib.sha256(Path(a.arithmetic).read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope=SCOPE,replay_logits=a.replay_logits,cache=not a.no_cache)
    out=dest/'summary.json';count=0
    with (dest/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=batch.load(out) if out.exists() else dict(settings=cfg,rows={});require(data['settings']==cfg,'audit settings changed')
        for family in batch.FAMILIES:
            if a.family and family!=a.family:continue
            todo=[s for s in m['specs'] if f'{family}/{s["index"]:03d}' not in data['rows']]
            if not todo:continue
            ident=m['identities'][family];mo,sa=ident['model'],ident['sae'];require(batch.identity(mo,sa,family)==ident,'model/SAE fingerprint mismatch')
            import scipy,transformers
            require(m['versions']==dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__),'software version mismatch')
            torch.manual_seed(67);torch.set_num_threads(m['threads']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            la=SimpleNamespace(model=mo,device=m['device'],dtype='fp32',layer=23)
            if family=='llama':enc=EleutherEncoder(sa,m['threads']);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
            else:enc=Encoder(sa,23,m['device']);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max());lm=LM(la)
            try:
                for s in todo:
                    key=f'{family}/{s["index"]:03d}';path=batch.record_path(root,family,s['index']);r=batch.read_record(path,m,family,s,reverify=True);v=au['rows'][key];require(batch.digest(r)==v['record_sha256'] and r['status']==v['status'],'v64 input linkage')
                    row=dict(index=s['index'],task=s['task'],status=r['status'],record_sha256=v['record_sha256'])
                    if r['status']=='ok':
                        h,D,err=replay_donors(lm,r,m['cfg']['replay_tol']);res,arrays=verify_geometry(lm,enc,r,h,D,m['cfg'],wmax,bmax,family,v,pad,a.replay_logits);row.update(res,donor_max_margin_error=err)
                        if not a.no_cache:
                            pth=dest/(key+'.npz');pth.parent.mkdir(parents=True,exist_ok=True);tmp=pth.with_suffix('.tmp.npz');np.savez(tmp,**arrays);tmp.replace(pth);row['geometry_sha256']=hashlib.sha256(pth.read_bytes()).hexdigest();del arrays
                    data['rows'][key]=row;batch.atomic(out,data);count+=1;print(key,row['status'],row.get('arithmetic_inputs_verified'),row.get('gains'),flush=True)
                    if a.limit and count>=a.limit:return
            finally:
                del lm,enc;gc.collect();torch.cuda.empty_cache()
        ok=[r for r in data['rows'].values() if r['status']=='ok'];print('records',len(data['rows']),'completed',len(ok),'input checks',sum(r['arithmetic_inputs_verified'] for r in ok),flush=True)
        for b in ('0.0','500.0','1000.0'):print('beta',b,'strict',sum(r['gains'][b]['strict_increase'] for r in ok),'/',len(ok),flush=True)
if __name__=='__main__':main()
