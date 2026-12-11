"""v58: reconstruction-space stability on the frozen v55/v56 panels.
No new endpoint logit queries. Reconstruct actual states via donor replay;
inherit certified endpoint supports and verify the frozen center and hashes.
"""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_completion_v34_core import source,resolved_settings,sha,load_anchor
from mnsd_models_v251 import LM,Encoder,atomic
from mnsd_llama import LlamaLM,EleutherEncoder,HOOK
from mnsd_crossmodel_width import encode_state,compare_code
from mnsd_replication import state_hash,is_budget
from mnsd_adaptive_width import cross_all,allpair_upper
from mnsd_code_robust_width import (load_inputs,pair_arrays,corrected,eval_gain,lower_eps,
    FACTORS,BETAS,CAP,STEPS,SEED,helmert)
from mnsd_metric_certificate import critical_bracket,direct_matrix,check_lower,GUARD

PROTOCOL='v58-reconstruction-metric-width'
U=2.**-53

def stream_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def gamma(n):
    a=n*U
    if not 0<=a<.01:raise ValueError('invalid arithmetic length')
    return a/(1-a)

def active_delta(X,center,W):
    """Active affine score differences; centering bias cancels exactly.
    Per-coordinate error envelope for standard binary64 operations, including
    subtraction, dot products, and guarded evaluation of the envelope.
    """
    X,center,W=map(lambda v:np.asarray(v,dtype=np.float64),(X,center,W))
    if X.ndim!=2 or center.shape!=(X.shape[1],) or W.ndim!=2 or W.shape[1]!=X.shape[1] or not all(np.isfinite(a).all() for a in (X,center,W)):raise ValueError('bad active affine input')
    d=X-center;z=d@W.T;e=4*gamma(2*X.shape[1]+8)*(abs(d)@abs(W).T)+1e-300
    return z,e

def decoded_vectors(z,e,D):
    """D: physical decoder columns, shape (activation dim, active count).
    Return reconstructed relative vectors and componentwise error envelopes.
    This metric is invariant to inverse feature/decoder rescaling in exact arithmetic.
    """
    z,e,D=map(lambda a:np.asarray(a,dtype=np.float64),(z,e,D))
    if z.ndim!=2 or e.shape!=z.shape or D.ndim!=2 or D.shape[1]!=z.shape[1] or not all(np.isfinite(a).all() for a in (z,e,D)) or np.any(e<0):raise ValueError('invalid decoder geometry')
    g=4*gamma(2*z.shape[1]+8);v=z@D.T;err=(1+g)*(e@abs(D).T)+g*(abs(z)@abs(D).T)+1e-300
    if not np.isfinite(v).all() or not np.isfinite(err).all():raise ValueError('nonfinite reconstruction')
    return v,err

def cross_leak(z,e,D,cells,radius):
    """Direct distance, no near-cancelling Gram subtraction. Pairwise upper
    on ||D(s_i-s_j)||; componentwise error propagated through decoder.
    """
    if not np.isfinite(radius) or radius<=0:raise ValueError('invalid radius')
    v,err=decoded_vectors(z,e,D);s=np.asarray(cells,int);t=s^1
    i,j=np.broadcast_arrays(s[:,:,None],t[:,None,:]);n=len(v)
    if i.min()<0 or j.max()>=n or i.max()>=n or j.min()<0:raise ValueError('bad vertex index')
    ids,inv=np.unique((np.minimum(i,j)*n+np.maximum(i,j)).ravel(),return_inverse=True)
    out=np.empty(len(ids));nom=np.empty(len(ids));g=4*gamma(2*v.shape[1]+8)
    for a in range(0,len(ids),256):
        b=ids[a:a+256];p,q=b//n,b%n;delta=v[p]-v[q]
        # Subtraction relative error, norm accumulation and envelope arithmetic.
        dist=np.linalg.norm(delta,axis=1);pad=np.linalg.norm(err[p]+err[q],axis=1)
        nom[a:a+len(b)]=dist;out[a:a+len(b)]=(1+g)*(dist+pad)+1e-300
    if not np.isfinite(out).all():raise ValueError('nonfinite code distance')
    return out[inv].reshape(i.shape)/radius,nom[inv].reshape(i.shape)/radius,float(np.linalg.norm(err,axis=1).max())

def arrays(base,arm,rad,L0,physical):
    cross,B,native,_,n=pair_arrays(base,arm,rad,L0)
    z=np.asarray(physical['active_delta'],float);e=np.asarray(physical['active_error'],float);D=np.asarray(physical['decoder_columns'],float)
    if len(z)!=n or z.shape[1]!=len(physical['support']):raise ValueError('wrong active geometry')
    leak,nom,pad=cross_leak(z,e,D,arm['cells'],rad)
    # Independent conservative bound using old native-code envelopes times
    # decoder Frobenius norm (not itself scaling invariant). The direct
    # reconstruction bound is primary; old bound is diagnostic only.
    op_upper=(1+4*gamma(2*D.size+8))*np.linalg.norm(D)
    coarse=native*op_upper
    if np.any(nom>coarse+2*pad/rad+1e-12):raise ValueError('decoded distance contradicts historical bound')
    return cross,B,leak,nom,pad,float(op_upper),float(coarse.max())

def calculate(base,arm,rad,L0,physical,steps=STEPS):
    cross,B,leak,nom,pad,frob,coarse=arrays(base,arm,rad,L0,physical);hi=arm['rank4_upper_ratio'];out={}
    for alpha in FACTORS:
        def ev(beta):return eval_gain(cross,B,leak,alpha,beta)
        crit=critical_bracket(ev,CAP,steps);sweep={}
        for beta in BETAS:
            q=ev(beta);lo=lower_eps(cross,B,leak,alpha,beta,q)
            sweep[str(beta)]=dict(relative_lower=lo,raw_lower=lo*rad*L0,min_lower=q['min_lower'],min_upper=q['min_upper'],exact_rank4=bool(lo>0 and hi is not None and hi<=alpha))
        if abs(sweep['0.0']['relative_lower']-arm['bounds'][str(alpha)]['relative_lower'])>1e-8:raise ValueError('zero gain historical mismatch')
        out[str(alpha)]=dict(sweep=sweep,critical_beta=crit)
    # Exact power-of-two positive feature scaling is a diagnostic, not a new fit.
    z=np.asarray(physical['active_delta']);e=np.asarray(physical['active_error']);D=np.asarray(physical['decoder_columns']);scale=2.**np.linspace(-8,8,z.shape[1]).round()
    test,_,_=cross_leak(z*scale,e*scale,D/scale,arm['cells'],rad)
    err=float(np.max(abs(test-leak)))
    if err>1e-10*max(1.,float(leak.max())):raise ValueError('reparameterization check failed')
    return dict(factors=out,max_decoded_leak_over_radius=float(leak.max()),median_decoded_leak_over_radius=float(np.median(leak)),max_nominal_over_radius=float(nom.max()),max_endpoint_arithmetic_pad=pad,decoder_frobenius_upper=frob,coarse_decoded_leak_over_radius=coarse,scale_check_error=err,rank4_upper_ratio=hi)

def reconstruct(h,D,base,arm,cfg):
    c=np.asarray(base['center_coefficients'],float);M=np.asarray(base['mode_coefficient_directions'],float).T;center=(h+c@D).astype(np.float32).astype(float)
    if state_hash(center)!=base['center_hash']:raise ValueError('center hash mismatch')
    rows=base['panel']+arm['records'];X=[];Y=[];hashes=[];cost=np.linalg.norm(D,axis=1)
    for p in rows:
        coef=np.asarray(p['coefficients'],float);w=np.asarray(p['vector'],float);expected=np.array([c+base['radius']*(M@w),c-base['radius']*(M@w)])
        if not np.allclose(coef,expected,rtol=0,atol=1e-12):raise ValueError('coefficient mismatch')
        st=np.array([(h+a@D).astype(np.float32).astype(float) for a in coef]);hh=[state_hash(a) for a in st]
        if hh!=p['state_hashes'] or not is_budget(*coef,*st,h,cost,cfg['rho'],cfg['cap']):raise ValueError('endpoint hash or budget mismatch')
        X.extend(st);Y.extend(np.asarray(p['logits'])@helmert(16).T);hashes.extend(hh)
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate state')
    X=np.array(X);Y=np.array(Y);rad=base['radius'];L0=base['intrinsic'];Xn=(X-center)/rad;Yn=(Y-Y.mean(0))/(rad*L0)
    cross,B=cross_all(Xn,Yn,arm['cells']);cx,b0,*_=pair_arrays(base,arm,rad,L0)
    err=float(np.max(abs(B-b0)))
    if err>1e-8 or np.max(abs(cross-cx))>1e-8:raise ValueError('ambient geometry mismatch')
    V=D.T@M
    if not np.allclose(V.T@V,np.eye(4),atol=1e-8,rtol=0):raise ValueError('lift mismatch')
    full,hi,Z=allpair_upper(Xn,Yn,V)
    if hi is None or arm['rank4_upper_ratio'] is None or abs(hi-arm['rank4_upper_ratio'])>1e-7 or abs(full-arm['intrinsic_ratio'])>1e-7:raise ValueError('ambient upper mismatch')
    return X,center,err

def audit_anchor(lm,enc,r,old,base,arm,cfg,wmax,bmax,family):
    h,D=load_anchor(lm,r,cfg['replay_tol']);X,center,err=reconstruct(h,D,base,arm,dict(cfg,cap=r['panel']['cap']))
    ref=encode_state(enc,center,wmax,bmax);S=np.sort(ref[2]);expected=np.sort(np.asarray(old['center_support'],int))
    if state_hash(center)!=old['center_hash'] or not np.array_equal(S,expected) or compare_code(ref,ref,cfg) is None:raise ValueError('center support mismatch')
    ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy()
    if family=='llama':dec=enc.Wd[ii].detach().cpu().double().numpy().T
    else:dec=enc.Wd[:,ii].detach().cpu().double().numpy()
    # Endpoint supports are inherited from v53/55/56 at these exact hashes.
    # No full SAE endpoint re-encoding is claimed. Direct affine computation
    # avoids subtraction of two large, independently rounded preactivations.
    z,e=active_delta(X,center,W);refs=np.array([b for p in base['panel']+arm['records'] for b in p['ref_bounds']])
    if np.any(np.linalg.norm(z,axis=1)-np.linalg.norm(e,axis=1)>refs+1e-12):raise ValueError('active differences contradict previous code bounds')
    if np.any(ref[0][S]+z-e-ref[1]<=0):raise ValueError('active positivity mismatch')
    return dict(support=S.tolist(),active_delta=z.tolist(),active_error=e.tolist(),decoder_columns=dec.tolist(),ambient_B_error=err,center_hash=base['center_hash'],endpoints=len(X),max_active_score_delta=float(np.linalg.norm(z,axis=1).max()),max_active_arithmetic_pad=float(np.linalg.norm(e,axis=1).max()))

def run(a):
    d,bases,policy=load_inputs(a.refinement,a.mesh);s=d['settings'];family=s['family'];src=source(a.source);q=source(a.qwen_source);cfg=resolved_settings(q,a.qwen_source,a.discovery);old=source(a.previous)
    if family not in ('llama','qwen') or s['source_sha256']!=sha(a.source) or s['qwen_source_sha256']!=sha(a.qwen_source):raise ValueError('historical source linkage')
    ms=source(a.mesh)['settings'] if a.mesh else s
    if ms['previous_sha256']!=sha(a.previous) or old['settings']['protocol']!='v50-crossmodel-finite-width' or old['settings']['family']!=family or old['settings']['source_sha256']!=sha(a.source):raise ValueError('v50 linkage mismatch')
    scfg=cfg if family=='qwen' else src['settings'];saecfg=Path(a.sae)/('config.json' if family=='qwen' else HOOK+'/cfg.json')
    for k in ('seed','layer','rho','q','code_tol','replay_tol','donors','cap_factor'):
        if scfg.get(k)!=cfg.get(k):raise ValueError('protocol mismatch '+k)
    if sha(Path(a.model)/'config.json')!=scfg['model_config_sha256'] or sha(saecfg)!=scfg['sae_config_sha256']:raise ValueError('checkpoint config mismatch')
    weightpath=Path(a.sae)/(f"layer{cfg['layer']}.sae.pt" if family=='qwen' else HOOK+'/sae.safetensors');weightsha=stream_sha(weightpath)
    if family=='llama' and weightsha!=scfg['sae_sha256']:raise ValueError('SAE hash mismatch')
    settings=dict(protocol=PROTOCOL,seed=SEED,family=family,policy=policy,refinement_sha256=sha(a.refinement),mesh_sha256=sha(a.mesh) if a.mesh else None,source_sha256=sha(a.source),previous_sha256=sha(a.previous),sae_weight_sha256=weightsha,model=a.model,sae=a.sae,device=a.device,threads=a.threads,steps=a.steps,torch=str(torch.__version__),metric='decoded_activation_l2',support='inherited_hash_matched',cap=CAP,factors=list(FACTORS),betas=list(BETAS))
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer'])
    if family=='llama':
        enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
    else:
        lm=LM(la);enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max())
    by={r['index']:r for r in src['anchors']};ov={r['index']:r for r in old['anchors']};done={r['index'] for r in data['anchors']}
    for r in d['anchors'][:a.anchors] if a.anchors else d['anchors']:
        idx=r['index']
        if idx in done:continue
        start=lm.calls;rec=dict(index=idx,status=r['status'])
        if r['status']=='ok':
            base=bases[idx];arm=r['arms'][policy];physical=audit_anchor(lm,enc,by[idx],ov[idx],base,arm,cfg,wmax,bmax,family);rec.update(physical=physical,radius=r['radius'],intrinsic=r['intrinsic'],**calculate(base,arm,r['radius'],r['intrinsic'],physical,a.steps))
        rec['forwards']=lm.calls-start;data['anchors'].append(rec);data['complete']=len(data['anchors'])==len(d['anchors']);atomic(out,data)
        print('anchor',idx,rec['status'],'decoded leak/r',rec.get('max_decoded_leak_over_radius'),[(k,v['critical_beta']['certified_positive_through'],v['critical_beta']['criterion_nonpositive_at']) for k,v in rec.get('factors',{}).items()],flush=True)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','qwen-source','previous','refinement','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--mesh');p.add_argument('--discovery');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--threads',type=int,default=8);p.add_argument('--device',default='cuda');a=p.parse_args()
    if not 0<=a.anchors<=4 or not 1<=a.steps<=30 or a.threads<1:p.error('bad settings')
    run(a)
if __name__=='__main__':main()
