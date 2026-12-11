"""V38: decompose existing donor-hull witnesses along frozen semantic readouts.
Retrospective causal contrasts, not an identification proof. No feature fitting.
"""
import argparse, itertools, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_completion_v34_core import source, resolved_settings, sha, CONFIG_KEYS, load_anchor
from mnsd_completion_prospective import frozen
from mnsd_replication import state_hash, is_budget
from mnsd_topk import support
from mnsd_verify_fibers import code_check

METHODS=('gradient','conditional')
SCALES=(1.,.75,.5,.25,.125,.0625)
SIGNS=((1,1),(1,-1),(-1,1),(-1,-1))

def nullcols(A):
    A=np.asarray(A,float); _,s,V=np.linalg.svd(A,full_matrices=True)
    rank=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    return V[rank:].T

def semantic_axes(U,axis):
    a=np.asarray(axis,float); U=np.asarray(U,float)
    if a.shape!=(2,) or np.linalg.norm(a)<1e-12 or not np.isfinite(a).all():raise ValueError('invalid semantic readout')
    a=a/np.linalg.norm(a)
    return a@U, np.array([-a[1],a[0]])@U

def decompose(D,W,x,y,u,v,rho,cap):
    """Minimum activation-norm role component in common coefficient face.
    Other coordinate held fixed, active encoder rows held fixed. Remainder
    preserves role coordinate. Both components sum to original difference.
    """
    D,W,x,y,u,v=map(lambda a:np.asarray(a,float),(D,W,x,y,u,v)); m=(x+y)/2; delta=x-y
    J=np.flatnonzero(m>1e-10); cost=np.linalg.norm(D,axis=1)
    if not len(J):return None
    R=D[J]; rows=[W@R.T,(v@R.T)[None,:]]
    # At an active mass/cost boundary, both directions must be tangent.
    if rho-m.sum()<=1e-8:rows.append(np.ones((1,len(J))))
    if cap-cost@m<=1e-8*max(1.,cap):rows.append(cost[J][None,:])
    A=np.vstack(rows); norms=np.linalg.norm(A,axis=1); A=A[norms>1e-14]/norms[norms>1e-14,None]
    N=nullcols(A)
    if not N.shape[1]:return None
    L,s,V=np.linalg.svd(R.T@N,full_matrices=False); keep=s>max(1e-12,1e-10*s[0])
    if not keep.any():return None
    Q=L[:,keep]; lift=(N@V[keep].T)/s[keep]; q=Q.T@u; target=float(u@(delta@D)); denom=float(q@q)
    if denom<=1e-12 or abs(target)<=1e-5:return None
    p=np.zeros_like(m);p[J]=lift@(q*target/denom); rem=delta-p
    if max(abs(float(v@(p@D))),abs(float(u@(rem@D))),float(np.max(np.abs(W@(p@D)),initial=0)))>1e-7:return None
    return dict(mid=m,p=p,r=rem,role_dose=target,reachable_role_norm=float(np.sqrt(denom)),face_dimension=int(len(J)),tangent_dimension=int(keep.sum()))

def corners(dec,scale):
    return [dec['mid']+scale*(i*dec['p']+j*dec['r'])/2 for i,j in SIGNS]

def contrasts(m):
    a,b,c,d=map(float,m);return dict(role_at_background_plus=a-c,role_at_background_minus=b-d,role_main=(a-c+b-d)/2,remainder_main=(a-b+c-d)/2,interaction=(a-c)-(b-d),diagonal_gap=a-d)

def verify(enc,h,D,coef,S,u,v,cfg,cap,wmax,bmax):
    states=[(h+x@D).astype(np.float32).astype(float) for x in coef];cost=np.linalg.norm(D,axis=1)
    if not all(is_budget(x,x,z,z,h,cost,cfg['rho'],cap) for x,z in zip(coef,states)):return None,'budget'
    if any(not np.array_equal(np.sort(support(enc.encode(z),enc.k)),np.sort(S)) for z in states):return None,'support'
    bounds=[]
    for i,j in itertools.combinations(range(4),2):
        c,_=code_check(enc,states[i],states[j],[cfg['q']],wmax,bmax);eps=c['code_l2_upper']
        if not(c['same_support'] and c['robust_support'] and eps is not None and eps<=cfg['code_tol'] and c['quantized_equal'][str(cfg['q'])]):return None,'code'
        bounds.append(eps)
    a,b,c,d=states;role=np.array([u@(a-c),u@(b-d)]);other=np.array([v@(a-c),v@(b-d)]);leak=np.array([u@(a-b),u@(c-d)])
    if max(np.abs(other).max(),np.abs(leak).max())>cfg['code_tol'] or min(abs(role))<=1e-5 or role[0]*role[1]<=0:return None,'coordinate'
    return dict(states=states,max_code_upper=max(bounds),role_doses=role.tolist(),other_leak=other.tolist(),role_leak=leak.tolist(),role_norms=[float(np.linalg.norm(a-c)),float(np.linalg.norm(b-d))],remainder_norms=[float(np.linalg.norm(a-b)),float(np.linalg.norm(c-d))]),'ok'

def run(a):
    src=source(a.source);cfg=resolved_settings(src,a.source,a.discovery);fit,U=frozen(a.fitted,a.source,cfg);prev=source(a.prospective);sem=source(a.semantic)
    for k,p in zip(CONFIG_KEYS,(a.model,a.sae)):
        if sha(Path(p)/'config.json')!=cfg[k]:raise ValueError('checkpoint config mismatch '+k)
    for k,p in [('source',a.source),('fitted',a.fitted),('prospective',a.prospective)]:
        if sem['settings'].get(k+'_sha256')!=sha(p):raise ValueError('semantic provenance mismatch '+k)
    if prev['settings'].get('source_sha256')!=sha(a.source) or prev['settings'].get('fitted_sha256')!=sha(a.fitted) or prev['bases']!=fit['bases']:raise ValueError('prospective provenance mismatch')
    # Axes use original-structure train/validation only, never semantic test predictions.
    axes={k:semantic_axes(U[k],sem['results']['train_original_test_new']['targets']['recipient_first'][k]['coordinate_readout']) for k in METHODS}
    settings=dict(seed=67,protocol='v38-fixed-witness-factorial',source_sha256=sha(a.source),fitted_sha256=sha(a.fitted),prospective_sha256=sha(a.prospective),semantic_sha256=sha(a.semantic),scales=list(SCALES),anchors=a.anchors,model=a.model,sae=a.sae,device=a.device)
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    eligible=[]
    for r in prev['anchors']:
        if r['status']!='ok':continue
        w=r['best'].get('base:0')
        if w and w['confirmed'] and w['confirmed_clearance']>=cfg['tau']:eligible.append(r)
    if a.anchors:eligible=eligible[:a.anchors]
    for r in eligible:
        if any(z['index']==r['index'] for z in data['anchors']):continue
        before=lm.calls;h,D=load_anchor(lm,r,cfg['replay_tol']);w=r['best']['base:0'];x,y=np.asarray(w['x']),np.asarray(w['y']);cap=r['panel']['cap'];t,ab=r['text'],r['tokens'];role_sign=1-2*r['entity'][3]
        ends=[lm.run(t,ab,h+z@D) for z in (x,y)]
        if [state_hash(z[0]) for z in ends]!=w['state_hashes'] or max(abs(z[1]-f) for z,f in zip(ends,w['confirmed_margins']))>cfg['replay_tol']:raise RuntimeError('witness replay mismatch')
        S=support(enc.encode(h+(x+y)/2@D),enc.k);W=enc.W[torch.as_tensor(S.copy(),device=enc.device)].cpu().numpy();dec={k:decompose(D,W,x,y,*axes[k],cfg['rho'],cap) for k in METHODS}
        rec=dict(index=r['index'],text=t,original_margins=w['confirmed_margins'],role_sign=role_sign,attempts=[],methods={})
        if any(v is None for v in dec.values()):rec['status']='degenerate_face'
        else:
            rec['geometry']={k:{j:v for j,v in d.items() if j not in ('mid','p','r')} for k,d in dec.items()}
            for scale in SCALES:
                pre={k:verify(enc,h,D,corners(dec[k],scale),S,*axes[k],cfg,cap,wmax,bmax) for k in METHODS};rec['attempts'].append(dict(scale=scale,status={k:v[1] for k,v in pre.items()}))
                if not all(v[0] is not None for v in pre.values()):continue
                # Common scale chosen from geometry and numerical verification only.
                for k,(info,_) in pre.items():
                    states=info.pop('states'); runs=[lm.run(t,ab,s) for s in states]; repeat=[lm.run(t,ab,s) for s in states[::-1]][::-1]
                    if any(not np.array_equal(z[0],s) or not np.array_equal(q[0],s) or abs(z[1]-q[1])>cfg['replay_tol'] for z,q,s in zip(runs,repeat,states)):raise RuntimeError('factorial replay mismatch')
                    m=[z[1] for z in runs];ct=contrasts(m);dose=float(np.mean(info['role_doses']));rec['methods'][k]=dict(info,margins=m,contrasts=ct,role_alignment=bool(role_sign*ct['role_main']*dose>0),state_hashes=[state_hash(s) for s in states],coefficients=[c.tolist() for c in corners(dec[k],scale)],top=[z[3] for z in runs])
                rec.update(status='ok',scale=scale);break
            else:rec['status']='no_common_verified_scale'
        rec['forwards']=lm.calls-before;data['anchors'].append(rec);atomic(out,data);print('anchor',r['index'],rec['status'],rec.get('scale'),flush=True)
    data.update(complete=True,selected_indices=[r['index'] for r in eligible],peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','fitted','prospective','semantic','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0:p.error('anchors must be nonnegative')
    run(a)
if __name__=='__main__':main()
