"""v46: all-endpoint Lipschitz lower/upper bounds, conditional on v44 replay.
Reconstruct historical states by hash; do not rerun endpoint logits or SAE.
"""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_finite_completion import load,sha,helmert,validate_panel,stable_requirements,ENDPOINT_ERRORS,LIPSCHITZ

RANKS=(1,2,3,4,5,6,9,13,15)
GUARD=1e-9 # numerical guard, not interval certification

def simplex(v):
    u=np.sort(v)[::-1]; t=(np.cumsum(u)-1)/np.arange(1,len(v)+1)
    j=np.flatnonzero(u>t)[-1]
    return np.maximum(v-t[j],0.)

def frame(D,w,k):
    C=(D*w)@D.T; s,V=np.linalg.eigh(C); top=V[:,-min(k,len(s)):]
    den=float(s[-min(k,len(s)):].sum()); grad=np.sum((top.T@D)**2,axis=0)
    return den,grad

def frame_lower(D,a,k,opp,steps=24):
    """For any nonnegative weights, a valid Ky Fan ratio lower bound.
    Search weights only to improve a bound; no optimizer status is a proof.
    """
    if k<=0:raise ValueError('rank must be positive')
    if not np.any(a):return dict(lower=0.,weights=[],numerator=0.,denominator=0.)
    b=a*a; best=0.; n=len(a)
    w0=np.ones(n)/n; w1=np.zeros(n); w1[opp]=1/len(opp)
    w2=b/b.sum(); candidates=[w0,w1,w2]
    # Prefix opposing-pair bounds, as well as all-pair candidate weights.
    order=opp[np.argsort(-a[opp],kind='stable')]
    for j in range(1,len(order)+1):
        w=np.zeros(n);w[order[:j]]=1/j;candidates.append(w)
    wbest=w0
    for w in candidates:
        den,_=frame(D,w,k);r=float(w@b)/max(den,1e-300)
        if r>best*best:best=np.sqrt(r);wbest=w
    w=wbest.copy()
    for i in range(steps):
        den,der=frame(D,w,k); ratio=float(w@b)/max(den,1e-300)
        if ratio>best*best:best=np.sqrt(max(0.,ratio));wbest=w.copy()
        g=b-ratio*der; scale=max(np.linalg.norm(g),1e-30)
        w=simplex(w+(.5/np.sqrt(i+1))*g/scale)
    den,_=frame(D,w,k);ratio=float(w@b)/max(den,1e-300)
    if ratio>best*best:wbest=w.copy();best=np.sqrt(max(0.,ratio))
    den,_=frame(D,wbest,k)
    return dict(lower=max(0.,best-GUARD),weights=[[int(j),float(wbest[j])] for j in np.flatnonzero(wbest)],numerator=float(wbest@b),denominator=den)

def mst_length(W):
    # Dense zero edges must not disappear in scipy's sparse representation.
    # Prim directly includes zero edges and gives exact combinatorial MST.
    n=len(W); used=np.zeros(n,bool); used[0]=True; costs=W[0].copy(); total=0.
    for _ in range(n-1):
        j=int(np.argmin(np.where(used,np.inf,costs)));total+=costs[j];used[j]=True;costs=np.minimum(costs,W[j])
    return float(total)

def projected_lipschitz(X,Y,U):
    i,j=np.triu_indices(len(X),1); d=np.linalg.norm((X[i]-X[j])@U,axis=1); y=np.linalg.norm(Y[i]-Y[j],axis=1)
    if np.any((d<=1e-14)&(y>0)):return None
    return float(np.max(np.divide(y,d,out=np.zeros_like(y),where=d>1e-14),initial=0))

def analyze(X,Y,opposite,old_slopes,old_errors,seed=67):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)<2 or not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('bad endpoint data')
    # All endpoint differences lie in the span of centered X. Keep the entire
    # reduced QR basis (including any numerical zero directions), not a rank cutoff.
    X=X-X.mean(0); Q,_=np.linalg.qr(X.T,mode='reduced'); Z=X@Q
    i,j=np.triu_indices(len(X),1); dx=X[i]-X[j]; dz=Z[i]-Z[j]; d=np.linalg.norm(dx,axis=1); dy=np.linalg.norm(Y[i]-Y[j],axis=1)
    if np.any(d<=1e-12):raise ValueError('duplicate or near-duplicate states; handle separately')
    if np.max(abs(np.linalg.norm(dz,axis=1)-d))>1e-10:raise ValueError('geometry loss')
    D=(dz/d[:,None]).T
    opp=np.array([np.flatnonzero((i==a)&(j==b))[0] for a,b in opposite]);old_slopes=np.asarray(old_slopes);old_errors=np.asarray(old_errors)
    if not np.allclose(dy[opp]/d[opp],old_slopes,atol=1e-9,rtol=1e-9):raise ValueError('opposing slopes mismatch')
    # Candidate nested orthonormal bases: endpoint PCA and output-aware
    # least squares; rank-specific random candidates for a feasible upper bound.
    _,_,V=np.linalg.svd(Z,full_matrices=True); bases=[V.T]
    # Ridge-free pseudoinverse truncated at 1e-8 relative: avoids fitting rounding noise.
    B=np.linalg.pinv(Z,rcond=1e-8)@(Y-Y.mean(0));U,_,_=np.linalg.svd(B,full_matrices=True);bases.append(U)
    rng=np.random.default_rng(seed)
    for _ in range(32):bases.append(np.linalg.qr(rng.normal(size=(Z.shape[1],Z.shape[1])))[0])
    W=np.zeros((len(Y),len(Y)));W[i,j]=W[j,i]=dy;diam=float(d.max());center=Y.mean(0);rad=float(np.max(np.linalg.norm(Y-center,axis=1)))
    result={}
    for eps in ENDPOINT_ERRORS:
        a=np.maximum(0.,dy-2*eps)/d; old_a=np.maximum(0.,dy[opp]-2*eps)/d[opp]
        # Rank-one scalar projections put endpoints in a line. Consecutive
        # output jumps total at least the MST weight, and input range <= diameter.
        mst=max(0.,mst_length(np.maximum(0.,W-2*eps))/diam-GUARD)
        # Construct approximate outputs by shrinking toward centroid. Each is
        # within eps; Kirszbraun extends the finite Lipschitz mapping exactly.
        shrink=max(0.,1-eps/rad) if rad else 0.; Yhat=center+shrink*(Y-center)
        by={}; prev=float('inf')
        for k in RANKS:
            if k>Z.shape[1]:continue
            old=stable_requirements(old_a,old_errors,k)
            fr=frame_lower(D,a,k,opp)
            lo=max(float(old or 0.),float(a.max()),fr['lower'],mst if k==1 else 0.)
            candidates=[projected_lipschitz(Z,Yhat,V[:,:k]) for V in bases]
            finite=[(v,n) for n,v in enumerate(candidates) if v is not None];best=min(finite) if finite else (None,None)
            # All endpoints can be interpolated by identity on their affine span.
            hi=best[0]; hi=None if hi is None else hi+GUARD
            if hi is not None and lo>hi+1e-7:raise RuntimeError('lower exceeds constructive upper')
            by[str(k)]=dict(lower=lo,upper=hi,upper_basis=best[1],upper_coordinates=None if best[1] is None else (Z@bases[best[1]][:,:k]).tolist(),old_lower=old,frame=fr)
        # Enforce valid monotonic lower via suffix maximum; upper via prefix minimum
        running=0.
        for k in reversed(list(by)):
            running=max(running,by[k]['lower']);by[k]['lower']=running
        running=float('inf')
        for k in by:
            if by[k]['upper'] is not None:running=min(running,by[k]['upper'])
            if np.isfinite(running):by[k]['upper_monotone']=running
        result[str(eps)]=dict(rank_one_mst_lower=mst,full_space_pair_lower=float(a.max()),rank_bounds=by,
            rank_lower_at_L={str(L):None for L in LIPSCHITZ},
            local_rank_upper_at_L={str(L):next((int(k) for k,v in by.items() if v.get('upper_monotone',float('inf'))<=L),None) for L in LIPSCHITZ},
            shrink=shrink,zero_rank_feasible=bool(np.max(np.linalg.norm(Y-Y.mean(0),axis=1))<=eps))
        # RANKS sparse: do not label the first nonexcluded tested rank a lower
        # bound unless all smaller ranks have been excluded. Also allow rank zero.
        for L in LIPSCHITZ:
            if a.max()>L+GUARD:continue
            excluded=[int(k) for k,v in by.items() if v['lower']>L+GUARD]
            result[str(eps)]['rank_lower_at_L'][str(L)]=max(excluded)+1 if excluded else (1 if a.max()>GUARD else 0)
    return dict(endpoints=len(X),pairs=len(i),diameter=diam,geometry_error=float(np.max(abs(np.linalg.norm(dz,axis=1)-d))),output_mst=mst_length(W),coordinates=Z.tolist(),outputs=Y.tolist(),opposite=opposite,stable=result)

def run(a):
    import torch
    from mnsd_models_v251 import LM,atomic
    from mnsd_completion_v34_core import resolved_settings,load_anchor,CONFIG_KEYS
    from mnsd_replication import state_hash
    src=load(a.source);prev=load(a.prospective);local=load(a.minimal,'v43-local-multioutput-svd');fin=load(a.finite,'v44-frozen-multioutput-finite-modes');v45=load(a.bounds,'v45-finite-sample-completion-bounds')
    keys=('source','prospective','minimal','finite','bounds');hashes={k+'_sha256':sha(getattr(a,k)) for k in keys}
    for k in ('source','prospective','minimal'):
        if fin['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('v44 provenance '+k)
    for k in ('source','minimal','finite'):
        if v45['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('v45 provenance '+k)
    cfg=resolved_settings(src,a.source,a.discovery)
    if sha(Path(a.model)/'config.json')!=cfg[CONFIG_KEYS[0]]:raise ValueError('model config mismatch')
    if fin['settings'].get('code_reference')!='frozen_center' or fin['settings'].get('cross_panel_half_bound') is not True:raise ValueError('unexpected code policy')
    by={r['index']:r for r in prev['anchors']}; loc={r['index']:r for r in local['anchors']};rows=fin['anchors']
    if len(rows)!=20 or set(loc)!={r['index'] for r in rows}:raise ValueError('bad panel')
    settings=dict(seed=67,protocol='v46-all-endpoint-stability',**hashes,model=a.model,device=a.device,ranks=RANKS)
    # JSON roundtrip avoids tuple/list resume mismatch
    settings=json.loads(json.dumps(settings));out=Path(a.output); data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError(out)
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));H=helmert(16)
    for r in (rows[:a.anchors] if a.anchors else rows):
        idx=r['index']
        if any(s['index']==idx for s in data['anchors']):continue
        start=lm.calls;h,D=load_anchor(lm,by[idx],cfg['replay_tol']);l=loc[idx];c=np.asarray(l['center_coefficients']);center=(h+c@D).astype(np.float32).astype(float)
        if state_hash(center)!=r['center_hash'] or r['center_hash']!=l['center_hash'] or r['tokens']!=l['tokens']:raise RuntimeError('center mismatch')
        rec=dict(index=idx,status=r['status'],panels=[])
        for p in r['panels']:
            if not p['modes']:continue
            A,d,e=validate_panel(p,cfg['code_tol'],cfg['replay_tol']); X=[];Y=[];opp=[]
            P=np.asarray(l['mode_coefficient_directions'],float).T;V=D.T@P
            if not np.allclose(V.T@V,np.eye(15),atol=1e-8,rtol=0):raise RuntimeError('historical modes not orthonormal')
            for m in p['modes']:
                st=[(h+np.asarray(x)@D).astype(np.float32).astype(float) for x in m['coefficients']]
                if [state_hash(s) for s in st]!=m['state_hashes']:raise RuntimeError('endpoint hash mismatch '+str(idx))
                delta=st[0]-st[1];dist=float(np.linalg.norm(delta))
                if abs(dist-m['distance'])>1e-10:raise RuntimeError('distance mismatch')
                if abs(np.linalg.norm(delta/dist-V[:,m['mode']-1])-m['direction_error'])>1e-10:raise RuntimeError('direction mismatch')
                n=len(X);opp.append((n,n+1));X.extend(st);Y.extend(np.asarray(m['logits'])@H.T)
            res=analyze(X,Y,opp,np.linalg.norm(A,axis=0),e,seed=67+idx)
            rec['panels'].append(dict(label=p['label'],state_hashes=[h for m in p['modes'] for h in m['state_hashes']],**res))
        rec['forwards']=lm.calls-start;data['anchors'].append(rec);atomic(out,data);print('anchor',idx,[(p['label'],p['stable']['0.0']['rank_bounds']['1']) for p in rec['panels']],flush=True)
    data['complete']=len(data['anchors'])==len(rows);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','prospective','minimal','finite','bounds','model','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--discovery');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0:p.error('invalid anchors')
    run(a)
if __name__=='__main__':main()
