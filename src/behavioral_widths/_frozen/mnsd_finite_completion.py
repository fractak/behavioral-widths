"""V45: finite sample completion bounds, not a uniform nonlinear certificate.
Only NumPy and saved v43/v44 JSON. No weights or GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

THRESHOLDS=(.025,.05,.1,.2)
LIPSCHITZ=(.1,.2,.3,.4,.6,1.)
ENDPOINT_ERRORS=(0.,.0001,.0005,.001,.002,.005)
GUARD=1e-10  # numerical comparison guard, not certified interval arithmetic


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path,protocol=None):
    d=json.loads(Path(path).read_text())
    if not d.get('complete') or d['settings'].get('seed')!=67:
        raise ValueError(f'{path}: expected complete seed-67 data')
    if protocol and d['settings'].get('protocol')!=protocol:
        raise ValueError(f'{path}: unexpected protocol')
    return d


def helmert(n):
    H=np.zeros((n-1,n))
    for i in range(1,n):
        H[i-1,:i]=1/np.sqrt(i*(i+1));H[i-1,i]=-i/np.sqrt(i*(i+1))
    return H


def validate_panel(panel,code_tol,replay_tol):
    """Recompute secants, validate saved acceptance metrics; trust v44 replay."""
    modes=panel['modes']; ids=[int(m['mode']) for m in modes]
    if not modes or len(ids)!=len(set(ids)) or any(not 1<=i<=15 for i in ids):
        raise ValueError('invalid mode indices')
    if panel['label'] in ('common','half'):
        if sorted(ids)!=list(range(1,16)) or len({m['fraction'] for m in modes})!=1:
            raise ValueError('incomplete common-dose panel')
    elif panel['label']!='individual_fallback':
        raise ValueError('unknown panel')
    H=helmert(16); cols=[]; ds=[]; errors=[]
    for m in modes:
        d=float(m['distance']); e=float(m['direction_error']); z=np.asarray(m['logits'],float)
        ref=np.asarray(m['ref_bounds'],float); pair=float(m['code_upper']); repeat=float(m['repeat_max_error'])
        if z.shape!=(2,16) or ref.shape!=(2,) or not np.isfinite(z).all() or not np.isfinite([d,e,pair,repeat,*ref]).all():
            raise ValueError('nonfinite or malformed mode')
        if d<=1e-5 or e<0 or pair<0 or pair>code_tol or np.any(ref<0) or np.any(ref>code_tol/2) or not 0<=repeat<=replay_tol:
            raise ValueError('saved verification threshold failed')
        hashes=m['state_hashes']
        if len(hashes)!=2 or hashes[0]==hashes[1] or any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes):
            raise ValueError('invalid endpoint hashes')
        col=H@(z[0]-z[1])/d; old=np.asarray(m['observed'],float)
        if old.shape!=(15,) or not np.allclose(col,old,atol=1e-10,rtol=1e-10):
            raise ValueError('saved secant mismatch')
        cols.append(col); ds.append(d); errors.append(e)
    A=np.stack(cols,axis=1); s=np.linalg.svd(A,compute_uv=False)
    if not np.allclose(s,panel['observed_spectrum'],atol=1e-10,rtol=1e-10):
        raise ValueError('saved spectrum mismatch')
    return A,np.asarray(ds),np.asarray(errors)


def rank_curve(A):
    """Optimal spectral error; lower and achievable upper max-column errors.
    Achievability requires linearly independent input displacement directions.
    """
    A=np.asarray(A,float); W,s,V=np.linalg.svd(A,full_matrices=False); n=A.shape[1]
    curve=[]
    for k in range(len(s)+1):
        residual=(W[:,k:]*s[k:])@V[k:,:]
        curve.append(dict(rank=k,spectral=float(s[k]) if k<len(s) else 0.,
            max_column_lower=float(np.linalg.norm(s[k:])/np.sqrt(n)),
            max_column_achievable=float(np.max(np.linalg.norm(residual,axis=0),initial=0))))
    return s,curve


def first_rank(curve,key,tol):
    return next(r['rank'] for r in curve if r[key]<=tol+GUARD)


def stable_requirements(slopes,errors,rank):
    """Necessary L for given orthogonal augmentation rank and pair slope targets.
    For a subset T: sum ||U^T x_i||^2 <= k(1+||e_T||_2)^2.
    Take prefixes ordered by required slope; also enforce unit-vector bound.
    """
    a=np.asarray(slopes,float); e=np.asarray(errors,float)
    if a.shape!=e.shape or a.ndim!=1 or not len(a) or not np.isfinite(a).all() or not np.isfinite(e).all() or np.any(a<0) or np.any(e<0) or rank<0:
        raise ValueError('bad stable-decoder inputs')
    if not rank:
        return None if np.max(a)>GUARD else 0. # None means impossible for any finite L
    order=np.argsort(-a,kind='stable'); a=a[order];e=e[order]
    B=(1+np.sqrt(np.cumsum(e**2)))**2
    # Also ||U^T x_i||<=1, hence min(k B, |T|) is valid.
    bound=np.minimum(rank*B,np.arange(1,len(a)+1))
    return float(max(a[0],np.max(np.sqrt(np.cumsum(a**2)/bound))))


def stable_rank(slopes,errors,L):
    """Lower bound only; None means even the full activation cannot meet the
    stipulated Lipschitz/error condition on these observed pairs."""
    if not np.isfinite(L) or L<=0:raise ValueError('L must be finite and positive')
    a=np.asarray(slopes,float)
    if max(a)>L+GUARD:return None
    # Once k=m the bound becomes max(a), so this always returns if compatible.
    for k in range(len(a)+1):
        req=stable_requirements(a,errors,k)
        if req is not None and req<=L+GUARD:return k
    raise AssertionError('unreachable')


def analyze(A,d,e):
    # Actual unit input directions X satisfy ||X-V||_2<=||e||_2 by Frobenius.
    # V has orthonormal columns (v43/v44 checks, not independently replayed here).
    e_norm=float(np.linalg.norm(e)); independent=e_norm<1-GUARD
    if not independent:raise ValueError('input independence not established by saved direction errors')
    s,curve=rank_curve(A)
    raw=A*d[None,:]; raw_s,raw_curve=rank_curve(raw)
    # raw max-column error / 2 is a lower bound on worst endpoint error.
    targets={}
    for t in THRESHOLDS:
        targets[str(t)]=dict(spectral_exact_rank=first_rank(curve,'spectral',t),
            max_pair_slope_rank_lower=first_rank(curve,'max_column_lower',t),
            max_pair_slope_rank_upper=first_rank(curve,'max_column_achievable',t))
    slopes=np.linalg.norm(A,axis=0)
    stable={}
    for eps in ENDPOINT_ERRORS:
        required=np.maximum(0.,slopes-2*eps/d)
        stable[str(eps)]=dict(rank_lower={str(L):stable_rank(required,e,L) for L in LIPSCHITZ},
            L_lower={str(k):stable_requirements(required,e,k) for k in (0,1,2,4,6,9,13,15)})
    return dict(modes=A.shape[1],input_error_frobenius_bound=e_norm,input_sigma_min_lower=1-e_norm,
        spectrum=s.tolist(),linear_rank_curve=curve,linear_targets=targets,
        linear_endpoint_error_rank_lower={str(eps):first_rank(raw_curve,'max_column_lower',2*eps) for eps in ENDPOINT_ERRORS},
        linear_endpoint_error_lower_by_rank=[dict(rank=r['rank'],error=r['max_column_lower']/2) for r in raw_curve],
        stable_decoder=stable)


def run(a):
    src=load(a.source); local=load(a.minimal,'v43-local-multioutput-svd'); finite=load(a.finite,'v44-frozen-multioutput-finite-modes')
    hashes={k+'_sha256':sha(getattr(a,k)) for k in ('source','minimal','finite')}
    for k in ('source_sha256','minimal_sha256'):
        if finite['settings'].get(k)!=hashes[k]:raise ValueError('provenance mismatch '+k)
    if local['settings'].get('source_sha256')!=hashes['source_sha256']:raise ValueError('local provenance mismatch')
    cfg=src['settings']; code_tol=float(cfg['code_tol']); q=float(cfg['q']); replay_tol=float(cfg['replay_tol'])
    if code_tol!=1e-5 or q!=1e-4 or not 0<replay_tol<=1e-4 or finite['settings'].get('code_reference')!='frozen_center' or finite['settings'].get('cross_panel_half_bound') is not True:
        raise ValueError('unexpected certificate settings')
    by={r['index']:r for r in local['anchors']}; rows=finite['anchors']
    if len(by)!=20 or len(rows)!=20 or len({r['index'] for r in rows})!=20 or set(by)!={r['index'] for r in rows}:raise ValueError('unexpected anchor panel')
    result=dict(complete=True,settings=dict(protocol='v45-finite-sample-completion-bounds',seed=67,**hashes,q=q,code_tol=code_tol,replay_tol=replay_tol,thresholds=THRESHOLDS,lipschitz=LIPSCHITZ,endpoint_errors=ENDPOINT_ERRORS,interpretation='conditional on recorded v44 verification; not independent replay or formal numerical certification'),anchors=[])
    for r in rows:
        idx=r['index']; rec=dict(index=idx,status=r['status'],panels=[])
        if not r.get('panels'):
            result['anchors'].append(rec);continue
        old=by[idx]
        if r['center_hash']!=old['center_hash'] or r['tokens']!=old['tokens'] or not np.allclose(r['spectrum'],old['panels']['16']['singular_values'],rtol=1e-10,atol=1e-10):raise ValueError('center/spectrum provenance mismatch')
        for p in r['panels']:
            if not p['modes']:continue
            A,d,e=validate_panel(p,code_tol,replay_tol)
            rec['panels'].append(dict(label=p['label'],**analyze(A,d,e)))
        result['anchors'].append(rec)
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(out)
    print('complete',len(result['anchors']),'anchors; wrote',out)


def main():
    p=argparse.ArgumentParser()
    for k in ('source','minimal','finite','output'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
if __name__=='__main__':main()
