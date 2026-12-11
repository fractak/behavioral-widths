"""v54: tighter finite simplicial metric obstruction, CPU-only.
Numerical certificates conditional on the v53 stored physical distances.
"""
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np

SEED=67
FACTORS=(1.,1.25,1.5,2.,2.25,2.5,2.75,3.,3.5,4.,6.)
GUARD=1e-9
STEPS=20


def helmert(n):
    H=np.zeros((n-1,n))
    for i in range(1,n):
        H[i-1,:i]=1/np.sqrt(i*(i+1));H[i-1,i]=-i/np.sqrt(i*(i+1))
    return H


def sym(C):return (C+np.swapaxes(C,-1,-2))/2


def quad_bounds(C):
    """Conservative lower + feasible upper for each quadratic on a simplex.

    For feasible u, q(w)>=2 min_i(Cu)_i-q(u)+min(0,lambda)*max_i||e_i-u||^2,
    where lambda lower-bounds the minimum eigenvalue of C on the sum-zero space.
    Search face-stationary candidates, including all vertices. Candidate accuracy
    is irrelevant to validity of the bound. Numerical guard, NOT interval math.
    """
    C=np.asarray(C,float)
    if C.ndim!=3 or C.shape[1]!=C.shape[2] or C.shape[1]<2 or not np.isfinite(C).all() or not np.allclose(C,C.transpose(0,2,1),atol=1e-12,rtol=0):raise ValueError('invalid quadratic')
    C=sym(C);n,d,_=C.shape;scale=np.maximum(1.,np.max(abs(C),axis=(1,2)));H=helmert(d);lam=np.linalg.eigvalsh((H@C)@H.T)[:,0]-GUARD*scale;neg=np.minimum(0.,lam)
    lower=np.full(n,-np.inf);upper=np.full(n,np.inf);lw=np.zeros((n,d));uw=lw.copy();I=np.eye(d)
    def consider(w,valid):
        nonlocal lower,upper,lw,uw
        w=np.maximum(w,0.);w=w/np.maximum(w.sum(1,keepdims=True),1e-30)
        v=(C@w[:,:,None])[:,:,0];q=np.sum(w*v,axis=1);dist2=1.+np.sum(w*w,axis=1)-2*w.min(1)
        l=2*v.min(1)-q+neg*dist2-GUARD*scale;u=q+GUARD*scale
        ix=valid&(l>lower);lower[ix]=l[ix];lw[ix]=w[ix];ix=valid&(u<upper);upper[ix]=u[ix];uw[ix]=w[ix]
    for m in range(1,d+1):
        for ids in itertools.combinations(range(d),m):
            w=np.zeros((n,d))
            if m==1:w[:,ids[0]]=1.;valid=np.ones(n,bool)
            else:
                Cf=C[:,ids,:][:,:,ids];T=helmert(m);a=np.full(m,1/m);K=(T@Cf)@T.T;b=(T@Cf)@a
                z=-(np.linalg.pinv(K,rcond=1e-12,hermitian=True)@b[:,:,None])[:,:,0];v=a+z@T
                valid=np.isfinite(v).all(1)&(v.min(1)>=-1e-9);w[:,ids]=np.where(valid[:,None],v,0.)
            consider(w,valid)
    consider(np.full((n,d),1/d),np.ones(n,bool))
    if np.any(lower>upper+1e-8*scale):raise RuntimeError('quadratic bracket inverted')
    return lower,upper,lw,uw,lam


def direct_matrix(cross,B,factor,eps):
    """Pointwise reverse triangle inequality, in normalized output units."""
    if eps<0 or factor<0:raise ValueError('invalid threshold')
    return sym(np.maximum(cross-2*eps,0.)**2)-factor*factor*B


def check_lower(C,w):
    """Recompute certificate from supplied feasible weights, no face search."""
    C=np.asarray(C,float);w=np.asarray(w,float);d=C.shape[-1];H=helmert(d)
    if w.shape!=C.shape[:2] or not np.isfinite(w).all() or w.min()<0 or np.max(abs(w.sum(1)-1))>1e-12:raise ValueError('invalid witness weights')
    scale=np.maximum(1.,np.max(abs(C),axis=(1,2)));neg=np.minimum(0.,np.linalg.eigvalsh((H@C)@H.T)[:,0]-GUARD*scale)
    v=(C@w[:,:,None])[:,:,0];return 2*v.min(1)-np.sum(v*w,axis=1)+neg*(1+np.sum(w*w,axis=1)-2*w.min(1))-GUARD*scale


def metric_eval(cross,B,factor,eps):
    C=direct_matrix(cross,B,factor,eps);l,u,lw,uw,lam=quad_bounds(C);i=int(np.argmin(u));j=int(np.argmin(l))
    return dict(min_lower=float(l[j]),min_upper=float(u[i]),lower_cell=j,upper_cell=i,weights=lw,upper_weights=uw[i],min_tangent_eigenvalue=float(lam.min()),max_cell_gap=float(np.max(u-l)))


def compact(e):return {k:v for k,v in e.items() if k not in ('weights','upper_weights')}


def critical_bracket(evalfn,cap,steps=STEPS):
    """Bracket the first zero of exact min quadratic for monotone matrix family.
    Positive lower means strictly positive for every cell/weight; an actual
    feasible nonpositive quadratic is a witness of criterion failure only.
    Two searches retain proven endpoints even if numerical bounds disagree.
    """
    cache={}
    def ev(t):
        t=float(t)
        if t not in cache:cache[t]=evalfn(t)
        return cache[t]
    a=ev(0.);b=ev(cap);lo=0.;lo_e=None
    if a['min_lower']>0:
        lo_e=a
        if b['min_lower']>0:lo=cap;lo_e=b
        else:
            left,right=0.,cap
            for _ in range(steps):
                m=(left+right)/2;e=ev(m)
                if e['min_lower']>0:left=m;lo=m;lo_e=e
                else:right=m
    hi=None;hi_e=None
    if a['min_upper']<=0:hi=0.;hi_e=a
    elif b['min_upper']<=0:
        left,right=0.,cap;hi=cap;hi_e=b
        for _ in range(steps):
            m=(left+right)/2;e=ev(m)
            if e['min_upper']<=0:right=m;hi=m;hi_e=e
            else:left=m
    if hi is not None and lo>hi+1e-12:raise RuntimeError('root bracket inverted')
    res=dict(certified_positive_through=lo,criterion_nonpositive_at=hi,zero=compact(a),evaluations=len(cache))
    if lo_e is not None:res['positive_witness']=dict(value=lo,weights=lo_e['weights'].tolist(),**compact(lo_e))
    if hi_e is not None:res['nonpositive_witness']=dict(value=hi,cell=hi_e['upper_cell'],weights=hi_e['upper_weights'].tolist(),guarded_q=hi_e['min_upper'])
    return res


def output_cross(r,simplices):
    if len(r['tokens'])!=16 or len(r['panel'])!=272 or not (np.isfinite(r['radius']) and r['radius']>0 and np.isfinite(r['intrinsic']) and r['intrinsic']>0):raise ValueError('invalid mesh panel or scale')
    H=helmert(len(r['tokens']));Y=[];hashes=[];tol=1e-5
    for i,p in enumerate(r['panel']):
        if p['pair']!=i or len(p['state_hashes'])!=2 or not 0<=p['code_upper']<=tol or len(p['ref_bounds'])!=2 or not all(0<=b<=tol/2 for b in p['ref_bounds']) or p['repeat_error']!=0:raise ValueError('invalid prior pair')
        a=np.asarray(p['logits'],float)
        if a.shape!=(2,len(r['tokens'])) or not np.isfinite(a).all():raise ValueError('bad logits')
        hashes.extend(p['state_hashes']);Y.extend(a@H.T)
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate historical endpoint')
    Y=np.asarray(Y);Y=(Y-Y.mean(0))/(r['radius']*r['intrinsic']);s=np.asarray(simplices,int);t=s^1
    return np.linalg.norm(Y[s[:,:,None]]-Y[t[:,None,:]],axis=-1)


def analyze(r,simplices,factors=FACTORS,steps=STEPS):
    cross=output_cross(r,simplices);A=np.asarray(r['A'],float);B=np.asarray(r['B'],float)
    if A.shape!=B.shape or A.shape!=cross.shape or B.ndim!=3 or B.shape[1:]!=(4,4) or not np.isfinite(B).all() or B.min()<0 or not np.allclose(B,B.transpose(0,2,1),atol=1e-12,rtol=0) or np.max(abs(np.diagonal(B,axis1=1,axis2=2)))>1e-12:raise ValueError('bad stored geometry')
    # A was computed via centered Gram; independent direct output distances here.
    err=float(np.max(abs(sym(cross**2)-A)))
    if err>1e-8*max(1.,float(np.max(abs(A)))):raise ValueError('output matrix mismatch')
    if not(r['radius']>0 and r['intrinsic']>0):raise ValueError('bad scale')
    # Audit baseline v53 lower bounds using original algorithm and stored geometry.
    from mnsd_simplicial_width import certificate
    old=r['rank3_error_bounds'];base=certificate(A,B,r['radius'],r['intrinsic'],6,tuple(map(float,old)))
    if any(abs(v['relative']-old[k]['relative'])>1e-12 for k,v in base.items()):raise ValueError('v53 certificate mismatch')
    crit=critical_bracket(lambda f:metric_eval(cross,B,f,0.),8.,steps)
    print(' anchor',r['index'],'factor criterion bracket',crit['certified_positive_through'],crit['criterion_nonpositive_at'],flush=True)
    res={}
    for f in factors:
        cap=max(float(cross.max()/2),1e-12);b=critical_bracket(lambda e:metric_eval(cross,B,f,e),cap,steps);oldlo=old.get(str(f),{}).get('relative',0.);lo=max(oldlo,b['certified_positive_through']);b.update(old_relative=oldlo,combined_relative=lo,combined_raw=lo*r['radius']*r['intrinsic'],exact_rank4=bool(lo>0 and r['rank4_mesh_upper'] is not None and r['rank4_mesh_upper']<=f*r['intrinsic']),all_rank_incompatible=bool(r['mesh_intrinsic']>f*r['intrinsic']+1e-9));res[str(f)]=b
    return dict(index=r['index'],status='ok',radius=r['radius'],intrinsic=r['intrinsic'],mesh_intrinsic_ratio=r['mesh_intrinsic']/r['intrinsic'],rank4_upper_ratio=r['rank4_mesh_upper']/r['intrinsic'] if r['rank4_mesh_upper'] is not None else None,output_matrix_max_error=err,critical_factor=crit,factors=res)


def verify_record(r,v,simplices):
    cross=output_cross(r,simplices);B=np.asarray(r['B']);checks=[(v['critical_factor'],True,0.)]+[(b,False,float(f)) for f,b in v['factors'].items()]
    for b,is_factor,f in checks:
        for key in ('positive_witness','nonpositive_witness'):
            w=b.get(key)
            if w is None:continue
            t=w['value'];C=direct_matrix(cross,B,t if is_factor else f,0. if is_factor else t)
            if key=='positive_witness':
                if t!=b['certified_positive_through']:raise ValueError('positive threshold mismatch')
                q=check_lower(C,w['weights'])
                if not(q.min()>0 and abs(float(q.min())-w['min_lower'])<1e-8):raise ValueError('invalid positive witness')
            else:
                if t!=b['criterion_nonpositive_at']:raise ValueError('nonpositive threshold mismatch')
                a=np.asarray(w['weights'])
                if not(np.min(a)>=0 and abs(a.sum()-1)<1e-12):raise ValueError('invalid nonpositive witness weights')
                M=C[w['cell']];q=float(a@M@a+GUARD*max(1.,np.max(abs(M))))
                if not(q<=0 and abs(q-w['guarded_q'])<1e-8):raise ValueError('invalid nonpositive witness')
        if not is_factor:
            old=r['rank3_error_bounds'].get(str(f),{}).get('relative',0.)
            if b['old_relative']!=old or b['combined_relative']!=max(old,b['certified_positive_through']):raise ValueError('inherited lower mismatch')


def main():
    p=argparse.ArgumentParser();p.add_argument('--mesh',required=True);p.add_argument('--output',required=True);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=STEPS);a=p.parse_args()
    if not 0<=a.anchors<=4 or a.steps<1:p.error('bad budget')
    raw=Path(a.mesh).read_bytes();d=json.loads(raw);s=d['settings']
    from mnsd_simplicial_width import mesh
    if s.get('q')!=1e-4 or s.get('code_tol')!=1e-5:raise ValueError('unexpected v53 code settings')
    if not d.get('complete') or s['protocol']!='v53-simplicial-width' or s['seed']!=67 or s['dim']!=4 or s['grid']!=4 or s['depth']!=6 or sorted(r['index'] for r in d['anchors'])!=[0,6,12,18]:raise ValueError('wrong v53 file')
    n=mesh(4,4)
    if n['simplices'].tolist()!=d['simplices'] or [list(q) for q in n['integer_vertices']]!=d['integer_vertices']:raise ValueError('mesh mismatch')
    settings=dict(protocol='v54-metric-simplex-certificate',seed=SEED,family=s['family'],mesh_sha256=hashlib.sha256(raw).hexdigest(),steps=a.steps,factors=list(FACTORS));out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
    done={r['index'] for r in data['anchors']}
    for r in d['anchors'][:a.anchors] if a.anchors else d['anchors']:
        if r['index'] in done:continue
        v=analyze(r,d['simplices'],steps=a.steps) if r['status']=='ok' else dict(index=r['index'],status=r['status'])
        if v['status']=='ok':verify_record(r,v,d['simplices'])
        data['anchors'].append(v);data['complete']=len(data['anchors'])==4;tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(out);print('anchor',r['index'],v['status'],flush=True)
if __name__=='__main__':main()
