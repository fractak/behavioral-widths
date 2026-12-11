#!/usr/bin/env python3
"""Independent arithmetic audit of v63 SAVED inputs, not a model replay.
Requires numpy only. Does not modify existing records. See README for assumptions.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np

S=10**12  # fixed-point quadratic scale, integer witness proof
W=10**9   # simplex weight scale
TINY=np.finfo(float).tiny
EPS=np.finfo(float).eps

def down(x): return np.nextafter(x,-np.inf)
def up(x): return np.nextafter(x,np.inf)
def finite(x):
    a=np.asarray(x,dtype=np.float64)
    if not np.isfinite(a).all(): raise ValueError('nonfinite input')
    return a

def add(a,b): return down(a[0]+b[0]),up(a[1]+b[1])
def sub(a,b): return down(a[0]-b[1]),up(a[1]-b[0])
def posdiv(a,b):
    if np.any(b[0]<=0): raise ValueError('nonpositive divisor')
    return down(a[0]/b[1]),up(a[1]/b[0])
def point(x): return x,x

def norm2(a):
    """Outward squares; positive reduction with conservative gamma envelope.
    Assumes IEEE binary64 nearest elementary operations, no overflow/FTZ.
    """
    l,h=a; amin=np.where((l<=0)&(h>=0),0,np.minimum(abs(l),abs(h)));amax=np.maximum(abs(l),abs(h))
    sl=np.maximum(0,down(amin*amin)); sh=up(amax*amax)
    n=l.shape[-1]; g=4*n*EPS
    if g>=.01: raise ValueError('large reduction')
    lo=np.maximum(0,down(down(sl.sum(axis=-1)-n*TINY)/up(1+g)))
    hi=up(up(sh.sum(axis=-1)+n*TINY)/down(1-g))
    return lo,hi

def norm(a):
    lo,hi=norm2(a);return np.maximum(0,down(np.sqrt(lo))),up(np.sqrt(hi))

def behavior(logits,i,j):
    # Helmert contrast norm = norm of logit difference after removing its mean.
    d=sub(point(logits[i]),point(logits[j])); m=point(np.zeros(d[0].shape[:-1]))
    for k in range(logits.shape[1]): m=add(m,(d[0][...,k],d[1][...,k]))
    # signed division by exactly 16 is safe with outward rounding.
    m=(down(m[0]/logits.shape[1])[...,None],up(m[1]/logits.shape[1])[...,None])
    return norm(sub(d,m))

def decode_interval(z,e,D):
    if z.shape!=e.shape or z.ndim!=2 or D.ndim!=2 or D.shape[1]!=z.shape[1] or (e<0).any():raise ValueError('bad active geometry')
    zl,zh=sub(point(z),point(e))[0],add(point(z),point(e))[1]
    lo=np.zeros((len(z),D.shape[0]));hi=lo.copy()
    for k in range(z.shape[1]):
        a=zl[:,k,None]*D[None,:,k];b=zh[:,k,None]*D[None,:,k]
        lo=down(lo+down(np.minimum(a,b)));hi=up(hi+up(np.maximum(a,b)))
    return finite(lo),finite(hi)

def cross_intervals(a,L0):
    logits=finite([l for p in a['panel'] for l in p['logits']]); cells=np.asarray(a['plan']['cells'],dtype=int)
    if logits.shape[1]!=16 or cells.ndim!=2 or cells.min()<0 or cells.max()>=len(logits):raise ValueError('shape or index')
    i,j=np.broadcast_arrays(cells[:,:,None],(cells^1)[:,None,:]);n=len(logits)
    ids,inv=np.unique((np.minimum(i,j)*n+np.maximum(i,j)).ravel(),return_inverse=True)
    ph=a['physical'];v=decode_interval(finite(ph['active_delta']),finite(ph['active_error']),finite(a['decoder_columns']))
    if len(v[0])!=n:raise ValueError('active row count')
    rad=float(a['radius']); den=(down(rad*L0),up(rad*L0)); low=[];high=[];leak=[]
    for start in range(0,len(ids),128):
        b=ids[start:start+128];p,q=b//n,b%n;al,ah=posdiv(behavior(logits,p,q),den)
        dl,dh=norm(sub((v[0][p],v[1][p]),(v[0][q],v[1][q])))
        low.extend(np.maximum(al,0));high.extend(ah);leak.extend(up(dh/rad))
    return tuple(np.asarray(x)[inv].reshape(i.shape) for x in (low,high,leak))

def matrix_int(A,D,B,alpha,beta,eps):
    # A lower, D and B upper; eps is a normalized upper tolerance.
    a=np.maximum(0,down(down(A-up(beta*D))-up(2*eps)))
    q=down(a*a);q=down(down(q+q.transpose(0,2,1))*0.5)
    q=down(q-up(up(alpha*alpha)*B));q=np.minimum(q,q.transpose(0,2,1))
    scaled=down(q*S)
    if not np.isfinite(scaled).all() or np.max(abs(scaled))>2**55:raise ValueError('fixed point overflow')
    return np.floor(scaled).astype(np.int64)

def positive_definite(A):
    # Fraction-free symmetric Gaussian elimination (Bareiss). Sylvester.
    a=[list(map(int,row)) for row in A];n=len(a);prev=1
    for k in range(n):
        p=a[k][k]
        if p<=0:return False
        for i in range(k+1,n):
            for j in range(k+1,n):
                v=a[i][j]*p-a[i][k]*a[k][j]
                q,r=divmod(v,prev)
                if r:raise ArithmeticError('nonexact Bareiss division')
                a[i][j]=q
        prev=p
    return True

def tangent_basis(n):
    E=np.vstack([np.eye(n-1),-np.ones(n-1)])
    return np.linalg.qr(E)[0]

def exact_witness(C,u,guess):
    C=[list(map(int,row)) for row in C];n=len(C)
    if len(u)!=n or min(u)<0 or not all(math.isfinite(x) for x in u) or abs(sum(u)-1)>1e-10:raise ValueError('invalid simplex weight')
    v=[int(math.floor(float(x)*W)) for x in u];v[int(np.argmax(u))]+=W-sum(v)
    if min(v)<0 or sum(v)!=W:raise ValueError('integer simplex')
    # Numerical eigenvalue only proposes a candidate; exact SPD check proves it.
    H=[[C[i][j]-C[i][-1]-C[-1][j]+C[-1][-1] for j in range(n-1)] for i in range(n-1)]
    lam=min(0,int(math.floor(guess))-16)
    for _ in range(8):
        if positive_definite([[H[i][j]-lam*(1+int(i==j)) for j in range(n-1)] for i in range(n-1)]):break
        lam-=max(32,abs(lam)//10)
    else:lam=min(0,min(C[i][i]-sum(abs(C[i][j]) for j in range(n) if j!=i) for i in range(n)))
    cv=[sum(x*y for x,y in zip(row,v)) for row in C]
    numerator=2*W*min(cv)-sum(x*y for x,y in zip(v,cv))+lam*(W*W+sum(x*x for x in v)-2*W*min(v))
    return numerator//(W*W)  # downward integer bound, scale S

def lower(C,weights):
    Q=tangent_basis(C.shape[-1]);g=np.linalg.eigvalsh(Q.T@C.astype(float)@Q)[:,0]
    return np.asarray([exact_witness(c,u,t) for c,u,t in zip(C,weights,g)],dtype=np.int64)

def upper_check(logits,Z,rad,L0,alpha):
    # Verify output Lipschitz inequality on stored projected coordinates.
    # The ambient projection's nonexpansiveness needs independent replay.
    if len(logits)!=len(Z):raise ValueError('projection count')
    scale=down(down(rad*L0)*alpha);fail=0;maxratio=0.
    for p in range(len(Z)):
        j=np.arange(p+1,len(Z));i=np.full(len(j),p,dtype=int)
        _,dy=behavior(logits,i,j);dx,_=norm(sub(point(Z[i]),point(Z[j])))
        fail+=int(np.sum(dy>down(scale*dx)))
        ratio=np.divide(dy,down(dx*down(rad*L0)),out=np.full_like(dy,np.inf),where=dx>0)
        maxratio=max(maxratio,float(ratio.max(initial=0)))
    return dict(pass_all=fail==0,failed_pairs=fail,ratio_upper=maxratio if math.isfinite(maxratio) else None)

def panel_audit(a,L0,pad,epslist):
    A,AH,D=cross_intervals(a,L0);B=up(finite(a['B'])+pad)
    if B.shape!=A.shape or np.any(B<0):raise ValueError('bad B')
    rad=float(a['radius']);w=finite(a['bounds']['2.0']['weights']);alpha=2.
    base=matrix_int(A,D,B,alpha,0.,0.);q0=lower(base,w);out={}
    for beta in (0.,500.,1000.):
        C=matrix_int(A,D,B,alpha,beta,0.);q=np.maximum(lower(C,w),q0-np.max(base-C,axis=(1,2)));qmin=int(q.min())
        # q is a lower bound in normalized squared units. Convert to raw tolerance.
        rel=max(0.,float(down(down(qmin/S)/up(4*AH.max()))));raw=max(0.,float(down(down(rel*rad)*L0)))
        direct={}
        for eps in epslist:
            ee=float(up(eps/down(rad*L0)));ce=matrix_int(A,D,B,alpha,beta,ee)
            qe=np.maximum(lower(ce,w),q-np.max(C-ce,axis=(1,2)));direct[str(eps)]=dict(q_int=int(qe.min()),excluded=bool(qe.min()>0))
        out[str(beta)]=dict(q_int=qmin,raw_lower=raw,nonpositive_cells=int(np.sum(q<=0)),direct=direct)
    logits=finite([l for p in a['panel'] for l in p['logits']]);hashes=[h for p in a['panel'] for h in p['state_hashes']]
    return dict(gains=out,stored_projection_check=upper_check(logits,finite(a['projected_coordinates']),rad,L0,2.),max_leak_upper=float(D.max()),cells=len(B)),logits,hashes

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def audit(r,pad,epslist):
    out={k:r[k] for k in ('index','task','status')}
    if r['status']!='ok':return out
    L0=float(r['L0']);p4,l4,h4=panel_audit(r['panels']['4'],L0,pad,[]);p5,l5,h5=panel_audit(r['panels']['5'],L0,pad,epslist)
    lookup={h:l for h,l in zip(h4,l4)}
    for h,l in zip(h5,l5):
        if h in lookup and not np.array_equal(lookup[h],l):raise ValueError('union duplicate logit mismatch')
        lookup[h]=l
    u=r['union'];L=np.asarray([lookup[h] for h in u['hashes']]);out.update(panel4=p4,panel5=p5,union_stored_projection_check=upper_check(L,finite(u['projected_coordinates']),float(r['panels']['5']['radius']),L0,2.))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--output',default='runs/v64_arithmetic_audit.json');p.add_argument('--family',choices=['llama','qwen']);p.add_argument('--limit',type=int,default=0);p.add_argument('--B-pad',type=float,default=1e-9,help='assumed upper error in each stored normalized B entry; not a proven replay envelope');p.add_argument('--eps',nargs='*',type=float,default=[1e-5,5e-5,1e-4,1e-3]);a=p.parse_args()
    if not math.isfinite(a.B_pad) or a.B_pad<0 or any(not math.isfinite(e) or e<=0 for e in a.eps):p.error('bad uncertainty/tolerance')
    root=Path(a.root);m=json.loads((root/'manifest.json').read_text());mh=m.pop('manifest_sha256')
    if digest(m)!=mh or m.get('seed')!=67 or m.get('primary')!=[2.,500.] or m.get('harder')!=[2.,1000.]:raise ValueError('manifest digest or protocol mismatch')
    cfg=dict(manifest_sha256=mh,B_pad=a.B_pad,eps=a.eps,scope='conditional on stored B envelope, active-error bounds, topology and projection validity; not independent replay',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=Path(a.output);data=json.loads(path.read_text()) if path.exists() else dict(settings=cfg,rows={})
    if data['settings']!=cfg:raise ValueError('audit settings changed; choose another output')
    paths=sorted(root.glob('*/[0-9][0-9][0-9].json'));paths=[x for x in paths if a.family is None or x.parent.name==a.family]
    if not paths:raise ValueError('no checkpoint records found')
    specs={s['index']:s for s in m['specs']};count=0
    for f in paths:
        e=json.loads(f.read_text());r=e['record'];receipt=e['receipt'];key=f.parent.name+'/'+f.stem
        if receipt['record_sha256']!=digest(r) or receipt['manifest_sha256']!=mh or receipt['family']!=f.parent.name or receipt['index']!=r['index'] or not receipt['verified']:raise ValueError('bad receipt '+key)
        if int(f.stem)!=r['index'] or any(r.get(k)!=v for k,v in specs[r['index']].items()):raise ValueError('record/manifest mismatch '+key)
        if key in data['rows']:
            if data['rows'][key]['record_sha256']!=receipt['record_sha256']:raise ValueError('changed input')
            continue
        row=audit(r,a.B_pad,a.eps);row['record_sha256']=receipt['record_sha256'];data['rows'][key]=row;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,separators=(',',':'),allow_nan=False));tmp.replace(path)
        print(key,row['status'],{b:v['raw_lower'] for b,v in row.get('panel5',{}).get('gains',{}).items()},flush=True)
        count+=1
        if a.limit and count>=a.limit:break
    print('stored-input audited records',len(data['rows']),'/ 64')
    for b in ('0.0','500.0','1000.0'):
        ok=[r for r in data['rows'].values() if r['status']=='ok'];strict=sum(r['panel4']['gains'][b]['q_int']>0 and r['panel5']['gains'][b]['q_int']>0 and r['panel4']['stored_projection_check']['pass_all'] and r['union_stored_projection_check']['pass_all'] for r in ok);print('beta',b,'conditional strict (assuming geometry/projection validity)',strict,'/',len(ok))
        for eps in a.eps:print(' epsilon',eps,'rank4 excluded',sum(r['panel5']['gains'][b]['direct'][str(eps)]['excluded'] for r in ok),'/',len(ok))
if __name__=='__main__':main()
