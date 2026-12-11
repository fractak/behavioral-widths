#!/usr/bin/env python3
"""Post-hoc paired-Gram comparator for frozen V70 evidence. No model inference.
Standalone synthetic demo: --demo. Real audit: --root runs/v70_prospective_67.
Exact integer SPD witnesses conditional on outward distance enclosures.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, hashlib, json, math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.linalg import eigh

LEGACY_SOURCE='d3e9d9a70a8526b8c333de5ff7fe4275f36ae1cc39d6d9cbd1b9c7b178982379'
EPS=(0., .0001, .001)
EXPECTED='234803649f9f9524a861d1e29c25d2e3373bf3ea754c383ca7e04d25fb10aa3b'

def check(x,msg):
    if not x: raise ValueError(msg)

def down(x): return np.nextafter(x,-np.inf)
def up(x): return np.nextafter(x,np.inf)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def atomic(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp'); t.write_text(json.dumps(x,separators=(',',':'),allow_nan=False)); t.replace(p)

def pd(A):
    """Exact integer Sylvester test by fraction-free elimination."""
    a=[list(map(int,r)) for r in A]; prev=1; n=len(a)
    for k in range(n):
        pivot=a[k][k]
        if pivot<=0:return False
        for i in range(k+1,n):
            for j in range(k+1,n):
                a[i][j],rem=divmod(a[i][j]*pivot-a[i][k]*a[k][j],prev)
                check(rem==0,'nonexact division')
        prev=pivot
    return True

def intervals(A,R,H,L,K,eps):
    """Lower/upper squared complementary-code distances in raw units.
    A lower contrast distance, R upper representation distance, H upper squared physical distance.
    L,K are outward upper bounds on the chosen gains.
    """
    check(L>0 and K>=0 and eps>=0,'invalid gains')
    x=np.maximum(0,down(down(A-up(K*R))-up(2*eps)))
    t=np.maximum(0,down(x/L)); lo=np.maximum(0,down(t*t))
    lo=np.minimum(lo,lo.T); hi=np.maximum(H,H.T).copy()
    np.fill_diagonal(lo,0);np.fill_diagonal(hi,0)
    check(np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(hi>=0),'bad distance intervals')
    return lo,hi

def gram_interval(lo,hi):
    """G_ij=<z_(2i)-z_(2i+1),z_(2j)-z_(2j+1)> via polarization."""
    check(lo.shape==hi.shape and lo.ndim==2 and lo.shape[0]==lo.shape[1] and len(lo)%2==0,'pair shape')
    p=np.arange(0,len(lo),2);m=p+1
    def get(x,i,j):return x[np.ix_(i,j)]
    a=down(.5*down(down(get(lo,p,m)+get(lo,m,p))-up(get(hi,p,p)+get(hi,m,m))))
    b=up(.5*up(up(get(hi,p,m)+get(hi,m,p))-down(get(lo,p,p)+get(lo,m,m))))
    a=np.minimum(a,a.T);b=np.maximum(b,b.T)
    np.fill_diagonal(a,lo[p,m]);np.fill_diagonal(b,hi[p,m]);return a,b

def integer_box(a,b):
    check(np.isfinite(a).all() and np.isfinite(b).all() and np.all(a<=b),'invalid Gram intervals')
    vmax=float(max(np.max(abs(a)),np.max(abs(b)),1e-100));power=max(-500,min(500,40-math.ceil(math.log2(vmax))))
    scale=math.ldexp(1.,power)
    lo=np.floor(down(a*scale));hi=np.ceil(up(b*scale));check(max(np.max(abs(lo)),np.max(abs(hi)))<2**52,'fixed point overflow')
    return lo.astype(np.int64),hi.astype(np.int64),power

def certify(lo,hi,T=None):
    """2*scaled actual Gram = M+Delta, |Delta|<=R.
    For any integer T, T^T G T is PD if T^T M T-diag(row sums |T|^T R |T|) is PD.
    Object arithmetic is deliberate; no int64 multiplication overflow.
    """
    M=(lo.astype(object)+hi.astype(object));R=(hi.astype(object)-lo.astype(object))
    if T is not None:
        T=np.asarray(T,dtype=object);U=abs(T);M=T.T@M@T;R=U.T@R@U
    Q=M.copy()
    for i in range(len(Q)):Q[i,i]-=sum(R[i,:])
    return pd(Q)

def compare(lo,hi,cells,k=4):
    if np.any(lo>hi):return dict(status='all_rank_pair_contradiction',local=False,global_compression=False)
    a,b=gram_interval(lo,hi);A,B,power=integer_box(a,b);n=len(A);d=k+1
    if n<d:return dict(status='too_few_pairs',local=False,global_compression=False)
    # Same facet labels available to topology; sign ignored by Gram principal rank test.
    sets=sorted({tuple(sorted(set(int(i)//2 for i in cell))) for cell in cells})
    sets=[s for s in sets if len(s)==d]
    sets=sorted(set(sets+[tuple(range(d)),tuple(sorted(np.argsort(-np.diag(A),kind='stable')[:d]))]))
    loc=None;tested=0
    for s in sets:
        tested+=1;ix=np.ix_(s,s)
        if certify(A[ix],B[ix]):loc=list(s);break
    # Test a global subspace even if a local witness already succeeded. Eigenvectors only propose T.
    mid=(a+b)*.5;_,v=eigh(mid,subset_by_index=[n-d,n-1]);T=np.rint(v*4096).astype(np.int64)
    glob=certify(A,B,T)
    return dict(status='ok',local=loc is not None,local_witness=loc,local_candidates=len(sets),local_tested=tested,global_compression=glob,global_witness=T.tolist() if glob else None,fixed_point_power=power)

def octagon_demo():
    """Exact rational sign checks using rational enclosures of sqrt(2) and sqrt(2+sqrt(2))."""
    from fractions import Fraction as F
    # sqrt(2)>1.414, sqrt(2+sqrt(2))>1.847; verify rational claims.
    r=F(1414,1000);c=F(1847,1000);assert r*r<2 and c*c<2+r
    e=F(1,10);K=F(1,50);L=3
    diag=(2-2*e)**2;off=(c-K-2*e)**2-L*L*(2-r)
    q=min(diag,(diag+off)/2);assert q>0
    # Discover a path from vertex 0 to its antipode using all candidate edges,
    # not a prescribed cycle. Distances enclosed by rational arithmetic.
    from collections import deque
    rt=F(1415,1000);assert rt*rt>2
    cos2lo=[F(2),r,F(0),-rt,F(-2),-rt,F(0),r]
    adj=[[] for _ in range(8)];edge_bounds={}
    for i in range(8):
        for j in range(i+1,8):
            if (j-i)%4==0:continue
            u=cos2lo[(j-i)%8];cross2=2+u
            lower=F(math.isqrt((cross2.numerator*10**12)//cross2.denominator),10**6)
            b=max(F(0),lower-K-2*e)**2-L*L*(2-u)
            qedge=min(diag,(diag+b)/2)
            if qedge>0:adj[i].append(j);adj[j].append(i);edge_bounds[(i,j)]=qedge
    prev={0:None};todo=deque([0])
    while todo:
        i=todo.popleft()
        for j in adj[i]:
            if j not in prev:prev[j]=i;todo.append(j)
    assert 4 in prev
    path=[4]
    while prev[path[-1]] is not None:path.append(prev[path[-1]])
    path.reverse()
    # Numerical independent evaluation of all 6 antipodal-pair unions, exact analytic construction in README.
    theta=np.arange(8)*np.pi/4;X=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    local=[]
    for i in range(4):
        for j in range(i+1,4):
            u=X[i];v=X[j];jj=j
            if u@v<0:v=-v;jj=j+4
            d=np.linalg.norm(u-v);D=np.linalg.norm(u+v);P=np.array([u,v,-u,-v]);z=np.array([0,d,d+D,2*d+D])/3
            H=np.linalg.norm(P[:,None]-P[None,:],axis=2);C=abs(z[:,None]-z[None,:]);assert np.all(C<=H+1e-12) and np.all(3*C>=H-1e-12)
            local.append([i,jj])
    return dict(octagon=dict(L=L,K=float(K),epsilon=float(e),conservative_q=str(q),q_lower=float(q),all_two_pair_unions_feasible=len(local),global_rank1_excluded=True,rank2_exact=True,admitted_edges=len(edge_bounds),discovered_antipodal_path=path,path_q_lower=float(min(edge_bounds[tuple(sorted((i,j)))] for i,j in zip(path,path[1:])) )))

def resume_settings(plan,settings):
    # Preserve existing checkpoint links. Only the exact original runner may
    # be resumed under this compatibility rule; all other settings must match.
    if not plan.exists():
        atomic(plan,settings);return settings
    old=load(plan)
    check(old==settings or old==dict(settings,source=LEGACY_SOURCE),'audit configuration changed')
    if old!=settings:print(' resuming original audit settings with missing-arm hotfix',flush=True)
    return old


def arm_record(row,arm):
    if row['status']!='reference_eligible':
        check('arms' not in row or not row['arms'],'unexpected arms on ineligible reference')
        return dict(status='not_reference_eligible',reference_status=row['status'])
    # A missing arm on an eligible row is an actual integrity error.
    check(arm in row.get('arms',{}),'missing arm on eligible reference')
    return row['arms'][arm]


def real_audit(root,out,limit):
    import mnsd_prospective70 as v
    root=Path(root);out=Path(out);check(out.resolve()!=root.resolve() and root.resolve() not in out.resolve().parents,'output must be outside frozen V70 directory')
    m=load(root/'manifest.json');v.validate(m);check(m['manifest_sha256']==EXPECTED,'unexpected frozen cohort');check(v.hashes()==m['code_hashes'],'source mismatch')
    check(v.versions()==m['versions'],'runtime version mismatch')
    original=load(root/'summary.json');check(original['complete'] and original['manifest_sha256']==EXPECTED,'incomplete V70')
    rows=v.load_rows(root,m,False);check(rows==original['rows'] and len(rows)==64,'summary record mismatch')
    settings=dict(protocol='posthoc-v70-paired-gram-comparator',manifest=EXPECTED,source=sha(__file__),v70_summary=sha(root/'summary.json'),eps=list(EPS),rank=4)
    plan=out/'settings.json'
    runner_source=settings['source']
    settings=resume_settings(plan,settings)
    records={};new=0
    for key,row in rows.items():
        folder=root/key
        for arm in v.ARMS:
            a=arm_record(row,arm);rid=key+'/'+arm;p=out/key/(arm+'.json')
            if a['status']!='ok':
                check(not p.exists(),'unexpected successful checkpoint for failed arm '+rid)
                records[rid]=dict(status=a['status'],**({'reference_status':a['reference_status']} if 'reference_status' in a else {}));continue
            link=dict(settings_sha=digest(settings),files=row['files'],arm=arm)
            if p.exists():
                z=load(p);check(z['link']==link and z['sha256']==digest(z['result']),'checkpoint corruption');records[rid]=z['result'];continue
            if limit and new>=limit:continue
            rr=load(folder/'reference.json')['payload'];r,raw=rr['summary'],rr['raw'];v.verify_reference(r,raw)
            de=load(folder/'design.json')['payload'];mp=de['raw']['mesh'];check(v.batch.digest(mp)==row['mesh_sha256'],'mesh mismatch')
            pr=load(folder/(arm+'.json'))['payload'];check(pr['summary']==a and a['arithmetic_verified'],'unverified input panel');b=pr['raw']
            h,D,W,DE,c,ref,M,sv,cost=v.geometry(r,raw);X,Y,_=v.phys.states(b['panel'],h,D,cost,v.CFG,r['cap']);check(len(X)==2*v.BUDGET and np.array_equal(DE,b['decoder_columns']),'panel mismatch')
            z,e=v.phys.affine_enclosure(X,ref,W);check(np.array_equal(z,b['active_delta']) and np.array_equal(e,b['active_error']),'active interval mismatch')
            _,H=v.phys.squared_interval(X);A=v.metric.behavior_lower(Y);R=v.metric.reconstruction_upper(z,e,DE)
            g=a['gains']['fixed_500'];L=float(up(g['L']));K=float(up(g['K']));res=dict(status='ok',tolerances={})
            for ep in EPS:
                lo,hi=intervals(A,R,H,L,K,ep);d=compare(lo,hi,mp['cells']);d['topology_excluded']=g['direct'][str(ep)];d['topology_exact5']=d['topology_excluded'] and g['upper_dimension']==5;d['gram_exact5']=(d['local'] or d['global_compression']) and g['upper_dimension']==5;res['tolerances'][str(ep)]=d
                check(not(d['status']=='all_rank_pair_contradiction' and g['upper_dimension']==5),'pair contradiction conflicts with upper certificate')
            atomic(p,dict(link=link,result=res,sha256=digest(res)));records[rid]=res;new+=1;print(rid,[(ep,d['topology_excluded'],d['local'],d['global_compression']) for ep,d in res['tolerances'].items()],flush=True)
    complete=len(records)==128;counts={}
    for ep in EPS:
        tab=Counter()
        for r in records.values():
            if r['status']!='ok':continue
            d=r['tolerances'][str(ep)];t=d['topology_excluded'];g=d['local'] or d['global_compression'];tab.update(['completed',('both' if t and g else 'topology_only' if t else 'gram_only' if g else 'neither')]);tab['local']+=int(d['local']);tab['global_compression']+=int(d['global_compression']);tab['all_rank_pair_contradiction']+=int(d['status']=='all_rank_pair_contradiction')
        counts[str(ep)]=dict(tab)
    # Keep bulky integer witnesses in per-panel files, not duplicated in aggregate.
    brief={k:{'status':r['status'],**({'reference_status':r['reference_status']} if 'reference_status' in r else {}),**({'tolerances':{ep:{a:b for a,b in d.items() if a!='global_witness'} for ep,d in r['tolerances'].items()}} if r['status']=='ok' else {})} for k,r in records.items()}
    atomic(out/'summary.json',dict(settings=settings,runner_source=runner_source,hotfix='missing-reference-arms-v1',complete=complete,observed=len(records),counts=counts,rows=brief));print(json.dumps(dict(complete=complete,observed=len(records),counts=counts),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo',action='store_true');p.add_argument('--root');p.add_argument('--output',default='runs/v70_gram_audit_67');p.add_argument('--limit',type=int,default=0);a=p.parse_args();check(a.limit>=0,'limit')
    if a.demo or not a.root:print(json.dumps(octagon_demo(),indent=2))
    else:real_audit(a.root,a.output,a.limit)
if __name__=='__main__':main()
