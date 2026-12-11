#!/usr/bin/env python3
"""Finite vector W0 pilot: SOCP candidate generation, exact rational witness checks.
Default SciPy polyhedral outer approximation; optional CVXPY/Clarabel actual SOCP.
No model inference. Original V70/V71/V72 sources and inputs remain read-only.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, json, math, hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from itertools import combinations

Q=10**16
V71_SHA='6ea6c16bc8052dbfdfaa22e957b939fa6a5403c2749a357e12d324cfa5222ad7'
V71_SRC='4131cd61c2a074b4607ac375e27f3a9a19fec7469ce99cba5013274f1a4833a4'
V72_SHA='bf24391b7fcb0ded6e810f60fa307ab75c6087f8520b33584d514375340ecd7d'
V72_SRC='0bcd8618a3914cd7b871c75a5e0e038411ad2abbf690f102ff02409764a9b9a1'
KEYS=[f'{f}/{i:03d}' for f in ('llama','qwen') for i in (0,8,16,24)]
REPS=['constant','identity','sae']+[f'{a}_{r}' for r in (5,8,15) for a in ('pca','random','supervised')]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fr(x):return F(float(x))
def norm_up(v):
    s=sum((a*a for a in v),F(0)); n=s.numerator*Q*Q; d=s.denominator
    z=math.isqrt(n//d)
    return F(z+(z*z*d<n),Q)
def diff(a,b):return [x-y for x,y in zip(a,b)]
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def centered(Y):
    # Exact centered 16 logits, translated by the first centered row.
    yy=[[fr(x) for x in r] for r in Y]; yy=[[x-sum(r)/len(r) for x in r] for r in yy];return [diff(r,yy[0]) for r in yy]
def edges(n):return list(combinations(range(n),2))
def exact_bounds(y,lo,hi,pred,flows):
    """y, lo, hi, pred, flows contain Fractions; all certificates independent of solver status.
    lo/hi are bounds on K*d_S, indexed in lexicographic edge order.
    """
    n=len(y);m=len(y[0]);es=edges(n)
    if len(lo)!=len(es) or len(hi)!=len(es) or len(flows)!=len(es) or len(pred)!=n:raise ValueError('shape')
    if any(not 0<=a<=b for a,b in zip(lo,hi)):raise ValueError('distance envelope')
    if any(len(r)!=m for r in list(y)+list(pred)+list(flows)):raise ValueError('dimension')
    # Collapse connected zero-lower-distance groups; then contract all predictions
    # by one exact rational factor so every positive-lower-distance edge is feasible.
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for (i,j),c in zip(es,lo):
        if c==0:parent[root(j)]=root(i)
    p=[pred[root(i)] for i in range(n)];p=[diff(r,p[0]) for r in p]
    s=F(1)
    for (i,j),c in zip(es,lo):
        d=norm_up(diff(p[i],p[j]));
        if d:s=min(s,c/d)
    p=[[s*x for x in r] for r in p]
    # Translation does not affect Lipschitz constraints. Restore the candidate's offset.
    p=[[x+a for x,a in zip(r,pred[0])] for r in p]
    for (i,j),c in zip(es,lo):
        d=diff(p[i],p[j]);assert dot(d,d)<=c*c
    upper=max(norm_up(diff(a,b)) for a,b in zip(p,y))
    # Always-valid dual flow inequality; divergence computed exactly.
    b=[[F(0)]*m for _ in range(n)];cost=F(0)
    for (i,j),c,f in zip(es,hi,flows):
        b[i]=[a+x for a,x in zip(b[i],f)];b[j]=[a-x for a,x in zip(b[j],f)];cost+=c*norm_up(f)
    den=sum(map(norm_up,b));num=sum(dot(a,z) for a,z in zip(b,y))-cost
    lower=max(F(0),num/den) if den else F(0)
    if lower>upper:raise ValueError('inverted certificate')
    return lower,upper,s

def candidate_lp(y,c,rounds=12):
    """Outer-approximation LPs for SOCP. LP dual flows propose rigorous lower witnesses."""
    n,m=y.shape;es=edges(n);cuts=[];nv=n*m+1
    def add(k,u):
        u=np.asarray(u,float);norm=np.linalg.norm(u)
        if norm>1e-15:cuts.append((k,u/norm))
    for i in range(n):
        for u in np.eye(m):add(i,u);add(i,-u)
    for e,(i,j) in enumerate(es):add(n+e,y[i]-y[j])
    last=None
    for it in range(rounds):
        rr=[];cc=[];vv=[];rhs=[]
        for row,(k,u) in enumerate(cuts):
            if k<n:
                rr.extend([row]*(m+1));cc.extend(list(range(k*m,(k+1)*m))+[nv-1]);vv.extend(u.tolist()+[-1.]);rhs.append(float(u@y[k]))
            else:
                i,j=es[k-n];rr.extend([row]*(2*m));cc.extend(list(range(i*m,(i+1)*m))+list(range(j*m,(j+1)*m)));vv.extend(u.tolist()+(-u).tolist());rhs.append(c[k-n])
        A=coo_matrix((vv,(rr,cc)),shape=(len(rhs),nv)).tocsr();obj=np.zeros(nv);obj[-1]=1
        res=linprog(obj,A_ub=A,b_ub=rhs,bounds=[(None,None)]*(nv-1)+[(0,None)],method='highs',options={'time_limit':60.})
        if not res.success:break
        x=res.x[:-1].reshape(n,m);f=np.zeros((len(es),m))
        for (k,u),lam in zip(cuts,res.ineqlin.marginals):
            if k>=n:f[k-n]+=-lam*u
        last=(x,f,dict(backend='scipy-lp-outer',rounds=it+1,cuts=len(cuts),candidate_objective=float(res.fun)))
        old=len(cuts)
        for i,z in enumerate(x-y):
            if np.linalg.norm(z)>res.x[-1]+1e-8:add(i,z)
        for e,(i,j) in enumerate(es):
            z=x[i]-x[j]
            if np.linalg.norm(z)>c[e]+1e-8:add(n+e,z)
        if old==len(cuts):break
    if last is None:return np.broadcast_to(y.mean(0),y.shape).copy(),np.zeros((len(es),m)),dict(backend='scipy-lp-outer',status='no_candidate')
    return last

def candidate_socp(y,c):
    import cvxpy as cp
    n,m=y.shape;es=edges(n);i,j=np.array(es).T
    x=cp.Variable((n,m));t=cp.Variable(nonneg=True)
    e=cp.SOC(c,x[i]-x[j],axis=1)
    problem=cp.Problem(cp.Minimize(t),[cp.SOC(cp.multiply(np.ones(n),t),x-y,axis=1),e]);problem.solve(solver='CLARABEL')
    if x.value is None or e.dual_value is None or e.dual_value[1] is None:raise RuntimeError('SOCP candidate unavailable: '+str(problem.status))
    # Cone dual sign: Lagrangian term -<dual, (c, x_i-x_j)>.
    f=-np.asarray(e.dual_value[1],float).reshape(len(es),m)
    return x.value,f,dict(backend='cvxpy-clarabel',status=problem.status,candidate_objective=float(problem.value))


def solve(y,lo,hi,backend='lp',rounds=12):
    """Numerical candidates only; exact arithmetic for final bracket."""
    scale=max(float(max(norm_up(r) for r in y)),1e-12);yn=np.array(y,float)/scale;c=np.array(lo,float)/scale
    x,f,meta=candidate_socp(yn,c) if backend=='socp' else candidate_lp(yn,c,rounds)
    pred=[[fr(v) for v in r] for r in x*scale];flows=[[fr(v) for v in r] for r in f]
    l,u,s=exact_bounds(y,lo,hi,pred,flows)
    return dict(lower_rational=str(l),upper_rational=str(u),lower=float(np.nextafter(float(l),-np.inf)) if l else 0.,upper=float(np.nextafter(float(u),np.inf)) if u else 0.,repair_scale=str(s),candidate=meta,pred=[[str(v) for v in r] for r in pred],flows=[[str(v) for v in r] for r in flows])

def run(a):
    import mnsd_repbenchmark71 as b
    import mnsd_behavior72 as beh
    v,ar,phys,batch,metric=b.v,b.ar,b.phys,b.batch,b.metric
    root=Path(a.root);r71=Path(a.root71);r72=Path(a.root72);out=Path(a.output).resolve()
    if any(p.resolve()==out or p.resolve() in out.parents for p in (root,r71,r72)):raise ValueError('output inside frozen tree')
    out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');v.validate(m);assert m['manifest_sha256']==b.EXPECTED and v.hashes()==m['code_hashes']
    assert metric.sha(root/'summary.json')==b.SOURCE_SUMMARY and metric.sha(r71/'summary.json')==V71_SHA and metric.sha(b.__file__)==V71_SRC and metric.sha(beh.__file__)==V72_SRC
    s71=batch.load(r71/'summary.json');s72=batch.load(r72/'summary.json');assert metric.sha(r72/'summary.json')==V72_SHA and s71['complete'] and s72['complete'] and s72['settings']['v71_summary']==V71_SHA
    st=s71['settings'];assert st==batch.load(r71/'settings.json');old=v.load_rows(root,m,False);assert old==batch.load(root/'summary.json')['rows']
    keys=KEYS[:a.limit] if a.limit else KEYS
    settings=dict(source=sha(__file__),source72=metric.sha(r72/'summary.json'),source71=V71_SHA,keys=KEYS,pairs=a.pairs,beta=2.,backend=a.backend,rounds=a.rounds,representations=REPS,domain='neutral',scope='fixed index subsample, not full-panel upper bounds')
    sp=out/'settings.json'
    if sp.exists():assert batch.load(sp)==settings,'settings changed; use new output directory'
    else:batch.atomic(sp,settings)
    results={}
    for k in keys:
        dest=out/(k.replace('/','_')+'.json')
        if dest.exists():
            packet=batch.load(dest);assert packet['sha256']==batch.digest(packet['payload']) and packet['settings_sha']==batch.digest(settings);results[k]=packet['payload']['summary'];continue
        if s71['rows'][k]['neutral']['status']!='ok':results[k]=dict(status='ineligible');continue
        for name in ('neutral_result.json','fit.json','neutral_design.json','neutral_measure.json'):
            assert metric.sha(r71/k/name)==s72['settings']['v71_dependencies'][k+'/'+name]
        row=old[k];folder=root/k;r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=b.context_reference(folder,row)
        fit,_=beh.get_fit(r71,k,row,st,s71)
        X,Y,native,*_=beh.cached_data('neutral',folder,r71/k,row,r,raw,h,D,W,DE,ref,M,cost,st,k)
        p=np.arange(0,len(X)//2,len(X)//2//a.pairs)[:a.pairs];idx=np.column_stack((2*p,2*p+1)).ravel();X=X[idx];Y=Y[idx];y=centered(Y);Hlo,Hhi=phys.squared_interval(X);A,Ah=b.behavior_intervals(Y);es=edges(len(X));ii,jj=np.array(es).T
        R={'constant':(np.zeros_like(A),np.zeros_like(A)),'identity':(np.maximum(0,ar.down(np.sqrt(Hlo))),ar.up(np.sqrt(Hhi)))}
        if native is not None:R['sae']=tuple(z[np.ix_(idx,idx)] for z in native)
        for name,U in fit.items():
            for rank in (5,8,15):
                if rank<=U.shape[1]:R[f'{name}_{rank}']=b.linear_distances(X,U[:,:rank])[:2]
        rr={};w={};K=F(2)*fr(r['L0'])
        for name in REPS:
            if name not in R:continue
            rl,rh=R[name];lo=[K*fr(z) for z in rl[ii,jj]];hi=[K*fr(z) for z in rh[ii,jj]]
            base=b.width0(A,Ah,rl,rh,Hhi,r['L0'],2.)
            # If original bracket is exactly zero, no optimizer needed.
            if base['upper']==0:rr[name]=dict(old_lower=0.,old_upper=0.,lower=0.,upper=0.,method='original_exact_zero');continue
            cert=solve(y,lo,hi,a.backend,a.rounds);l=max(base['lower'],cert['lower']);u=min(base['upper'],cert['upper']);assert l<=u
            rr[name]=dict(old_lower=base['lower'],old_upper=base['upper'],lower=l,upper=u,method=cert['candidate'],gap=u-l)
            w[name]=dict(lo=list(map(str,lo)),hi=list(map(str,hi)),certificate=cert)
            print(k,name,rr[name],flush=True)
        def orders(pre):return [[a,b] for a in rr for b in rr if a!=b and rr[a][pre+'upper']<rr[b][pre+'lower']]
        result=dict(status='ok',states=len(X),indices=idx.tolist(),representations=rr,old_order=orders('old_'),new_order=orders(''),new_strict_orders=[x for x in orders('') if x not in orders('old_')])
        payload=dict(summary=result,raw=dict(y=[[str(v) for v in z] for z in y],witnesses=w));batch.atomic(dest,dict(payload=payload,sha256=batch.digest(payload),settings_sha=batch.digest(settings)));results[k]=result
        batch.atomic(out/'summary.json',dict(settings=settings,complete=len(results)==len(KEYS),rows=results))
    batch.atomic(out/'summary.json',dict(settings=settings,complete=len(results)==len(KEYS),rows=results))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v70_prospective_67');p.add_argument('--root71',default='runs/v71_repbenchmark_67');p.add_argument('--root72',default='runs/v72_behavior_67');p.add_argument('--output',default='runs/v71_socp_pilot_67');p.add_argument('--pairs',type=int,choices=[8,16,32,64,128],default=16);p.add_argument('--backend',choices=['lp','socp'],default='lp');p.add_argument('--rounds',type=int,default=12);p.add_argument('--limit',type=int,default=0);p.add_argument('--demo',action='store_true');p.add_argument('--verify',type=Path);a=p.parse_args()
    if a.demo:
        y=[[F(0),F(0)],[F(1),F(0)],[F(1,2),F(8660254037844386,10**16)]];r=solve(y,[F(0)]*3,[F(0)]*3,a.backend,a.rounds);print(json.dumps({k:v for k,v in r.items() if k not in ('pred','flows')},indent=2));return
    if a.verify:
        packet=json.loads(a.verify.read_text());p=packet['payload'];assert packet['sha256']==hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'receipt mismatch';y=[[F(x) for x in r] for r in p['raw']['y']];n=0
        for name,w in p['raw']['witnesses'].items():
            c=w['certificate'];l,u,s=exact_bounds(y,list(map(F,w['lo'])),list(map(F,w['hi'])),[[F(x) for x in z] for z in c['pred']],[[F(x) for x in z] for z in c['flows']]);assert str(l)==c['lower_rational'] and str(u)==c['upper_rational'] and str(s)==c['repair_scale'];n+=1
        print('Exact witness checks:',n,'(conditional on saved distance envelopes)');return
    run(a)
if __name__=='__main__':main()
