"""Extracted from the frozen vector-width pilot; numerical candidates and exact witness checks."""
import math
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
Q=10**16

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
