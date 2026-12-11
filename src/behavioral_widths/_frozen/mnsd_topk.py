"""Fixed TopK-region donor pair LP with lazy ranking constraints (NumPy/SciPy)."""
import numpy as np
from scipy.optimize import linprog

def support(z,k):
    return np.argsort(-z,kind='stable')[:k]

def solve(z,B,S,selected,g,rho,cost,cap,mode='pair',lock=True,max_rounds=128,tol=1e-8,clearance=0.):
    """z: preactivation at anchor; B: feature x donor differences. g: donor objective.
    Objective max g@(x-y). Fixed support S, selected feature equality. Upper is
    relaxed LP optimum (numerical, first order only); interrupted runs not certified.
    """
    z=np.asarray(z,dtype=float); B=np.asarray(B,dtype=float); g=np.asarray(g,dtype=float)
    S=np.asarray(S,dtype=int); selected=np.asarray(selected,dtype=int); n=len(g)
    outside=np.setdiff1d(np.arange(len(z)),S); A=B[selected]
    # SVD row compression, retain rank using explicit numerical tolerance.
    if len(A):
        _,s,v=np.linalg.svd(A,full_matrices=False); A=v[s>max(1e-12,1e-11*s[0])]
    E=np.c_[A,-A] if len(A) else None
    rows=[np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)],np.r_[cost,np.zeros(n)],np.r_[np.zeros(n),cost]]
    rhs=[rho,rho,cap,cap]; bounds=[(0,0) if mode=='anchor' and i>=n else (0,None) for i in range(2*n)]
    cuts=set(); attempts=0; last=None
    for it in range(max_rounds+1):
        M=np.asarray(rows); b=np.asarray(rhs); scale=np.maximum(1,np.maximum(np.abs(M).max(1),np.abs(b)))
        r=None
        for method,presolve in [('highs',True),('highs-ds',False),('highs-ipm',False)]:
            attempts+=1
            try:
                r=linprog(np.r_[-g,g],A_ub=M/scale[:,None],b_ub=b/scale,A_eq=E,b_eq=np.zeros(len(A)) if len(A) else None,bounds=bounds,method=method,options={'presolve':presolve})
            except (ValueError,RuntimeError):continue
            if r.success:break
        if r is None or not r.success:
            return {'status':'solver_unresolved','calls':attempts,'cuts':len(cuts),'message':str(getattr(r,'message','exception'))}
        x,y=r.x[:n],r.x[n:]; primal=float(g@(x-y))
        # Any nonnegative inequality multipliers give a bound after residual correction
        # using the two donor-mass caps. Numerical, not interval arithmetic.
        u=np.maximum(0.,-r.ineqlin.marginals/scale); lam=-r.eqlin.marginals if E is not None else np.empty(0)
        residual=np.r_[g,-g]-M.T@u-(E.T@lam if E is not None else 0.)
        upper=float(b@u+rho*max(0.,float(residual[:n].max()))+(0. if mode=='anchor' else rho*max(0.,float(residual[n:].max()))));last=(x,y,upper)
        violations=[]; worst=0.
        if lock and len(outside):
            for side,vv in enumerate((x,y)):
                zz=z+B@vv; i=int(S[np.argmin(zz[S])]); j=int(outside[np.argmax(zz[outside])]); gap=float(zz[j]-zz[i]+clearance); worst=max(worst,gap)
                if gap>tol*max(1.,abs(zz[i]),abs(zz[j])):violations.append((side,i,j))
        err=float(np.max(np.abs(B[selected]@(x-y)),initial=0));
        feasible=(min(x.min(),y.min())>=-1e-8 and np.max(M@r.x-b)<=1e-6 and err<=1e-6*max(1.,float(np.max(np.abs(z[selected]),initial=0))))
        if not violations and feasible:
            return {'status':'optimal_numerical','x':x.tolist(),'y':y.tolist(),'linear_upper':upper,'linear_primal':primal,'linear_duality_gap':upper-primal,'calls':attempts,'cuts':len(cuts),'rounds':it,'score_error':err,'ranking_violation':worst,'rank':len(A)}
        new=[q for q in violations if q not in cuts]
        if it==max_rounds or not new:break
        for side,i,j in new:
            cuts.add((side,i,j)); a=B[j]-B[i]; rows.append(np.r_[a,np.zeros(n)] if side==0 else np.r_[np.zeros(n),a]);rhs.append(z[i]-z[j]-clearance)
    return {'status':'cut_limit_or_residual','calls':attempts,'cuts':len(cuts),'linear_upper_relaxation':last[2] if last else None}

def dense_reference(z,B,S,selected,g,rho,cost,cap):
    n=len(g); rows=[]; rhs=[]
    for side in (0,1):
        for i in S:
            for j in np.setdiff1d(np.arange(len(z)),S):
                a=B[j]-B[i]; rows.append(np.r_[a,np.zeros(n)] if side==0 else np.r_[np.zeros(n),a]);rhs.append(z[i]-z[j])
    rows.extend([np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)],np.r_[cost,np.zeros(n)],np.r_[np.zeros(n),cost]]);rhs.extend([rho,rho,cap,cap]); A=B[selected]
    return linprog(np.r_[-g,g],A_ub=rows,b_ub=rhs,A_eq=np.c_[A,-A] if len(A) else None,b_eq=np.zeros(len(A)) if len(A) else None,bounds=(0,None),method='highs')
