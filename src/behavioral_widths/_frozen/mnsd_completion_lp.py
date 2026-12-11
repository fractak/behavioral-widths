import numpy as np
from scipy.optimize import linprog

def decision_lp(z,B,S,g,b,rho,cost,cap,clear=1e-5,max_rounds=128,extra=None):
    """max t s.t. b+g*x>=t, b+g*y<=-t, shared code, common support.
    Linearized model only. H bounds t at some optimum; numerical dual bound.
    """
    z=np.asarray(z,float);B=np.asarray(B,float);S=np.asarray(S,int);g=np.asarray(g,float);cost=np.asarray(cost,float); n=len(g)
    A=B[S]; A=np.vstack([A,np.asarray(extra,float).reshape(-1,n)]) if extra is not None else A; _,s,v=np.linalg.svd(A,full_matrices=False); A=v[s>max(1e-12,1e-11*s[0])] if len(s) else np.empty((0,n))
    E=np.c_[A,-A,np.zeros(len(A))]; outside=np.setdiff1d(np.arange(len(z)),S)
    H=abs(b)+rho*np.max(np.abs(g))+1.; O=np.zeros(n); I=np.ones(n)
    M=[np.r_[I,O,0],np.r_[O,I,0],np.r_[cost,O,0],np.r_[O,cost,0],np.r_[-g,O,1],np.r_[O,g,1]]; rhs=[rho,rho,cap,cap,b,-b]
    c=np.r_[O,O,1.]; cuts=set(); calls=0
    for it in range(max_rounds+1):
        R=np.asarray(M); u=np.asarray(rhs); scale=np.maximum(1,np.maximum(np.abs(R).max(1),np.abs(u))); r=None
        for meth,pre in [('highs',True),('highs-ds',False),('highs-ipm',False)]:
            calls+=1
            try:r=linprog(-c,A_ub=R/scale[:,None],b_ub=u/scale,A_eq=E if len(E) else None,b_eq=np.zeros(len(E)) if len(E) else None,bounds=[(0,None)]*(2*n)+[(-H,H)],method=meth,options={'presolve':pre})
            except (ValueError,RuntimeError):continue
            if r.success:break
        if r is None or not r.success:return dict(status='solver_unresolved',calls=calls,cuts=len(cuts),message=str(getattr(r,'message','exception')))
        x,y=r.x[:n],r.x[n:2*n]; t=float(r.x[-1]); mult=np.maximum(0.,-r.ineqlin.marginals/scale); lam=-r.eqlin.marginals if len(E) else np.empty(0); res=c-R.T@mult-E.T@lam
        upper=float(u@mult+rho*(max(0.,res[:n].max())+max(0.,res[n:2*n].max()))+H*abs(res[-1]))
        bad=[]
        for side,q in enumerate((x,y)):
            if not len(outside):continue
            zz=z+B@q; i=int(S[np.argmin(zz[S])]);j=int(outside[np.argmax(zz[outside])]);
            if zz[j]-zz[i]+clear>1e-8*max(1.,abs(zz[i]),abs(zz[j])):bad.append((side,i,j))
        err=float(np.max(np.abs(B[S]@(x-y)),initial=0)); exerr=float(np.max(np.abs(np.asarray(extra)@(x-y)),initial=0)) if extra is not None else 0.
        if not bad and np.max(R@r.x-u)<=1e-6 and min(x.min(),y.min())>=-1e-8 and exerr<=1e-7 and err<=1e-6*max(1.,np.max(np.abs(z[S]),initial=0)):
            return dict(status='optimal_numerical',x=x.tolist(),y=y.tolist(),linear_primal=t,linear_upper=upper,linear_duality_gap=upper-t,cuts=len(cuts),calls=calls,score_error=err,extra_error=exerr,rank=len(A))
        new=[p for p in bad if p not in cuts]
        if not new or it==max_rounds:break
        for side,i,j in new:
            cuts.add((side,i,j));row=B[j]-B[i];M.append(np.r_[row,O,0] if side==0 else np.r_[O,row,0]);rhs.append(z[i]-z[j]-clear)
    return dict(status='cut_limit_or_residual',calls=calls,cuts=len(cuts))

