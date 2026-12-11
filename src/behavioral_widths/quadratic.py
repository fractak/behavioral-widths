"""Exact sufficient lower bound for a quadratic over a simplex.
Given an entrywise lower symmetric matrix, a rational simplex point, and a
nonpositive tangent eigenvalue lower witness, verify the bound independently.
Does not validate topology, distances or upstream neural measurements.
"""
from fractions import Fraction as F

def positive_definite(a):
    a=[list(map(F,r)) for r in a]
    for k in range(len(a)):
        p=a[k][k]
        if p<=0:return False
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                a[i][j]-=a[i][k]*a[k][j]/p
    return True

def simplex_lower(matrix,weights,lambda_lower):
    a=[list(map(F,r)) for r in matrix];v=list(map(F,weights));l=F(lambda_lower);n=len(v)
    if n<2 or len(a)!=n or any(len(r)!=n for r in a) or any(a[i][j]!=a[j][i] for i in range(n) for j in range(n)) or min(v)<0 or sum(v)!=1 or l>0:raise ValueError('invalid symmetric matrix/simplex witness')
    # E = [I; -1^T]. Strict PD of E^T(A-lI)E implies a valid tangent lower bound.
    h=[[a[i][j]-a[i][-1]-a[-1][j]+a[-1][-1]-l*(1+(i==j)) for j in range(n-1)] for i in range(n-1)]
    if not positive_definite(h):raise ValueError('tangent lower bound not verified (strict PD required)')
    av=[sum(x*y for x,y in zip(r,v)) for r in a]
    return 2*min(av)-sum(x*y for x,y in zip(v,av))+l*(1+sum(x*x for x in v)-2*min(v))
