"""Finite Euclidean W0 with exact rational input and witness arithmetic.

Inputs are Python integers, rational strings, Fractions or binary floats. Floats
mean their exact binary value. Euclidean representation coordinates are required
for the Kirszbraun sufficiency interpretation. All guarantees concern finite
recorded labels, not unknown neural-model outputs or generalization.
"""
from fractions import Fraction as F
from math import isqrt
from itertools import combinations
from . import _vector as impl


def _matrix(rows):
    rows = [[F(x) for x in row] for row in rows]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError('expected nonempty rectangular coordinates')
    return rows


def _distance(a,b):
    q = sum((x-y)**2 for x,y in zip(a,b))
    scale = 10**16
    n,d = q.numerator*scale**2,q.denominator
    k = isqrt(n//d)
    return F(k,scale), F(k+(k*k*d<n),scale)


def _input(S,Y,K):
    s,y = _matrix(S),_matrix(Y)
    k=F(K)
    if len(s)!=len(y) or k<0: raise ValueError('row count or negative gain')
    lo,hi=[],[]
    for i,j in combinations(range(len(s)),2):
        a,b=_distance(s[i],s[j]);lo.append(k*a);hi.append(k*b)
    return y,lo,hi


def scalar_width(S, labels, K):
    """Certified interval for exact scalar minimax Lipschitz regression.
    Pairwise formula is exact for scalar labels; only distance enclosure adds gap.
    """
    y,lo,hi=_input(S,[[v] for v in labels],K)
    gaps=[abs(y[i][0]-y[j][0]) for i,j in combinations(range(len(y)),2)]
    l=max([F(0)]+[(a-b)/2 for a,b in zip(gaps,hi)])
    u=max([F(0)]+[(a-b)/2 for a,b in zip(gaps,lo)])
    return {'lower_rational':str(l),'upper_rational':str(u)}


def vector_width(S, labels, K, *, rounds=12, backend='lp'):
    """Generate and certify a W0 bracket, not necessarily a converged optimum.

    The exact optimization target is an SOCP. LP or optional conic solvers propose
    candidates. Rational primal repair and dual-flow inequalities certify bounds.
    """
    y,lo,hi=_input(S,labels,K)
    if backend not in ('lp','socp') or rounds<1: raise ValueError('invalid solver')
    if len(y)==1:
        return {'lower_rational':'0','upper_rational':'0','lower':0.,'upper':0.,'pred':[[str(x) for x in y[0]]],'flows':[],'repair_scale':'1'}
    return impl.solve(y,lo,hi,backend,rounds)


def verify_vector_witness(S, labels, K, witness):
    """Recompute the bracket from predictions and edge flows; ignores solver status."""
    y,lo,hi=_input(S,labels,K)
    l,u,s=impl.exact_bounds(y,lo,hi,_matrix(witness['pred']),[[F(v) for v in r] for r in witness['flows']])
    if (l,u)!=(F(witness['lower_rational']),F(witness['upper_rational'])): raise ValueError('witness bracket mismatch')
    return {'lower_rational':str(l),'upper_rational':str(u),'repair_scale':str(s)}
