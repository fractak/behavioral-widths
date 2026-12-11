"""Exact rational replay of the paper's five-dimensional leakage example.
The cross-polytope boundary has 32 sign facets; antipodal pairing leaves 16.
This checks the finite algebra, not measured neural distances.
"""
from fractions import Fraction as F
from itertools import product
from behavioral_widths.quadratic import simplex_lower


def check():
    n = 5
    signs = set(product((-1, 1), repeat=n))
    reps = sorted(t for t in signs if t[0] == 1)
    assert len(reps) == 16
    assert set(reps) | {tuple(-x for x in t) for t in reps} == signs
    K, L, eps = F(1, 200), F(6, 5), F(1, 1000)
    # h_i^+ = sign_i e_i; h_i^- = -h_i^+. Distances depend only on i=j.
    assert F(7, 5)**2 <= 2
    margins = []
    for facet in reps:
        vertices = [tuple(s * int(i == j) for j in range(n)) for i,s in enumerate(facet)]
        sq = lambda a,b: sum((x-y)**2 for x,y in zip(a,b))
        A = [[F(2) if i == j else F(7,5) for j in range(n)] for i in range(n)]
        D = [[F(i != j) for j in range(n)] for i in range(n)]
        B = [[F(sq(vertices[i], vertices[j])) for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                assert A[i][j]**2 <= sq(vertices[i], tuple(-x for x in vertices[j]))
        M = [[max(F(0), A[i][j]-K*D[i][j]-2*eps)**2-L**2*B[i][j]
              for j in range(n)] for i in range(n)]
        q = simplex_lower(M, [F(1,n)]*n, F(0))
        assert q == F(1169,25000) > 0
        margins.append(q)
    assert L >= 1  # identity projection/decoder gives the upper witness
    return {'facet_orbits': len(margins), 'minimum_rational': str(min(margins)),
            'rank4_excluded_at': str(eps), 'rank5_identity_upper': True}

if __name__ == '__main__':
    print(check())
