#!/usr/bin/env python3
"""CPU illustration of the cross-polytope analytical separation.

Checks every subset (size >=2), using unguarded versions of the v66
midpoint/Frobenius spectral and equal/nearest-neighbor packing tests.
Floating-point illustrations, not interval certificates; see analytical proof.
Requires NumPy. Default n=5 (1013 subsets per case).
"""
import argparse
import itertools
import json
import math
import numpy as np


def check(n, L2, leak=0., eps=0.):
    k=n-1
    L=math.sqrt(L2)
    X=np.concatenate((np.eye(n),-np.eye(n)))
    axis=np.tile(np.arange(n),2)
    U=np.sum((X[:,None]-X[None,:])**2,axis=-1)
    lower=np.maximum(0.,np.sqrt(U)-leak*(axis[:,None]!=axis[None,:])-2*eps)/L
    d=max(0.,2-2*eps)**2
    o=max(0.,math.sqrt(2)-leak-2*eps)**2-2*L2
    q=min(d,(d+(n-1)*o)/n)
    best=dict(spectral_gap=-math.inf,packing_moment=-math.inf,packing_volume=-math.inf)
    subsets=0
    for m in range(2,2*n+1):
        for ids in itertools.combinations(range(2*n),m):
            subsets+=1
            ix=np.ix_(ids,ids)
            hi,ell=U[ix],lower[ix]
            lo=ell**2
            assert np.all(lo<=hi+1e-12)
            mid=(hi+lo)/2
            G=-.5*(mid-mid.mean(0)-mid.mean(1)[:,None]+mid.mean())
            eig=np.linalg.eigvalsh(G)
            pos=np.maximum(eig,0.)
            gap=math.sqrt(float(np.sum(np.minimum(eig,0.)**2)+np.sum(pos[:-k]**2)))-np.linalg.norm(hi-lo,'fro')/4
            best['spectral_gap']=max(best['spectral_gap'],float(gap))
            nn=np.where(np.eye(m,dtype=bool),np.inf,ell).min(1)
            if nn.min()<=0: continue
            for radii in (np.full(m,nn.min()/2),nn/2):
                vol=radii**k
                w=vol/vol.sum()
                var=w@hi@w/2
                moment=math.sqrt(max(0.,k/(k+2)*(vol.sum()**(2/k)-w@(radii*radii))/var))
                volume=2*(vol.sum()**(1/k)-radii.max())/math.sqrt(hi.max())
                best['packing_moment']=max(best['packing_moment'],moment)
                best['packing_volume']=max(best['packing_volume'],volume)
    return dict(n=n,k=k,L2=L2,L=L,leak=leak,epsilon=eps,subsets=subsets,topological_minimum=q,**best,topology_excludes=bool(q>0),spectral_excludes=bool(best['spectral_gap']>0),packing_excludes=bool(max(best['packing_moment'],best['packing_volume'])>1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',type=int,default=5,choices=range(4,10))
    a=p.parse_args(); n=a.n
    s=math.sqrt(n*(n+1))
    L2=1.47 if n==5 else ((s+1)/(s-1)+(n+1)/(n-1))/2
    cases=[check(n,L2)]
    if n==5: cases += [check(n,L2,.005,.001),check(n,L2,.005,.005)]
    for c in cases:
        assert c['topology_excludes'] and not c['spectral_excludes'] and not c['packing_excludes'],c
    print(json.dumps(cases,indent=2))

if __name__=='__main__': main()
