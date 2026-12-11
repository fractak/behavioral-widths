#!/usr/bin/env python3
"""Separate-code arithmetic replay of selected V70 raw records.
No frozen MNSD imports. Conditional on recorded support/logits/weights and
standard IEEE binary64 BLAS arithmetic; not independent model inference.
"""
import argparse, hashlib, itertools, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from behavioral_widths.report import digest, require, load
from behavioral_widths.quadratic import positive_definite


def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def hs(x):return hashlib.sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()
def unit(p):
    d=load(p);require(canonical(d['payload'])==d['sha256'],'payload '+str(p));return d

def topology(m):
    v=np.array(m['vertices']);f={tuple(c) for c in itertools.product(*[(2*k,2*k+1) for k in range(5)])}
    require(np.array_equal(v[:10],np.repeat(np.eye(5),2,axis=0)*np.tile([1,-1],5)[:,None]),'initial axes')
    for k,(a,b) in enumerate(m['edges']):
        n=10+2*k;require(0<=a<b<n and a^1!=b,'edge');t=v[a]+v[b];require(np.max(abs(t/np.linalg.norm(t)-v[n]))<1e-13,'direction')
        for i,j,w in [(a,b,n),(a^1,b^1,n+1)]:
            inc={c for c in f if i in c and j in c};require(bool(inc),'missing edge');new={tuple(sorted((set(c)-{u})|{w})) for c in inc for u in (i,j)};require(len(new)==2*len(inc) and not(new&(f-inc)),'split');f=(f-inc)|new
    c={tuple(s) for s in m['cells']};op={tuple(sorted(i^1 for i in s)) for s in c};require(len(c)==len(m['cells']) and not(c&op) and f==c|op,'sphere mismatch');require(np.array_equal(v[::2],-v[1::2]) and len(v)==10+2*len(m['edges']),'antipodes');require(set(range(len(v)))==set(itertools.chain.from_iterable(f)),'unused vertices');require(all(n==2 for n in Counter(x for s in f for x in itertools.combinations(s,4)).values()),'incidence');return len(f)

def states(rows,h,D,cap):
    co=np.array([c for p in rows for c in p['coefficients']]);Y=np.array([y for p in rows for y in p['logits']]);hashes=[s for p in rows for s in p['state_hashes']];X=np.array([(h+c@D).astype(np.float32).astype(float) for c in co]);require([hs(x) for x in X]==hashes and len(set(hashes))==len(hashes),'endpoint hashes');cost=np.linalg.norm(D,axis=1);require(co.min()>=-1e-7 and co.sum(1).max()<=1+1e-7 and (co@cost).max()<=cap+1e-6*max(1,cap) and np.linalg.norm(X-h,axis=1).max()<=cap+1e-5*max(1,cap),'budget');require(all(p['repeat_error']==0 and 0<=p['code_upper']<=1e-5 and 0<=min(p['ref_bounds'])<=max(p['ref_bounds'])<=5e-6 for p in rows),'recorded code checks');return X,Y

def sq(X):
    # Direct differences/squares/sum, generous relative cushion for <=4096 dims.
    require(np.isfinite(X).all() and X.shape[1]<=4096 and np.max(abs(X))<1e100,'range');d=cdist(X,X,'sqeuclidean');lo=np.maximum(0,np.nextafter(d*(1-1e-10)-1e-280,-np.inf));hi=np.nextafter(d*(1+1e-10)+1e-280,np.inf);np.fill_diagonal(lo,0);np.fill_diagonal(hi,0);return np.minimum(lo,lo.T),np.maximum(hi,hi.T)

def outdist(Y):
    z=Y*2**24;require(np.max(abs(z))<2**47 and np.array_equal(z,np.rint(z)),'logit grid');z=z.astype(np.int64);c=z*16-z.sum(1)[:,None];require(np.max(abs(c))<2**53,'center grid');a,b=sq(c.astype(float)/2**28);return np.maximum(0,np.nextafter(np.sqrt(a),-np.inf)),np.nextafter(np.sqrt(b),np.inf)

def spd(a):
    a=[list(map(int,r)) for r in a];prev=1
    for k in range(len(a)):
        p=a[k][k]
        if p<=0:return False
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                q,r=divmod(p*a[i][j]-a[i][k]*a[k][j],prev);require(r==0,'integer division');a[i][j]=q
        prev=p
    return True

def quad(M,w):
    S=10**12;Q=10**9;C=np.floor(np.nextafter((M-1e-11)*S,-np.inf)).astype(np.int64);C=np.minimum(C,C.transpose(0,2,1));require(np.max(abs(C))<2**55,'matrix range');U=np.linalg.qr(np.vstack([np.eye(4),-np.ones(4)]))[0];ev=np.linalg.eigvalsh(U.T@C.astype(float)@U)[:,0];out=[]
    for a,weight,l in zip(C,w,ev):
        require(min(weight)>=0 and abs(sum(weight)-1)<1e-10,'weights');v=[int(math.floor(x*Q)) for x in weight];v[int(np.argmax(weight))]+=Q-sum(v);require(min(v)>=0,'integer weights');a=a.tolist();H=[[a[i][j]-a[i][4]-a[4][j]+a[4][4] for j in range(4)] for i in range(4)];lam=min(0,int(math.floor(l))-1024)
        if not spd([[H[i][j]-lam*(1+(i==j)) for j in range(4)] for i in range(4)]):lam=min(0,min(a[i][i]-sum(abs(a[i][j]) for j in range(5) if i!=j) for i in range(5)))
        av=[sum(x*y for x,y in zip(r,v)) for r in a];num=2*Q*min(av)-sum(x*y for x,y in zip(v,av))+lam*(Q*Q+sum(x*x for x in v)-2*Q*min(v));out.append(num//(Q*Q))
    return np.array(out,dtype=np.int64)

def audit(root,inventory,contexts=None,arms=('sphere','recentered')):
    inv=load(inventory)['trees']['v70_prospective_67']['files'];files=sorted(root.rglob('*.json'))
    for p in files:
        k='runs/v70_prospective_67/'+str(p.relative_to(root));require(digest(p)==inv[k]['sha256'] and p.stat().st_size==inv[k]['bytes'],'inventory '+k)
    m=load(root/'manifest.json');mh=m.pop('manifest_sha256');require(canonical(m)==mh and m['seed']==67 and m['primary']==dict(L_factor=2.,K_factor=500.,epsilon=.001),'manifest');report=dict(scope=__doc__,inventory_matches=len(files),manifest=mh,contexts={})
    for folder in sorted((root/'llama').iterdir()):
        if contexts and folder.name not in contexts:continue
        re,de,rr=[unit(folder/(n+'.json')) for n in ('reference','design','result')];r=re['payload']['summary'];raw=re['payload']['raw'];mesh=de['payload']['raw']['mesh'];facets=topology(mesh);require(canonical(mesh)==de['link']['mesh_sha256']==rr['payload']['summary']['mesh_sha256'],'mesh digest');spec=next(s for s in m['specs'] if s['index']==int(folder.name));require(all(r[k]==v for k,v in spec.items()) and canonical(spec)==re['link']['spec_sha256'],'spec')
        h,D,W,DE=map(np.array,[raw['h'],raw['D'],raw['W'],raw['DE']]);ref=(h+np.array(r['center_coefficients'])@D).astype(np.float32).astype(float);require(hs(h)==raw['anchor_hash'] and [hs(h+d) for d in D]==raw['donor_state_hashes'] and hs(ref)==r['center_hash'],'reference hashes');X0,Y0=states(raw['reference'],h,D,r['cap']);a,b=outdist(Y0);lo,hi=sq(X0);ij=np.triu_indices(len(X0),1);slo=float(np.max(a[ij]/np.sqrt(hi[ij])));shi=float(np.max(b[ij]/np.sqrt(lo[ij])));require(slo<=r['L0']<=shi,'reference scale');ctx=dict(facets=facets,reference_states=len(X0),L0=r['L0'],arms={});report['contexts'][folder.name]=ctx
        for arm in arms:
            p=folder/(arm+'.json');ae=unit(p);s=ae['payload']['summary'];pr=ae['payload']['raw'];require(s==rr['payload']['summary']['arms'][arm] and digest(p)==rr['payload']['summary']['files'][p.name],'result linkage');require(ae['link']['mesh_sha256']==canonical(mesh) and ae['link']['design_sha256']==de['sha256'],'design linkage');X,Y=states(pr['panel'],h,D,r['cap']);require(len(X)==len(mesh['vertices'])==1024 and np.array_equal(np.array(pr['decoder_columns']),DE) and pr['reference_hash']==r['center_hash'],'panel linkage')
            Hlo,Hhi=sq(X);Alo,Ahi=outdist(Y);rad=s['normalization_radius'];Z=np.array(pr['projected_coordinates']);zlo,zhi=sq(Z);ij=np.triu_indices(len(X),1)
            dx=X-ref;z=dx@W.T;ez=(np.abs(dx)@np.abs(W).T)*1e-10+1e-280;rec=z@DE.T;er=(np.abs(z)@np.abs(DE).T)*1e-10+ez@np.abs(DE).T*(1+1e-10)+1e-280;pe=np.linalg.norm(er,axis=1)*(1+1e-10);_,rh=sq(rec);R=np.sqrt(rh)*(1+1e-12)+(pe[:,None]+pe[None,:])*(1+1e-12)
            c=np.array(mesh['cells']);i=c[:,:,None];j=c[:,None,:];B=(Hhi[i,j]+Hhi[i^1,j^1])/2/rad**2*(1+1e-12);contraction=max(1.,float(np.sqrt(np.max(zhi[ij]/Hlo[ij]))*rad*(1+1e-12)));slope=float(np.max(Ahi[ij]/np.sqrt(zlo[ij]))/rad*contraction*(1+1e-12));center=(h+np.array(pr['center'])@D).astype(np.float32).astype(float);M=np.array(r['mode_coefficient_directions']).T;rz=((X-center)/rad)@(D.T@M[:,:5]);require(np.max(abs(rz-Z))<1e-10,'projection replay')
            g=s['gains']['fixed_500'];require(g['scale']==r['L0'] and g['L']==2*r['L0'] and g['K']==500*r['L0'] and g['beta']==500,'primary gain');scale=rad*g['scale'];L=g['L'];alpha=L/g['scale'];beta=g['beta'];w=np.array(pr['weights']['fixed_500']);aa=Alo[i,j^1]/scale*(1-1e-12);rl=R[i,j^1]/rad*(1+1e-12);qs=[]
            for eps in (0.,.001):
                demand=np.maximum(0,aa-beta*rl*(1+1e-12)-2*eps/scale*(1+1e-12));F=demand*demand;F=(F+F.transpose(0,2,1))/2-alpha**2*B*(1+1e-12);qs.append(int(quad(F,w).min()))
            lower=max(0,qs[0]/1e12*scale**2/(4*Ahi[i,j^1].max())*(1-1e-12));res=dict(states=len(X),q_int=qs[0],q_at_001_int=qs[1],raw_lower=lower,upper5=bool(slope<=L),zero_excluded=qs[0]>0,eps001_excluded=qs[1]>0,original_raw=g['raw_lower'],original_zero=g['rank_excluded'],original_eps001=g['direct']['0.001']);require(res['zero_excluded']==res['original_zero'] and res['eps001_excluded']==res['original_eps001'] and res['upper5'],'certificate outcome mismatch');ctx['arms'][arm]=res;print(folder.name,arm,res,flush=True)
    require(bool(report['contexts']),'no contexts');return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--inventory',type=Path,default=Path(__file__).resolve().parents[1]/'data/provenance/inventory.json');p.add_argument('--output',type=Path,required=True);p.add_argument('--context',action='append');p.add_argument('--arm',choices=('sphere','recentered'),action='append');a=p.parse_args();a.output.write_text(json.dumps(audit(a.root,a.inventory,a.context,a.arm or ('sphere','recentered')),indent=2,allow_nan=False)+'\n')
