#!/usr/bin/env python3
"""Post-hoc CPU-only diameter and gain sensitivity audit on recorded prospective panels.
Uses original verified active-score envelopes and same distance/integer routines.
Conditional on recorded measurements/support, standard IEEE arithmetic, and verified
source/record receipts; does not load models or modify experimental inputs.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import numpy as np
from scipy.spatial.distance import cdist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/'src'))
sys.path.insert(0, str(REPO/'src/behavioral_widths/_frozen'))
sys.path.insert(0, str(REPO/'verification'))
import mnsd_review64 as ar
import mnsd_fullmetric66 as metric
from replay_sample import canonical, unit, states, topology, hs

EPS=(0., .0001, .001)
PRIMARY=.001

def require(x,msg):
    if not x: raise ValueError(msg)

def load(p): return json.loads(p.read_text())
def sha(p): return metric.sha(p)
def atomic(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    metric.atomic(p,x)

def physical_hi(X):
    # Same outward bound as the frozen physical replay (direct cdist).
    n=X.shape[1]; g=8*(n+4)*ar.EPS; p=16*(n+4)*ar.TINY
    d=cdist(X,X,'sqeuclidean'); require(np.isfinite(d).all() and g<.01,'physical distances')
    hi=ar.up(ar.up(d+p)/ar.down(1-g)); hi=np.maximum(hi,hi.T);np.fill_diagonal(hi,0.)
    return hi

def diameter(A,D,H,cells,K,L,eps):
    # Squared test 3 a_T^2 > 2 L^2 delta_T^2 (k=4).
    i,j=cells[:,:,None],cells[:,None,:]
    a=np.maximum(0,ar.down(ar.down(A[i,j^1]-ar.up(K*D[i,j^1]))-ar.up(2*eps))).min(axis=(1,2))
    d2=np.maximum(H[i,j],H[i^1,j^1]).max(axis=(1,2))
    lhs=ar.down(3*ar.down(a*a));rhs=ar.up(2*ar.up(ar.up(L*L)*d2));m=ar.down(lhs-rhs)
    return dict(excluded=bool(np.all(m>0)),min_squared_margin=float(m.min()),nonpositive_facets=int((m<=0).sum()))

def gain_interval(q,B,ratio):
    # Certified inner interval on L/L0, not a critical-gain estimate.
    # Every simplex min is >= q_T/10^12 at alpha=2. Increasing alpha
    # reduces it by at most (alpha^2-4)*max_ij B_Tij. Integer comparison
    # with a conservative global B maximum makes a simple exact witness.
    qmin=int(q.min()); bmax=F(float(B.max()));step=10000
    if qmin<=0 or ratio is None or not math.isfinite(ratio):return None
    lo=math.ceil(F(float(ratio))*step)
    if lo>2*step:return None
    def good(n):return F(qmin,ar.S)>(F(n,step)**2-4)*bmax
    l,h=2*step,3*step+1
    while l+1<h:
        m=(l+h)//2
        if good(m):l=m
        else:h=m
    return dict(lower_inclusive=lo/step,upper_inclusive=l/step,projection_ratio_upper=ratio,base_quadratic_lower_int=qmin,global_B_upper=float(bmax),upper_grid_cap=3.,grid_step=1/step,scope='conservative inner interval using saved weights; not maximal')

def panel(folder,arm,row,mesh,ref):
    p=folder/(arm+'.json');env=unit(p);a=env['payload']['summary'];b=env['payload']['raw'];require(a==row['arms'][arm] and a['arithmetic_verified'],'panel summary receipt')
    require(env['link']['mesh_sha256']==canonical(mesh),'panel mesh')
    r,raw=ref['summary'],ref['raw'];h,D,W,DE=map(np.array,[raw['h'],raw['D'],raw['W'],raw['DE']]);X,Y=states(b['panel'],h,D,r['cap']);require(len(X)==len(mesh['vertices'])==1024,'panel size');require(np.array_equal(DE,b['decoder_columns']) and b['reference_hash']==r['center_hash'],'decoder linkage')
    z,e=map(np.array,[b['active_delta'],b['active_error']]);require(z.shape==e.shape and len(z)==len(X) and np.all(e>=0),'active enclosure')
    H=physical_hi(X);A=metric.behavior_lower(Y);R=metric.reconstruction_upper(z,e,DE)
    c=np.array(mesh['cells'],dtype=int);i,j=c[:,:,None],c[:,None,:];rad=a['normalization_radius'];B=np.array(b['B_upper']);expected=ar.up(ar.up(ar.up(H[i,j]+H[i^1,j^1])*.5)/ar.down(rad*rad));require(np.array_equal(B,expected),'B enclosure mismatch')
    g=a['gains']['fixed_500'];L0=r['L0'];require(g['scale']==L0 and g['K']==500*L0 and g['L']==2*L0,'gain mismatch');K,L=g['K'],g['L'];upper=g['upper_dimension']==5
    out=dict(status='ok',upper5=upper,projection=g['projection'],tolerances={})
    for ep in EPS:
        d=diameter(A,R,H,c,K,L,ep);w=bool(g['direct'][str(ep)]);d.update(weighted_excluded=w,weighted_exact5=w and upper,diameter_exact5=d['excluded'] and upper);out['tolerances'][str(ep)]=d
    if out['tolerances'][str(PRIMARY)]['weighted_exact5']:
        aa,rr,_,scale=metric.normalized(A,R,H,rad,L0);aa,rr=aa[i,j^1],rr[i,j^1];w=np.array(b['weights']['fixed_500']);C=ar.matrix_int(aa,rr,B,2.,500.,0.);q=ar.lower(C,w);require(int(q.min())==g['q_int'],'base quadratic receipt mismatch');Ce=ar.matrix_int(aa,rr,B,2.,500.,float(ar.up(PRIMARY/scale)));qe=q-np.max(C-Ce,axis=(1,2));bad=qe<=0
        if np.any(bad):qe[bad]=np.maximum(qe[bad],ar.lower(Ce[bad],w[bad]))
        require(int(qe.min())>0,'primary certificate replay mismatch')
        out['L_factor_interval']=gain_interval(qe,B,g['projection']['ratio_upper']);require(out['L_factor_interval'] is not None,'upper gain mismatch')
    return out

def audit(root,output,sample=False,limit=0):
    root=root.resolve();output=output.resolve();require(root!=output and root not in output.parents,'output must be outside input tree');m=load(root/'manifest.json');mm=dict(m);mh=mm.pop('manifest_sha256');require(canonical(mm)==mh and m['primary']==dict(L_factor=2.,K_factor=500.,epsilon=.001) and m['dimension']==5,'manifest');s=load(root/'summary.json');require(s['complete'] and s['manifest_sha256']==mh and len(s['rows'])==64,'summary')
    rows={};processed=0
    for key,row in sorted(s['rows'].items()):
        folder=root/key
        if sample and not folder.exists():continue
        require(folder.is_dir(),'missing context '+key)
        u=unit(folder/'result.json');require(u['payload']['summary']==row,'result receipt '+key)
        for n,d in row['files'].items():require(sha(folder/n)==d,'file receipt '+key+'/'+n)
        for arm in ('sphere','recentered'):
            rid=key+'/'+arm;a=row.get('arms',{}).get(arm,{});status=a.get('status','not_reference_eligible')
            if status!='ok':rows[rid]=dict(status=status);continue
            if limit and processed>=limit:continue
            ref=unit(folder/'reference.json')['payload'];mesh=unit(folder/'design.json')['payload']['raw']['mesh'];require(canonical(mesh)==row['mesh_sha256'],'mesh receipt')
            # The original completed arithmetic audit certified the topology;
            # replay it independently once per selected context.
            if arm=='sphere' or key+'/sphere' not in rows or rows[key+'/sphere']['status']!='ok':topology(mesh)
            v=panel(folder,arm,row,mesh,ref);rows[rid]=v;processed+=1
            print(rid,[(ep,d['weighted_excluded'],d['excluded']) for ep,d in v['tolerances'].items()],v.get('L_factor_interval',''),flush=True)
    counts={}
    for ep in EPS:
        t=Counter(dict(completed=0,both=0,weighted_only=0,diameter_only=0,neither=0,weighted_exact5=0,diameter_exact5=0))
        for r in rows.values():
            if r['status']!='ok':continue
            d=r['tolerances'][str(ep)];w,b=d['weighted_excluded'],d['excluded'];t['completed']+=1;t['both' if w and b else 'weighted_only' if w else 'diameter_only' if b else 'neither']+=1;t['weighted_exact5']+=int(d['weighted_exact5']);t['diameter_exact5']+=int(d['diameter_exact5'])
        counts[str(ep)]=dict(t)
    complete=len(rows)==128 and processed==118;require(sample or limit or complete,'full cohort incomplete')
    out=dict(scope=__doc__,source_sha256=sha(Path(__file__)),manifest_sha256=mh,summary_sha256=sha(root/'summary.json'),complete_full_cohort=complete,selected_sample=sample,observed_slots=len(rows),completed_panels=processed,counts=counts,rows=rows)
    atomic(output,out);print(json.dumps({k:out[k] for k in ('complete_full_cohort','completed_panels','counts')},indent=2));return out

def self_test():
    # Synthetic diameter-only example: four-dimensional cross-polytope,
    # c_3^2=7/12. For k=4, cross-polytope with identity output.
    X=np.repeat(np.eye(5),2,axis=0)*np.tile([1,-1],5)[:,None];H=cdist(X,X,'sqeuclidean');A=np.sqrt(H);c=np.array([[0,2,4,6,8]]);R=np.zeros_like(A)
    require(diameter(A,R,H,c,0.,1.2,0.)['excluded'],'identity example')
    Y=X.copy();Y[:,4]*=.95;require(not diameter(cdist(Y,Y),R,H,c,0.,1.2,.001)['excluded'],'weighted-only example')
    require(F(169,100)*F(7,12)<1 and F(2,4)*(5-3*F(169,100))<0,'diameter-only example')
    t=gain_interval(np.array([100000000000]),np.array([1.]),1.01);require(t['lower_inclusive']==1.0101 and 2<t['upper_inclusive']<2.03,'gain test')
    print('analytic tests passed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--sample',action='store_true');p.add_argument('--limit',type=int,default=0);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test()
    else:
        require(a.root and a.output,'--root and --output required');audit(a.root,a.output,a.sample,a.limit)
