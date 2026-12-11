#!/usr/bin/env python3
"""V71: common-domain representation benchmarking, conditional on V70 cohort.
CPU fiber stress test and separately measured donor-random, non-fiber domain.
Never interpret the SAE-selected domain as an unbiased representation ranking.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse, fcntl, gc, json, math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import mnsd_prospective70 as v
from mnsd_metric_certificate import quad_bounds
from mnsd_replication import is_budget,state_hash
from mnsd_matched_controls import geom_ok
from mnsd_crossmodel_width import encode_state
from mnsd_sparse_highdim_width import plan,compact_plan

ar,phys,metric,batch,dose=v.ar,v.phys,v.metric,v.batch,v.dose
require=v.require
EXPECTED='234803649f9f9524a861d1e29c25d2e3373bf3ea754c383ca7e04d25fb10aa3b'
SOURCE_SUMMARY='8aa1f86685569f9802aa6662dbeaf149b0e67da6b09688f6d808cde1f9a9465f'
PROTOCOL='v71-common-domain-representation-benchmark'
DOMAINS=('fiber','neutral');RANKS=(1,2,4,5,8,15);BETAS=(0.,.5,1.,2.,5.,20.,500.);TOPO_BETAS=(2.,500.);EPS=(0.,.001)
NEUTRAL_BUDGET=128;PRIMARY_BETA=2.;NATIVE={'llama':32,'qwen':50};RIDGE=1e-6


def behavior_intervals(Y):
    n=len(Y);a=np.zeros((n,n));b=a.copy()
    for i in range(0,n,32):
        p,q=np.broadcast_arrays(np.arange(i,min(i+32,n))[:,None],np.arange(n)[None,:]);a[i:i+len(p)],b[i:i+len(p)]=ar.behavior(Y,p,q)
    a=np.maximum(0,np.minimum(a,a.T));b=np.maximum(b,b.T);np.fill_diagonal(a,0);np.fill_diagonal(b,0)
    require(np.all(a<=b),'behavior intervals');return a,b


def decoded_distances(lo,hi):
    """Euclidean distances between uncertain decoded points, both directions."""
    lo,hi=map(ar.finite,(lo,hi));require(lo.shape==hi.shape and np.all(lo<=hi),'decoded enclosure')
    mid=lo+(hi-lo)*.5;err=ar.up(np.maximum(ar.up(mid-lo),ar.up(hi-mid)));_,rad=ar.norm((-err,err))
    l,h=phys.squared_interval(mid);pad=ar.up(rad[:,None]+rad[None,:]);L=np.maximum(0,ar.down(ar.down(np.sqrt(l))-pad));H=ar.up(ar.up(np.sqrt(h))+pad)
    np.fill_diagonal(L,0);np.fill_diagonal(H,0);return L,H


def linear_distances(X,U):
    """Exact map U^T(x-x0)/s for saved binary64 U, s. Global operator-norm
    enclosure by maximum absolute row sum of U^T U; no score amplification."""
    U=ar.finite(U);require(U.ndim==2 and U.shape[0]==X.shape[1] and U.shape[1]>0,'basis shape')
    G,e=phys.affine_enclosure(U.T,np.zeros(U.shape[0]),U.T);lo=ar.down(G-e);hi=ar.up(G+e)
    a=np.maximum(abs(lo),abs(hi));row=np.zeros(len(a))
    for j in range(len(a)):row=ar.up(row+a[:,j])
    s=float(max(1.,ar.up(np.sqrt(row.max()))));require(s<=1.000001,'basis not orthonormal')
    z,e=phys.affine_enclosure(X,X[0],U.T);l,h=decoded_distances(ar.down(z-e),ar.up(z+e));l=np.maximum(0,ar.down(l/s));h=ar.up(h/s);np.fill_diagonal(l,0);np.fill_diagonal(h,0)
    return l,h,s


def basis_fit(D,refX,refY,modes,index,max_rank):
    """Training inputs: donor activations, separate 30 reference endpoints.
    No evaluation-domain logits or activations used in basis selection.
    Supervised row-space fit is restricted to 15 calibration modes.
    """
    D,refX,refY,modes=map(ar.finite,(D,refX,refY,modes));require(modes.shape[1]>=min(15,max_rank),'calibration span')
    _,sing,vt=np.linalg.svd(D-D.mean(0),full_matrices=False);keep=sing>max(1e-12,1e-10*sing[0]);Q=vt[keep].T
    require(Q.shape[1]>=max_rank,'insufficient donor PCA rank')
    rng=np.random.default_rng(np.random.SeedSequence([67,7101,index]));R=np.linalg.qr(rng.normal(size=(Q.shape[1],max_rank)),mode='reduced')[0]
    V=np.linalg.qr(modes[:,:15],mode='reduced')[0];x=(refX-refX.mean(0))@V;y=refY-refY.mean(1,keepdims=True);y=y-y.mean(0)
    s=np.linalg.svd(x,compute_uv=False);require(s[0]>0,'zero calibration design');penalty=RIDGE*s[0]**2
    B=np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y);left,sv,_=np.linalg.svd(B,full_matrices=False)
    # Full 15 orthonormal columns, including any zero-gain modes; no dropping by performance.
    return dict(pca=Q[:,:max_rank],random=Q@R,supervised=V@left),dict(donor_rank=int(keep.sum()),ridge=float(penalty),calibration_singular=sv.tolist(),reference_count=len(refX))


def neutral_design(h,D,c,cost,cap,index,budget=NEUTRAL_BUDGET):
    """Only physical donor hull and random stream enter this design. No SAE
    score, behavioral output, Jacobian, or evaluated representation enters it."""
    _,s,vt=np.linalg.svd(D.T,full_matrices=False);keep=s>max(1e-12,1e-10*s[0]);require(sum(keep)>=5,'donor hull rank')
    lift=vt[keep].T/s[keep];rng=np.random.default_rng(np.random.SeedSequence([67,7102,index]));M=lift@np.linalg.qr(rng.normal(size=(lift.shape[1],5)),mode='reduced')[0];V=D.T@M
    require(np.allclose(V.T@V,np.eye(5),atol=1e-8,rtol=0),'neutral direction geometry')
    bounds=[]
    for slack,norm in [(c,np.linalg.norm(M,axis=1)),(np.array([v.CFG['rho']-c.sum()]),np.array([np.linalg.norm(M.sum(0))])),(np.array([cap-cost@c]),np.array([np.linalg.norm(cost@M)]))]:
        good=norm>0;require(np.all(slack>=0),'neutral center outside hull');bounds.extend((slack[good]/norm[good]).tolist())
    rad=.99*min(bounds);mp=compact_plan(plan(np.ones(5),budget,margin=1e6));P=np.asarray(mp['vertices']);require(len(P)==2*budget,'neutral mesh budget')
    co=c+rad*P@M.T;X=np.asarray([(h+a@D).astype(np.float32).astype(float) for a in co]);hashes=[state_hash(x) for x in X]
    valid=rad>1e-7 and len(set(hashes))==len(hashes) and all(geom_ok(co[i:i+2],cost,v.CFG['rho'],cap) and is_budget(*co[i:i+2],*X[i:i+2],h,cost,v.CFG['rho'],cap) for i in range(0,len(co),2))
    return dict(status='ok' if valid else 'no_complete_geometry',radius=float(rad),basis=V.tolist(),coefficients=co.tolist(),state_hashes=hashes,mesh=mp)


def native_codes(enc,X,family,wmax,bmax):
    """Encode every endpoint independently; uncertain support does not filter
    domain or other representations. Record sparse scores and decoder columns."""
    records=[];bad=[];union=set()
    for i,x in enumerate(X):
        z,e,S,ok,_=encode_state(enc,x,wmax,bmax);S=np.sort(S);records.append(dict(support=S.tolist(),score=z[S].tolist(),error=float(e),robust=bool(ok)));union.update(S.tolist())
        if not ok:bad.append(i)
    if bad:return dict(status='uncertain_native_support',uncertain=bad,codes=records)
    ids=sorted(union);ii=torch.as_tensor(ids,device=enc.Wd.device);DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy()
    return dict(status='ok',codes=records,indices=ids,decoder=DE.tolist())


def native_distances(raw):
    require(raw['status']=='ok','native support not verified');idx={j:i for i,j in enumerate(raw['indices'])};D=np.asarray(raw['decoder']);lo=[];hi=[]
    for p in raw['codes']:
        require(p['robust'] and p['error']>=0,'native receipt');z=np.asarray([p['score']]);e=np.full_like(z,p['error']);l,h=ar.decode_interval(z,e,D[:,[idx[j] for j in p['support']]]);lo.append(l[0]);hi.append(h[0])
    return decoded_distances(np.asarray(lo),np.asarray(hi))


def width0(A,Ah,Rl,Rh,Hhi,L0,beta):
    """Lower bound via pair disagreement; upper via explicit shrunk targets.
    For Euclidean representation distance, Kirszbraun extends the shrunk
    behavior map to a K-Lipschitz decoder. Upper is NOT a fitted decoder's loss.
    """
    Klo=max(0.,float(ar.down(beta*L0)));Khi=float(ar.up(beta*L0));L=float(ar.up(2*L0))
    pair=dose.bound_pair(A,Rh,Hhi,L,Khi);i,j=np.triu_indices(len(A),1);a=Ah[i,j];r=Rl[i,j];pos=a>0
    t=float(np.clip(ar.down(ar.down(Klo*r[pos])/a[pos]).min(initial=1.),0.,1.))
    # Best measured anchor for the constant part, selected on evaluation outputs
    # as a constructive finite-domain witness, not as held-out predictive fitting.
    radii=Ah.max(axis=1);anchor=int(radii.argmin());u=0. if t==1 else float(ar.up(ar.up(1-t)*radii[anchor]))
    require(pair['k0_pair_lower']<=u+1e-12,'W0 bracket inverted')
    return dict(lower=pair['k0_pair_lower'],upper=u,shrink=t,anchor=anchor,pair=pair['k0_pair'],all_rank_pair_lower=pair['all_rank_pair_lower'],exact_zero=bool(t==1))


def critical_gain(A,Ah,Rl,Rh,L0):
    """Bracket Kcrit/L0 = max dy/(L0*dS) for exact W0=0.
    Null bounds denote infinity/unboundedness, not a missing panel.
    Lower/upper are monotone necessary/sufficient gain bounds for Euclidean S.
    """
    i,j=np.triu_indices(len(A),1);al,au=A[i,j],Ah[i,j];rl,rh=Rl[i,j],Rh[i,j]
    den=ar.up(L0*rh);p=al>0;inf=bool(np.any(p & (rh==0)))
    l=None if inf else float(np.maximum(0,ar.down(al[p]/den[p])).max(initial=0.))
    den=np.maximum(0,ar.down(L0*rl));p=au>0;unbounded=bool(np.any(p & (den<=0)))
    u=None if unbounded else float(ar.up(au[p]/den[p]).max(initial=0.))
    if l is not None and not math.isfinite(l):l=None
    if u is not None and not math.isfinite(u):u=None
    return dict(lower=l,upper=u,lower_infinite=inf,upper_unbounded=u is None)


def topology(A,Ah,Rh,Hhi,rad,L0,cells,beta,upper5,weights=None):
    """Same outward fixed-point quadratic lower test as V70. Fast rejection
    on nonpositive uniform or vertex evaluation of the conservative integer
    matrix is inconclusive, not a feasibility witness for the true problem."""
    cells=np.asarray(cells,int);i,j=cells[:,:,None],(cells^1)[:,None,:];a,d,_,scale=metric.normalized(A,Rh,Hhi,rad,L0);B=phys.B_upper(Hhi,cells,rad)
    C=ar.matrix_int(a[i,j],d[i,j],B,2.,beta,0.)
    if np.any(np.diagonal(C,axis1=1,axis2=2)<=0) or np.any(C.sum(axis=(1,2))<=0):
        return dict(raw_lower=0.,q_int=None,direct={str(t):False for t in EPS},exact5={str(t):False for t in EPS},method='inconclusive_fast_screen'),None
    if weights is None:_,_,weights,_,_=quad_bounds(C.astype(float)/ar.S)
    q=ar.lower(C,weights);qmin=int(q.min());den=float(ar.up(4*ar.up(Ah[i,j]/scale).max()));raw=max(0.,float(ar.down(ar.down(ar.down(qmin/ar.S)/den)*scale))) if den>0 else 0.
    direct={}
    for t in EPS:
        if qmin<=0:ok=False
        elif t==0:ok=True
        else:
            ce=ar.matrix_int(a[i,j],d[i,j],B,2.,beta,float(ar.up(t/scale)));qe=q-np.max(C-ce,axis=(1,2));bad=qe<=0
            if np.any(bad):qe[bad]=np.maximum(qe[bad],ar.lower(ce[bad],weights[bad]))
            ok=bool(qe.min()>0)
        direct[str(t)]=ok
    return dict(raw_lower=raw,q_int=qmin,direct=direct,exact5={k:bool(val and upper5) for k,val in direct.items()},method='integer_witness'),weights.tolist() if qmin>0 else None


def evaluate(X,Y,rad,cells,Z,fit,native,L0,native_k,source_topology=None,rank_grid=RANKS):
    """Common states and common metric/gain budgets. No per-representation state
    selection. Stored positive witnesses are sufficient certificates only."""
    X,Y=map(ar.finite,(X,Y));require(len(X)==len(Y) and Y.shape[1]==16,'panel shape')
    Hlo,Hhi=phys.squared_interval(X);A,Ah=behavior_intervals(Y);projection=phys.projection_check(Hlo,Y,Z,rad,L0);upper5=projection['pass_all'];reps={};witness={}
    def add(name,rl,rh,rank,scale=1.,top=False):
        require(np.all(rl<=rh),'representation interval')
        ii,jj=np.triu_indices(len(X),1);dx=np.maximum(0,ar.down(np.sqrt(Hlo[ii,jj])));exp=float(ar.up(rh[ii,jj]/dx).max(initial=0.)) if np.all(dx>0) else None
        a=dict(status='ok',rank_budget=rank,metric_scale=scale,diameter_upper=float(rh.max()),metric_expansion_upper=exp,critical_relative_gain=critical_gain(A,Ah,rl,rh,L0),gains={str(b):width0(A,Ah,rl,rh,Hhi,L0,b) for b in BETAS},topology={})
        for b in TOPO_BETAS if top else ():
            # No false claim that an unsuccessful sufficient test proves feasibility.
            # For historical SAE fixed500, preserve the already rechecked V70 witness.
            if name=='sae' and b==500. and source_topology is not None:
                g=source_topology;a['topology'][str(b)]=dict(raw_lower=g['raw_lower'],q_int=g['q_int'],direct={str(t):g['direct'][str(t)] for t in EPS},exact5={str(t):bool(g['direct'][str(t)] and g['upper_dimension']==5) for t in EPS},method='verified_v70_reuse');continue
            g,w=topology(A,Ah,rh,Hhi,rad,L0,cells,b,upper5);a['topology'][str(b)]=g
            if w is not None:witness[name+'/'+str(b)]=w
        reps[name]=a
    zero=np.zeros_like(A);add('constant',zero,zero,0,top=True)
    add('identity',np.maximum(0,ar.down(np.sqrt(Hlo))),ar.up(np.sqrt(Hhi)),X.shape[1])
    if native is not None:add('sae',*native,native_k,top=True)
    else:reps['sae']=dict(status='uncertain_native_support',rank_budget=native_k)
    for name,U in fit.items():
        for rank in sorted(set(rank_grid)|({native_k} if name!='supervised' else set())):
            if rank>U.shape[1]:reps[f'{name}_{rank}']=dict(status='insufficient_training_rank',rank_budget=rank);continue
            rl,rh,s=linear_distances(X,U[:,:rank]);add(f'{name}_{rank}',rl,rh,rank,s,top=(rank==5))
    # Certified ordering only when lower of one exceeds the constructive upper of another.
    valid={n:r for n,r in reps.items() if r['status']=='ok'};order={}
    for b in BETAS:
        key=str(b);order[key]=[[a,c] for a,r in valid.items() for c,s in valid.items() if a!=c and r['gains'][key]['lower']>s['gains'][key]['upper']]
    return dict(status='ok',states=len(X),L0=L0,behavior_diameter_lower=float(A.max()),behavior_diameter_upper=float(Ah.max()),physical_diameter_upper=float(ar.up(np.sqrt(Hhi.max()))),projection=projection,representations=reps,certified_order=order),witness


def context_reference(folder,row):
    rr=batch.load(folder/'reference.json')['payload'];r,raw=rr['summary'],rr['raw'];v.verify_reference(r,raw);h,D,W,DE,c,ref,M,sv,cost=v.geometry(r,raw);rx,ry,_=phys.states(raw['reference'],h,D,cost,v.CFG,r['cap']);return r,raw,h,D,W,DE,c,ref,M,cost,rx,ry


def make_fit(D,rx,ry,M,index,native_k):
    # Native matched-count controls are available only if donor training rank is enough.
    sing=np.linalg.svd(D-D.mean(0),compute_uv=False);rank=int(np.sum(sing>max(1e-12,1e-10*sing[0])));need=min(max(native_k,max(RANKS)),rank)
    return basis_fit(D,rx,ry,M,index,need)


def fiber_eval(folder,row,r,raw,h,D,W,DE,ref,M,cost,fit,native_k):
    a=row['arms']['recentered'];pr=batch.load(folder/'recentered.json')['payload'];b=pr['raw'];require(pr['summary']==a and a['arithmetic_verified'],'unverified cached panel')
    mp=batch.load(folder/'design.json')['payload']['raw']['mesh'];require(batch.digest(mp)==row['mesh_sha256'],'cached topology hash');X,Y,_=phys.states(b['panel'],h,D,cost,v.CFG,r['cap']);z,e=phys.affine_enclosure(X,ref,W);require(np.array_equal(z,b['active_delta']) and np.array_equal(e,b['active_error']) and np.array_equal(DE,b['decoder_columns']),'cached active envelope')
    l,u=ar.decode_interval(z,e,DE);rl,_=decoded_distances(l,u);rh=metric.reconstruction_upper(z,e,DE);rad=a['normalization_radius'];Z=np.asarray(b['projected_coordinates']);res,w=evaluate(X,Y,rad,mp['cells'],Z,fit,(rl,rh),r['L0'],native_k,a['gains']['fixed_500']);require(res['projection']==a['gains']['fixed_500']['projection'],'cached upper mismatch');require(res['representations']['sae']['gains']['500.0']['lower']==a['gains']['fixed_500']['k0_pair_lower'],'cached W0 mismatch')
    res.update(new_forwards=0,domain='fiber',radius=rad,training_endpoint_overlap=len(set(h for p in b['panel'] for h in p['state_hashes']) & set(h for p in raw['reference'] for h in p['state_hashes'])));return res,w


def neutral_measure(lm,enc,r,h,D,cost,design,family,wmax,bmax):
    require(design['status']=='ok','geometry unavailable');co=np.asarray(design['coefficients']);X=np.array([(h+a@D).astype(np.float32).astype(float) for a in co]);require([state_hash(x) for x in X]==design['state_hashes'],'neutral state drift')
    ref=(h+np.asarray(r['center_coefficients'])@D).astype(np.float32).astype(float);before=lm.calls;require(np.array_equal(dose.fixed_logits(lm,r['text'],r['tokens'],ref),np.asarray(r['center_logits'])),'new inference reference logits mismatch')
    pairs=[dict(states=X[i:i+2],coefficients=co[i:i+2].tolist()) for i in range(0,len(X),2)];xx,Y,records,n=dose.measure_pairs(lm,r,pairs);require(np.array_equal(xx,X),'neutral replay');native=native_codes(enc,X,family,wmax,bmax)
    return dict(status='ok',forwards=lm.calls-before,sae_status=native['status'],pairs=len(pairs),reference_replay=True),dict(panel=records,sae=native)


def neutral_eval(r,h,D,cost,design,measurement,fit,native_k):
    X,Y,hs=phys.states(measurement['raw']['panel'],h,D,cost,v.CFG,r['cap']);require(hs==design['state_hashes'],'neutral receipt state mismatch');rad=design['radius'];V=np.asarray(design['basis']);Z=((X-X[0])/rad)@V
    raw=measurement['raw']['sae'];require(len(raw['codes'])==len(X) and all(len(p['support'])==native_k for p in raw['codes']),'native receipt row/count mismatch');native=native_distances(raw) if raw['status']=='ok' else None
    res,w=evaluate(X,Y,rad,design['mesh']['cells'],Z,fit,native,r['L0'],native_k);res.update(new_forwards=measurement['summary']['forwards'],domain='neutral',radius=rad,sae_status=raw['status'],uncertain_sae_states=len(raw.get('uncertain',[])));return res,w


def summary(rows):
    groups={}
    for domain in DOMAINS:
        for fam in ('llama','qwen','all'):
            for task in ('ioi','subtraction','all'):
                rr=[r[domain] for k,r in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or r['task']==task) and domain in r];good=[r for r in rr if r['status']=='ok'];n=64//(1 if fam=='all' else 2)//(1 if task=='all' else 2);g=dict(planned=n,observed=len(rr),completed=len(good),statuses=dict(Counter(r['status'] for r in rr)),new_forwards=sum(r.get('new_forwards',0) for r in rr),representations={},paired={})
                names=sorted({a for r in good for a in r['representations']})
                for name in names:
                    ss=[r['representations'][name] for r in good if name in r['representations']];ok=[s for s in ss if s['status']=='ok'];q=dict(completed=len(ok),statuses=dict(Counter(s['status'] for s in ss)),gains={},topology={},critical_gain_lower_infinite=sum(s['critical_relative_gain']['lower_infinite'] for s in ok),critical_gain_upper_unbounded=sum(s['critical_relative_gain']['upper_unbounded'] for s in ok))
                    for b in BETAS:
                        k=str(b);gains=[s['gains'][k] for s in ok];q['gains'][k]=dict(median_lower=float(np.median([x['lower'] for x in gains])) if gains else None,median_upper=float(np.median([x['upper'] for x in gains])) if gains else None,excluded_at_001=sum(x['lower']>.001 for x in gains),sufficient_at_001=sum(x['upper']<=.001 for x in gains),exact_zero=sum(x['exact_zero'] for x in gains),all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in gains))
                    for b in TOPO_BETAS:
                        k=str(b);gg=[s['topology'][k] for s in ok if k in s['topology']];q['topology'][k]=dict(tested=len(gg),excluded={str(t):sum(a['direct'][str(t)] for a in gg) for t in EPS},exact5={str(t):sum(a['exact5'][str(t)] for a in gg) for t in EPS})
                    g['representations'][name]=q
                # Prespecified comparisons: equal linear rank and SAE versus native-count PCA/random.
                comparisons=[(f'{x}_{rank}',f'{y}_{rank}') for rank in RANKS for x,y in [('supervised','pca'),('supervised','random'),('pca','random')]]
                comparisons.extend(('sae',f'{x}_native') for x in ('pca','random'))
                for a,b in comparisons:
                    for beta in (PRIMARY_BETA,500.):
                        key=str(beta);pairs=[]
                        for r in good:
                            sa=r['representations'].get(a,{});bb=b.replace('native',str(sa.get('rank_budget'))) if b.endswith('_native') else b;sb=r['representations'].get(bb,{})
                            if sa.get('status')==sb.get('status')=='ok':pairs.append((sa['gains'][key],sb['gains'][key]))
                        if pairs:g['paired'][a+'/'+b+'/'+key]=dict(n=len(pairs),a_certified_better=sum(x['upper']<y['lower'] for x,y in pairs),b_certified_better=sum(y['upper']<x['lower'] for x,y in pairs),overlap=sum(not(x['upper']<y['lower'] or y['upper']<x['lower']) for x,y in pairs),median_lower_a_minus_b=float(np.median([x['lower']-y['lower'] for x,y in pairs])))
                groups[domain+'/'+fam+'/'+task]=g
    return groups


def run(a):
    root=Path(a.root);out=Path(a.output);require(root.resolve()!=out.resolve() and root.resolve() not in out.resolve().parents,'output inside frozen input');out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');v.validate(m);require(m['manifest_sha256']==EXPECTED and v.hashes()==m['code_hashes'] and v.versions()==m['versions'],'frozen V70 provenance mismatch');require(metric.sha(root/'summary.json')==SOURCE_SUMMARY,'unexpected V70 summary')
    original=batch.load(root/'summary.json');old=v.load_rows(root,m,False);require(original['complete'] and old==original['rows'] and len(old)==64,'V70 rows mismatch')
    settings=dict(protocol=PROTOCOL,source=metric.sha(__file__),manifest=EXPECTED,v70_summary=SOURCE_SUMMARY,seed=67,domains=list(DOMAINS),ranks=list(RANKS),native=NATIVE,betas=list(BETAS),topology_betas=list(TOPO_BETAS),eps=list(EPS),neutral_pairs=NEUTRAL_BUDGET,ridge=RIDGE,primary_beta=PRIMARY_BETA,scope='posthoc V70 cohort; cached SAE-fiber stress test plus donor-random common domain, still V70 eligibility-conditioned; finite measured contrasts')
    p=out/'settings.json'
    if p.exists():require(batch.load(p)==settings,'V71 settings changed')
    else:batch.atomic(p,settings)
    link0=dict(settings_sha=batch.digest(settings));rows={k:dict(task=r['task']) for k,r in old.items()}
    def link(k,stage):return dict(**link0,context=k,stage=stage,source_files=old[k]['files'])
    def put(k,domain):
        p=out/k/(domain+'_result.json')
        if p.exists():rows[k][domain]=v.read_unit(p,link(k,domain))['summary'];return True
        return False
    for k in rows:
        for domain in DOMAINS:put(k,domain)
    def report():
        gs=summary(rows);done={d:gs[d+'/all/all']['observed']==64 for d in DOMAINS};batch.atomic(out/'summary.json',dict(settings=settings,complete=all(done.values()),domain_complete=done,groups=gs,rows=rows));batch.atomic(out/'progress.json',dict(domain_complete=done,observed={d:gs[d+'/all/all']['observed'] for d in DOMAINS},completed={d:gs[d+'/all/all']['completed'] for d in DOMAINS},complete=all(done.values())));print(' progress',done,{d:gs[d+'/all/all']['observed'] for d in DOMAINS},flush=True)
    report()
    if a.verify:
        checked=0
        for k,row in old.items():
            if a.family and not k.startswith(a.family+'/'):continue
            for dom in DOMAINS:
                if rows[k].get(dom,{}).get('status')!='ok':continue
                folder=root/k;dest=out/k;fam=k.split('/')[0];nk=NATIVE[fam]
                r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=context_reference(folder,row)
                fitrec=v.read_unit(dest/'fit.json',link(k,'fit'));fit={x:np.asarray(y) for x,y in fitrec['raw'].items()}
                if dom=='fiber':res,w=fiber_eval(folder,row,r,raw,h,D,W,DE,ref,M,cost,fit,nk)
                else:
                    des=v.read_unit(dest/'neutral_design.json',link(k,'neutral_design'))['summary'];mea=v.read_unit(dest/'neutral_measure.json',dict(**link(k,'neutral_measure'),design_sha=batch.digest(des)))
                    res,w=neutral_eval(r,h,D,cost,des,mea,fit,nk);res['training_endpoint_overlap']=len(set(des['state_hashes']) & set(h for p in raw['reference'] for h in p['state_hashes']))
                res['fit']=fitrec['summary'];res['fit_sha256']=batch.digest(fitrec)
                u=v.read_unit(dest/(dom+'_result.json'),link(k,dom));require(res==u['summary'] and w==u['raw']['positive_weights'],'V71 CPU replay mismatch '+k+'/'+dom);checked+=1;print(' verified',k,dom,flush=True)
        batch.atomic(out/'verification.json',dict(settings_sha=batch.digest(settings),completed_checked=checked,scope='CPU repeat of same interval and integer arithmetic on stored data; no fresh SAE or model replay'));return
    if a.summary_only:return
    domain=a.domain;new=0;lm=enc=None;loaded=None;wmax=bmax=None
    if domain=='neutral':require(a.device==m['device'] and a.threads==m['threads'],'use frozen inference device and threads')
    try:
        for k,row in old.items():
            fam=k.split('/')[0]
            if a.family and fam!=a.family:continue
            if domain in rows[k]:continue
            if a.limit and new>=a.limit:break
            folder=root/k;dest=out/k;dest.mkdir(parents=True,exist_ok=True);print(' START',k,domain,flush=True)
            def result():
                nonlocal lm,enc,loaded,wmax,bmax
                if row['status']!='reference_eligible':return dict(status='not_reference_eligible',reference_status=row['status']),{}
                if domain=='fiber' and row['arms']['recentered']['status']!='ok':return dict(status=row['arms']['recentered']['status']),{}
                r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=context_reference(folder,row);nk=NATIVE[fam];require(W.shape[0]==nk,'historical SAE active count mismatch')
                def fitfn():
                    f,info=make_fit(D,rx,ry,D.T@M,r['index'],nk);return info,{x:y.tolist() for x,y in f.items()}
                fitrec=v.unit(dest/'fit.json',link(k,'fit'),fitfn);fit={x:np.asarray(y) for x,y in fitrec['raw'].items()}
                if domain=='fiber':res,w=fiber_eval(folder,row,r,raw,h,D,W,DE,ref,M,cost,fit,nk)
                else:
                    des=v.unit(dest/'neutral_design.json',link(k,'neutral_design'),lambda:(neutral_design(h,D,c,cost,r['cap'],r['index']),{}))['summary']
                    if des['status']!='ok':return dict(status=des['status']),{}
                    def measure():
                        nonlocal lm,enc,loaded,wmax,bmax
                        if loaded!=fam:
                            lm=enc=None;gc.collect();torch.cuda.empty_cache();ident=m['identities'][fam];require(batch.identity(ident['model'],ident['sae'],fam)==ident,'model identity mismatch');torch.manual_seed(67);torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
                            la=SimpleNamespace(model=ident['model'],device=a.device,dtype='fp32',layer=23)
                            if fam=='llama':enc=batch.EleutherEncoder(ident['sae'],a.threads);lm=batch.LlamaLM(la)
                            else:enc=batch.Encoder(ident['sae'],23,a.device);lm=batch.LM(la)
                            require(enc.k==nk,'native k mismatch');loaded=fam
                            wmax,bmax=enc.error_parameters() if fam=='llama' else (max(float(w.abs().max()) for w in enc.W.split(1024)),float(enc.b.abs().max()))
                        return neutral_measure(lm,enc,r,h,D,cost,des,fam,wmax,bmax)
                    mea=v.unit(dest/'neutral_measure.json',dict(**link(k,'neutral_measure'),design_sha=batch.digest(des)),measure);res,w=neutral_eval(r,h,D,cost,des,mea,fit,nk);res['training_endpoint_overlap']=len(set(des['state_hashes']) & set(h for p in raw['reference'] for h in p['state_hashes']))
                res['fit']=fitrec['summary'];res['fit_sha256']=batch.digest(fitrec);return res,dict(positive_weights=w)
            u=v.unit(dest/(domain+'_result.json'),link(k,domain),result);rows[k][domain]=u['summary'];new+=1;print(' result',k,domain,u['summary']['status'],flush=True);report()
    finally:
        lm=enc=None;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v70_prospective_67');p.add_argument('--output',default='runs/v71_repbenchmark_67');p.add_argument('--domain',choices=DOMAINS,default='fiber');p.add_argument('--family',choices=['llama','qwen']);p.add_argument('--limit',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--summary-only',action='store_true');p.add_argument('--verify',action='store_true',help='CPU recomputation of completed results; requires --summary-only');a=p.parse_args();require(a.limit>=0 and a.threads>0 and (not a.verify or a.summary_only),'invalid options');out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
if __name__=='__main__':main()
