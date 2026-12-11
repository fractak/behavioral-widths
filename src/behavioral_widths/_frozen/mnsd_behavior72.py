#!/usr/bin/env python3
"""V72: behavioral calibration, paired dose controls, held-out shared subspaces."""
import os
for k,val in [('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','2'),('HF_HUB_OFFLINE','1'),('TRANSFORMERS_OFFLINE','1')]:os.environ.setdefault(k,val)
import argparse, fcntl, gc, math, hashlib
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_repbenchmark71 as b
from mnsd_replication import state_hash,is_budget
from mnsd_matched_controls import geom_ok
from mnsd_crossmodel_width import encode_state,compare_code
v,ar,phys,metric,batch,dose=b.v,b.ar,b.phys,b.metric,b.batch,b.dose
require=b.require;lo,hi=ar.down,ar.up
SOURCE71='6ea6c16bc8052dbfdfaa22e957b939fa6a5403c2749a357e12d324cfa5222ad7'
SCRIPT71='4131cd61c2a074b4607ac375e27f3a9a19fec7469ce99cba5013274f1a4833a4'
PROTOCOL='v72-behavioral-calibration-and-matched-dose';BUDGET=64;BETAS=(1.,2.,5.,500.);RANKS=(5,8,15)
DOMAINS=('fiber','neutral','matched_guided','matched_random');ARMS=('guided','random')
THRESH={'panel_prob':(.0001,.001,.01),'panel_correct':(.0001,.001,.01),'pair_prob':(.0001,.001,.01),'margin':(.001,.01,.1),'correct_prob':(.0001,.001,.01),'entropy':(.001,.01,.1)}
# For exp(x), 0<=x<=1, positive Taylor degree 18, tail < 3/19!.
COEF=np.array([1/math.factorial(j) for j in range(19)]);TAIL=float(hi(3/math.factorial(19)))


def sum_interval(l,h):
    l,h=np.asarray(l),np.asarray(h);n=l.size;g=4*n*ar.EPS;require(g<.01 and np.all(l>=0) and np.all(l<=h),'positive sum')
    return max(0.,float(lo(lo(l.sum()-n*ar.TINY)/hi(1+g)))),float(hi(hi(h.sum()+n*ar.TINY)/lo(1-g)))


def exp_neg(gl,gh):
    """Outward exp(-g), g>=0. No reliance on libm exp accuracy."""
    gl,gh=map(ar.finite,(gl,gh));require(np.all(gl>=0) and np.all(gl<=gh),'gap interval')
    # exp(-g) = exp(g/64)^(-64). Saturate at 64, with exp(-64)<2^-64.
    a=np.maximum(0,lo(np.minimum(gl,64.)/64));c=np.minimum(1.,hi(np.minimum(gh,64.)/64));p=np.full_like(a,lo(COEF[-1]));q=np.full_like(c,hi(COEF[-1]))
    for z in COEF[-2::-1]:p=lo(lo(p*a)+lo(z));q=hi(hi(q*c)+hi(z))
    q=hi(q+TAIL);l=np.maximum(0,lo(1/q));h=hi(1/p)
    for _ in range(6):l=np.maximum(0,lo(l*l));h=hi(h*h)
    l=np.where(gh>64,0,l);h=np.where(gl>=64,2.**-64,h);l=np.where(gh==0,1.,l);h=np.where(gl==0,1.,np.minimum(1.,h));return l,h


def log_bounds(x):
    # Decimal.ln is correctly rounded (ROUND_HALF_EVEN); conversion enlarged
    # by one binary64 ulp encloses the much smaller decimal rounding error.
    require(x>=1 and math.isfinite(x),'log domain')
    if x==1:return 0.,0.
    with localcontext() as ctx:ctx.prec=70;y=float(Decimal.from_float(float(x)).ln())
    return float(lo(y)),float(hi(y))


def prob_bounds(y,entropy=False):
    y=ar.finite(y);require(y.ndim==1 and len(y)>1,'logit vector')
    g=y.max()-y;gl=np.maximum(0,lo(g));gh=hi(g);same=y==y.max();gl[same]=gh[same]=0.
    el,eh=exp_neg(gl,gh);zl,zh=sum_interval(el,eh);zl=max(1.,zl)
    pl=np.maximum(0,lo(el/zh));ph=np.minimum(1,hi(eh/zl));require(np.all(pl<=ph),'prob enclosure')
    if not entropy:return pl,ph
    # H=log Z + sum(g exp(-g))/Z. Tail bound via monotonicity of x exp(-x).
    tl=np.maximum(0,lo(gl*el));th=hi(gh*eh);th=np.where(gl>=64,64*2.**-64,th)
    sl,sh=sum_interval(tl,th);hl=max(0.,float(lo(log_bounds(zl)[0]+lo(sl/zh))));hh=float(hi(log_bounds(zh)[1]+hi(sh/zl)))
    return pl,ph,(hl,hh)


def outputs(Y,ab):
    """Output enclosures from exact recorded FP32 logits, not true-real model."""
    Y=ar.finite(Y);a,c=ab;out={k:[[],[]] for k in ('panel_prob','panel_correct','pair_prob','margin')};tops=[];gaps=[]
    def put(k,l,h):out[k][0].append(np.atleast_1d(l));out[k][1].append(np.atleast_1d(h))
    for i,y in enumerate(Y):
        pl,ph=prob_bounds(y);put('panel_prob',pl,ph);put('panel_correct',pl[a],ph[a]);l,h=prob_bounds(y[[a,c]]);put('pair_prob',l[0],h[0]);d=y[a]-y[c];put('margin',lo(d),hi(d))
    return {k:tuple(np.asarray(z) for z in val) for k,val in out.items()}


def full_outputs(Y,tokens,ab):
    Y=np.asarray(Y);out=outputs(Y[:,tokens],[tokens.index(t) for t in ab]);pc=[[],[]];ent=[[],[]];tops=[];gap=[]
    for y in Y:
        y=y.astype(float);p,q,e=prob_bounds(y,True);pc[0].append([p[ab[0]]]);pc[1].append([q[ab[0]]]);ent[0].append([e[0]]);ent[1].append([e[1]])
        t=int(y.argmax());other=max(y[:t].max(initial=-np.inf),y[t+1:].max(initial=-np.inf));tops.append(t);gap.append(max(0.,float(lo(y[t]-other))))
    out.update(correct_prob=tuple(map(np.asarray,pc)),entropy=tuple(map(np.asarray,ent)));return out,dict(top_tokens=tops,top_clearance_lower=gap)


def distances(bounds):
    l,h=bounds
    if l.shape[1]==1:
        l,h=l[:,0],h[:,0];a=np.maximum(0,np.maximum(lo(l[:,None]-h[None,:]),lo(l[None,:]-h[:,None])));z=np.maximum(hi(h[:,None]-l[None,:]),hi(h[None,:]-l[:,None]));np.fill_diagonal(a,0);np.fill_diagonal(z,0);return a,z
    return b.decoded_distances(l,h)


def reference_scales(X,O):
    H,_=phys.squared_interval(X);dx=np.maximum(0,lo(np.sqrt(H)));idx=np.triu_indices(len(X),1);require(np.all(dx[idx]>0),'reference physical separation')
    return {k:max(1e-8,float(hi(distances(z)[1][idx]/dx[idx]).max())) for k,z in O.items()}


def scalar_width(A,Ah,Rl,Rh,scale,beta):
    # For real scalar targets, interval constraints and McShane envelopes:
    # W0=1/2 max_ij (|y_i-y_j|-K*dS)_+. Exact formula, enclosed inputs.
    K=scale*beta;kl=max(0,float(lo(K)));kh=float(hi(K));l=max(0.,float(lo(lo(A-hi(kh*Rh)).max()/2)));u=max(0.,float(hi(hi(Ah-lo(kl*Rl)).max()/2)))
    idx=np.triu_indices(len(A),1)
    if np.all(Ah[idx]<=lo(kl*Rl[idx])) or np.all(Ah==0):u=0.
    require(l<=u,'scalar width enclosure');return dict(lower=l,upper=u,exact_zero=u==0)


def train_split(index):return 'train' if index%16<8 else 'heldout'


def shared_fit(records,seed,maxrank=15):
    """Common training-only span of local PCA and supervised bases. Equal
    context weighting after Frobenius normalization of donor covariance and
    calibration cross-covariance Gram. No held-out states used."""
    require(len(records)>0,'no training contexts');stack=np.concatenate([u for D,X,Y,f in records for u in (f['pca'][:,:15],f['supervised'][:,:15])],axis=1);U,s,_=np.linalg.svd(stack,full_matrices=False);Q=U[:,s>1e-10*s[0]];require(Q.shape[1]>=maxrank,'pooled span rank')
    P=np.zeros((Q.shape[1],)*2);S=P.copy()
    for D,X,Y,f in records:
        d=(D-D.mean(0))@Q;x=(X-X.mean(0))@Q;y=Y-Y.mean(1,keepdims=True);y-=y.mean(0);a=d.T@d;c=x.T@y;c=c@c.T
        if np.linalg.norm(a)>0:P+=a/np.linalg.norm(a)
        if np.linalg.norm(c)>0:S+=c/np.linalg.norm(c)
    rng=np.random.default_rng(np.random.SeedSequence([67,7201,seed]));R=np.linalg.qr(rng.normal(size=(Q.shape[1],maxrank)),mode='reduced')[0]
    return { 'pca':Q@np.linalg.eigh(P)[1][:,-maxrank:][:,::-1], 'random':Q@R,'supervised':Q@np.linalg.eigh(S)[1][:,-maxrank:][:,::-1]},dict(training_contexts=len(records),pool_rank=Q.shape[1])


def physical_radius(c,M,cost,cap):
    vals=[]
    for s,n in ((c,np.linalg.norm(M,axis=1)),(np.array([v.CFG['rho']-c.sum()]),np.array([np.linalg.norm(M.sum(0))])),(np.array([cap-cost@c]),np.array([np.linalg.norm(cost@M)]))):
        require(np.all(s>=0),'center outside hull');good=n>0;vals.extend((s[good]/n[good]).tolist())
    return float(min(vals))


def matched_design(enc,r,h,D,c,M,cost,ref,wmax,bmax,budget=BUDGET):
    """Same original center, topology, ideal radius. Guided SAE-fiber vs
    unrestricted random donor direction. Only feasibility can reduce both."""
    cfg=dict(v.CFG,cap=r['cap']);z,B=enc.affine(h,D);rr=encode_state(enc,ref,wmax,bmax);S=rr[2];require(compare_code(rr,rr,cfg) is not None and sorted(S.tolist())==sorted(r['center_support']),'reference support')
    _,s,vt=np.linalg.svd(D.T,full_matrices=False);good=s>max(1e-12,1e-10*s[0]);require(sum(good)>=5,'random span rank');lift=vt[good].T/s[good];rng=np.random.default_rng(np.random.SeedSequence([67,7202,r['index']]));N=lift@np.linalg.qr(rng.normal(size=(lift.shape[1],5)),mode='reduced')[0];arms=dict(guided=M[:,:5],random=N)
    for a in arms.values():require(np.allclose((D.T@a).T@(D.T@a),np.eye(5),atol=1e-8,rtol=0),'matched orthonormal geometry')
    ball=v.geo.ball_geometry(c,arms['guided'],z,B,S,cost,cfg['rho'],r['cap']);g=ball['radius'];n=physical_radius(c,N,cost,r['cap']);mp=b.compact_plan(b.plan(np.ones(5),budget,margin=1e6));P=np.asarray(mp['vertices']);require(len(P)==2*budget,'mesh budget');attempts=[]
    if g is None or g<=0 or n<=0:return dict(status='no_common_radius',attempts=attempts)
    start=.99*min(g,n)
    for f in (1.,.5,.25,.125,.0625,.03125):
        rad=start*f
        if rad<=5e-6:break
        des={};reason='ok'
        for name,L in arms.items():
            co=c+rad*P@L.T;X=np.array([(h+a@D).astype(np.float32).astype(float) for a in co]);hs=[state_hash(x) for x in X];dr=np.linalg.norm(X[::2]-X[1::2],axis=1);require(np.isfinite(X).all(),'finite geometry')
            if len(set(hs))!=len(hs) or not geom_ok(co,cost,cfg['rho'],r['cap']) or any(not is_budget(*co[i:i+2],*X[i:i+2],h,cost,cfg['rho'],r['cap']) for i in range(0,len(X),2)) or np.max(abs(dr/(2*rad)-1))>.01:reason=name+'_physical';break
            bounds=[]
            if name=='guided':
                for i in range(0,len(X),2):
                    p,why=dose.boundary_candidate(enc,h,D,c,co[i:i+2],1.,rr,cfg,cost,wmax,bmax)
                    if p is None or not np.array_equal(p['states'],X[i:i+2]):reason='guided_'+why;break
                    bounds.append(p['code_upper'])
                if reason!='ok':break
            des[name]=dict(coefficients=co.tolist(),state_hashes=hs,basis=(D.T@L).tolist(),dose_min=float(dr.min()),dose_median=float(np.median(dr)),dose_max=float(dr.max()),max_code_upper=max(bounds) if bounds else None)
        attempts.append(dict(fraction=f,radius=rad,reason=reason))
        if reason=='ok':return dict(status='ok',radius=rad,attempts=attempts,mesh=mp,arms=des,guided_inradius=g,random_inradius=n)
    return dict(status='no_complete_matched_mesh',attempts=attempts,guided_inradius=g,random_inradius=n)


def full_logits(lm,r,x):
    ids=torch.tensor([lm.ids(r['text'])],device=lm.device);leaf=torch.tensor(x,device=lm.device,dtype=torch.float32);capture={}
    def hook(mod,inp,out):
        h=out[0] if isinstance(out,tuple) else out;require(h.ndim==3 and h.dtype==torch.float32,'expected FP32 hook');new=torch.cat([h[:,:-1,:],leaf[None,None,:]],1);capture['h']=new[0,-1].detach().cpu().numpy().copy();return (new,)+out[1:] if isinstance(out,tuple) else new
    handle=lm.blocks[lm.layer].register_forward_hook(hook)
    try:
        with torch.no_grad():lm.calls+=1;y=lm.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].float().cpu().numpy().copy()
    finally:handle.remove()
    require(np.array_equal(capture['h'],x) and np.isfinite(y).all(),'full vocabulary replay hook');return y


def measure_full(lm,r,X,expected=None):
    ys=[]
    for i,x in enumerate(X):
        a=full_logits(lm,r,x);c=full_logits(lm,r,x);require(np.array_equal(a,c),'full logits repeat mismatch')
        if expected is not None:require(np.array_equal(a[r['tokens']],expected[i]),'historical selected logits mismatch')
        ys.append(a)
        if (i+1)%64==0:print('  full vocab endpoints',i+1,'/',len(X),flush=True)
    return np.asarray(ys,dtype=np.float32)


def states_from_design(h,D,de):
    X=np.array([(h+a@D).astype(np.float32).astype(float) for a in np.asarray(de['coefficients'])]);require([state_hash(x) for x in X]==de['state_hashes'],'design state hashes');return X


def verify_design(de,h,D,c,cost,cap,budget=BUDGET):
    require(de['status']=='ok' and de['mesh']==b.compact_plan(b.plan(np.ones(5),budget,margin=1e6)),'matched mesh drift')
    rad=de['radius'];require(5e-6<rad<=.99*min(de['guided_inradius'],de['random_inradius']) and set(de['arms'])==set(ARMS),'matched radius/arms')
    for name,dd in de['arms'].items():
        co=np.asarray(dd['coefficients']);X=states_from_design(h,D,dd);V=np.asarray(dd['basis']);require(co.shape==(2*budget,len(D)) and V.shape==(D.shape[1],5) and len(set(dd['state_hashes']))==len(X),'matched receipt shapes')
        require(np.allclose((co[::2]+co[1::2])/2,c,atol=1e-12,rtol=0) and np.allclose((co-c)@D,rad*np.asarray(de['mesh']['vertices'])@V.T,atol=1e-8,rtol=0) and np.allclose(V.T@V,np.eye(5),atol=1e-8,rtol=0) and geom_ok(co,cost,v.CFG['rho'],cap) and all(is_budget(*co[i:i+2],*X[i:i+2],h,cost,v.CFG['rho'],cap) for i in range(0,len(X),2)),'matched geometry receipt')
        ds=np.linalg.norm(X[::2]-X[1::2],axis=1);require(np.max(abs(ds/(2*rad)-1))<=.01 and [float(ds.min()),float(np.median(ds)),float(ds.max())]==[dd['dose_min'],dd['dose_median'],dd['dose_max']],'matched physical dose mismatch')
        if name=='guided':require(dd['max_code_upper'] is not None and dd['max_code_upper']<=v.CFG['code_tol'],'guided code receipt')
    return True


def save_logits(path,Y):
    temp=path.with_suffix('.tmp');
    with temp.open('wb') as f:np.savez_compressed(f,logits=Y)
    temp.replace(path);return metric.sha(path)


def read_logits(path,sha):
    require(metric.sha(path)==sha,'full logits archive mismatch');
    with np.load(path,allow_pickle=False) as a:Y=a['logits']
    require(Y.dtype==np.float32 and np.isfinite(Y).all(),'stored full logits');return Y


def decision_stats(O,top=None,ab=None):
    l,h=O['margin'];l,h=l[:,0],h[:,0];p=O['pair_prob'];out=dict(margin_min_lower=float(l.min()),margin_max_upper=float(h.max()),margin_range_lower=max(0.,float(lo(l.max()-h.min()))),robust_pair_reversal=bool(l.max()>=.1 and h.min()<=-.1),robust_antipodal_reversals=int(np.sum(((l[::2]>=.1)&(h[1::2]<=-.1))|((l[1::2]>=.1)&(h[::2]<=-.1)))),pair_probability_range_lower=max(0.,float(lo(p[0].max()-p[1].min()))))
    if top is not None:
        t=np.array(top['top_tokens']);g=np.array(top['top_clearance_lower']);out.update(top_correct=int(sum(t==ab[0])),top_competitor=int(sum(t==ab[1])),distinct_top_tokens=int(len(set(t))),robust_candidate_switch=bool(np.any((t==ab[0])&(g>=.1)) and np.any((t==ab[1])&(g>=.1))),robust_any_top_switch=bool(len(set(t[g>=.1]))>1))
    return out


def evaluate(X,O,scales,native,fit,shared,basis,rad,cells,top=None,ab=None):
    Hlo,Hhi=phys.squared_interval(X);dx=np.maximum(0,lo(np.sqrt(Hlo)));dh=hi(np.sqrt(Hhi));idx=np.triu_indices(len(X),1);require(np.all(dx[idx]>0),'duplicate states');np.fill_diagonal(dh,0)
    A={k:distances(o) for k,o in O.items()};rep={};witness={};zero=np.zeros_like(dx);project=b.linear_distances(X,basis)[:2];ap,ah=A['panel_prob'];S=scales['panel_prob'];upper5=bool(np.all(ah[idx]<=lo(lo(2*S)*project[0][idx])))
    def add(name,Rl,Rh,meta,topology=False):
        require(np.all(Rl<=Rh),'representation distance order');d=dict(meta,metrics={},topology={});exp=float(hi(Rh[idx]/dx[idx]).max());d['expansion_upper']=exp
        for k,(a,z) in A.items():
            scale=scales[k]
            with np.errstate(over='ignore',divide='ignore'):
                critical=b.critical_gain(a,z,Rl,Rh,scale)
            d['metrics'][k]=dict(gains={str(t):(scalar_width(a,z,Rl,Rh,scale,t) if O[k][0].shape[1]==1 else b.width0(a,z,Rl,Rh,Hhi,scale,t)) for t in BETAS},critical=critical)
        if topology:
            for beta in (2.,500.):
                try:g,w=b.topology(ap,ah,Rh,Hhi,rad,S,cells,beta,upper5)
                except ValueError as e:
                    if 'fixed point overflow' not in str(e):raise
                    g=dict(method='fixed_point_overflow',direct={'0.0':False,'0.001':False},exact5={'0.0':False,'0.001':False});w=None
                d['topology'][str(beta)]=g
                if w is not None:witness[name+'/'+str(beta)]=w
        # Margin-preserving decoder conflict at fixed clearance 0.1.
        ml,mh=O['margin'];positive=ml[:,0]>=.1;negative=mh[:,0]<=-.1;conflict=(positive[:,None]&negative[None,:]) & (hi(hi(2*scales['margin'])*Rh)<lo(.2));d['robust_margin_conflict']=bool(np.any(conflict));d['robust_margin_conflict_pairs']=int(conflict.sum())
        rep[name]=d
    add('constant',zero,zero,{},True);add('identity',dx,dh,{})
    if native is not None:
        rl,rh=native;add('sae',rl,rh,{},True);s=max(1.,float(hi(rh[idx]/dx[idx]).max()));l=np.maximum(0,lo(rl/s));h=np.where(rh==0,0,hi(rh/s));np.fill_diagonal(l,0);np.fill_diagonal(h,0);add('sae_finite_unit',l,h,dict(metric_scale=s))
    for scope,ff in [('local',fit),('shared',shared or {})]:
        for method,U in ff.items():
            for k in RANKS:
                if U.shape[1]>=k:
                    l,h,s=b.linear_distances(X,U[:,:k]);add(f'{scope}_{method}_{k}',l,h,dict(metric_scale=s,rank=k))
    stats={k:dict(range_lower=float(a.max()),range_upper=float(z.max()),min_lower=float(O[k][0].min()),max_upper=float(O[k][1].max())) for k,(a,z) in A.items()}
    return dict(status='ok',states=len(X),physical_diameter_lower=float(dx.max()),physical_diameter_upper=float(dh.max()),scales=scales,output_stats=stats,decisions=decision_stats(O,top,ab),representations=rep,probability_projection_upper5=upper5),witness


def get_fit(root71,k,row,settings71,summary71=None):
    link=dict(settings_sha=batch.digest(settings71),context=k,stage='fit',source_files=row['files']);p=v.read_unit(root71/k/'fit.json',link)
    digest=batch.digest(p)
    if summary71 is not None:
        expected=[summary71['rows'][k][d]['fit_sha256'] for d in ('fiber','neutral') if summary71['rows'][k][d]['status']=='ok'];require(expected and all(x==digest for x in expected),'V71 fit summary receipt')
    return {x:np.asarray(y) for x,y in p['raw'].items()},digest


def cached_data(domain,folder,dest,row,r,raw,h,D,W,DE,ref,M,cost,s71,k):
    if domain=='fiber':
        p=batch.load(folder/'recentered.json')['payload'];a=row['arms']['recentered'];require(p['summary']==a and a['arithmetic_verified'],'cached fiber verification');q=p['raw'];X,Y,hs=phys.states(q['panel'],h,D,cost,v.CFG,r['cap']);z,e=phys.affine_enclosure(X,ref,W);require(np.array_equal(z,q['active_delta']) and np.array_equal(e,q['active_error']) and np.array_equal(DE,q['decoder_columns']),'cached affine mismatch');l,u=ar.decode_interval(z,e,DE);rl,_=b.decoded_distances(l,u);rh=metric.reconstruction_upper(z,e,DE);mp=batch.load(folder/'design.json')['payload']['raw']['mesh'];require(batch.digest(mp)==row['mesh_sha256'],'mesh mismatch');return X,Y,(rl,rh),D.T@M[:,:5],a['normalization_radius'],mp['cells'],hs
    link=dict(settings_sha=batch.digest(s71),context=k,source_files=row['files']);de=v.read_unit(dest/'neutral_design.json',dict(**link,stage='neutral_design'))['summary'];me=v.read_unit(dest/'neutral_measure.json',dict(**link,stage='neutral_measure',design_sha=batch.digest(de)));X,Y,hs=phys.states(me['raw']['panel'],h,D,cost,v.CFG,r['cap']);require(hs==de['state_hashes'],'neutral hashes');native=me['raw']['sae'];return X,Y,b.native_distances(native) if native['status']=='ok' else None,np.asarray(de['basis']),de['radius'],de['mesh']['cells'],hs


def aggregate(rows):
    groups={}
    for domain in DOMAINS:
        for fam,task,split in [('all','all','all'),('llama','all','all'),('qwen','all','all'),('all','ioi','all'),('all','subtraction','all'),('all','all','heldout'),('llama','all','heldout'),('qwen','all','heldout')]:
            keys=[k for k,r in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or r['task']==task) and (split=='all' or r['split']==split)];rr=[rows[k][domain] for k in keys if domain in rows[k]];ok=[r for r in rr if r['status']=='ok'];g=dict(planned=len(keys),observed=len(rr),completed=len(ok),statuses=dict(Counter(r['status'] for r in rr)),new_forwards=sum(r.get('new_forwards',0)+r.get('reference_forwards',0) for r in rr),decisions={},representations={},paired={})
            for name in ('robust_pair_reversal','robust_candidate_switch','robust_any_top_switch'):
                g['decisions'][name]=dict(tested=sum(name in r['decisions'] for r in ok),positive=sum(r['decisions'].get(name,False) for r in ok))
            g['median_physical_diameter_upper']=float(np.median([r['physical_diameter_upper'] for r in ok])) if ok else None
            g['outputs']={}
            for target in THRESH:
                os=[r['output_stats'][target] for r in ok if target in r['output_stats']]
                if os:g['outputs'][target]=dict(n=len(os),median_range_lower=float(np.median([x['range_lower'] for x in os])),max_range_lower=max(x['range_lower'] for x in os))
            for name in sorted({n for r in ok for n in r['representations']}):
                rs=[r['representations'][name] for r in ok if name in r['representations']];q=dict(completed=len(rs),metrics={},topology={},robust_margin_conflict=sum(s['robust_margin_conflict'] for s in rs))
                for target in THRESH:
                    ms=[s['metrics'][target] for s in rs if target in s['metrics']]
                    if not ms:continue
                    q['metrics'][target]={}
                    for beta in BETAS:
                        gg=[s['gains'][str(beta)] for s in ms];q['metrics'][target][str(beta)]=dict(median_lower=float(np.median([x['lower'] for x in gg])),median_upper=float(np.median([x['upper'] for x in gg])),exact_zero=sum(x['exact_zero'] for x in gg),thresholds={str(e):dict(insufficient=sum(x['lower']>e for x in gg),sufficient=sum(x['upper']<=e for x in gg)) for e in THRESH[target]})
                for beta in (2.,500.):
                    t=[s['topology'][str(beta)] for s in rs if str(beta) in s['topology']]
                    if t:q['topology'][str(beta)]=dict(tested=len(t),excluded={e:sum(a['direct'][e] for a in t) for e in ('0.0','0.001')},exact5={e:sum(a['exact5'][e] for a in t) for e in ('0.0','0.001')},methods=dict(Counter(a['method'] for a in t)))
                g['representations'][name]=q
            # Only prespecified matched-rank comparisons. Unresolved != equal.
            for rank in RANKS:
                comparisons=[(f'{scope}_supervised_{rank}',f'{scope}_{x}_{rank}') for scope in ('local','shared') for x in ('pca','random')]+[(f'local_supervised_{rank}',f'shared_supervised_{rank}')]
                for a,c in comparisons:
                    for target in THRESH:
                        pp=[]
                        for r in ok:
                            s=r['representations'];x=s.get(a,{}).get('metrics',{}).get(target);y=s.get(c,{}).get('metrics',{}).get(target)
                            if x and y:pp.append((x['gains']['2.0'],y['gains']['2.0']))
                        if pp:
                            win=sum(x['upper']<y['lower'] for x,y in pp);loss=sum(y['upper']<x['lower'] for x,y in pp);g['paired'][a+'/'+c+'/'+target]=dict(n=len(pp),a_better=win,b_better=loss,unresolved=len(pp)-win-loss)
            groups['/'.join((domain,fam,task,split))]=g
    paired={}
    for target in THRESH:
        ps=[]
        for r in rows.values():
            a=r.get('matched_guided',{});c=r.get('matched_random',{})
            if a.get('status')==c.get('status')=='ok' and target in a['output_stats'] and target in c['output_stats']:
                ps.append((a['output_stats'][target],c['output_stats'][target],a.get('representations',{}).get('sae',{}),c.get('representations',{}).get('sae',{})))
        if ps:
            p=dict(n=len(ps),guided_larger_range=sum(a['range_lower']>c['range_upper'] for a,c,*_ in ps),random_larger_range=sum(c['range_lower']>a['range_upper'] for a,c,*_ in ps));pp=[(a['metrics'][target]['gains']['2.0'],c['metrics'][target]['gains']['2.0']) for _,_,a,c in ps if a and c];p['sae_paired']=dict(n=len(pp),guided_larger=sum(a['lower']>c['upper'] for a,c in pp),random_larger=sum(c['lower']>a['upper'] for a,c in pp));paired[target]=p
    return groups,paired


def run(args):
    root=Path(args.root);r71=Path(args.root71);out=Path(args.output);require(all(p.resolve()!=out.resolve() and p.resolve() not in out.resolve().parents for p in (root,r71)),'output inside frozen input');out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');v.validate(m);require(m['manifest_sha256']==b.EXPECTED and v.hashes()==m['code_hashes'] and v.versions()==m['versions'],'frozen V70 provenance');require(metric.sha(root/'summary.json')==b.SOURCE_SUMMARY and metric.sha(r71/'summary.json')==SOURCE71 and metric.sha(b.__file__)==SCRIPT71,'source hashes')
    old=v.load_rows(root,m,False);s70=batch.load(root/'summary.json');s71=batch.load(r71/'summary.json');require(old==s70['rows'] and s70['complete'] and s71['complete'] and len(old)==64 and set(old)==set(s71['rows']),'source cohort');st71=s71['settings'];require(st71==batch.load(r71/'settings.json') and st71['source']==SCRIPT71 and st71['manifest']==b.EXPECTED,'V71 settings')
    # Freeze every consumed V71 fit/result/design/measurement file, not just the summary.
    dep={}
    for k,row in old.items():
        files=['fiber_result.json','neutral_result.json']
        if row['status']=='reference_eligible':files+=['fit.json','neutral_design.json']
        if s71['rows'][k]['neutral']['status']=='ok':files+=['neutral_measure.json']
        for name in files:
            p=r71/k/name;require(p.is_file(),'missing V71 dependency '+str(p));dep[k+'/'+name]=metric.sha(p)
    settings=dict(v71_dependencies=dep,protocol=PROTOCOL,source=metric.sha(__file__),v71_source=SCRIPT71,v71_summary=SOURCE71,v70_summary=b.SOURCE_SUMMARY,manifest=b.EXPECTED,seed=67,split='first 8 of each 16 task indices training, last 8 heldout',budget=BUDGET,betas=list(BETAS),ranks=list(RANKS),thresholds={k:list(x) for k,x in THRESH.items()},scope='posthoc V70/V71 eligible cohort; conditional panel probabilities cached; full-vocab fresh matched geometry; finite FP32 outputs')
    p=out/'settings.json'
    if p.exists():require(batch.load(p)==settings,'V72 settings changed')
    else:batch.atomic(p,settings)
    link0=dict(settings_sha=batch.digest(settings));rows={k:dict(task=r['task'],split=train_split(r['index'])) for k,r in old.items()};new=0;shared={}
    def link(k,stage,**extra):return dict(**link0,context=k,stage=stage,source_files=old[k]['files'],**extra)
    def load_result(k,dom):
        p=out/k/(dom+'_result.json')
        if p.exists():rows[k][dom]=v.read_unit(p,link(k,dom))['summary']
    for k in rows:
        for dom in DOMAINS:load_result(k,dom)
    def report():
        groups,paired=aggregate(rows);obs={d:groups[d+'/all/all/all']['observed'] for d in DOMAINS};done={d:obs[d]==64 for d in DOMAINS};summary=dict(settings=settings,complete=all(done.values()),domain_complete=done,groups=groups,matched_comparison=paired,rows=rows);batch.atomic(out/'summary.json',summary);batch.atomic(out/'progress.json',dict(observed=obs,complete=summary['complete'],domain_complete=done));print(' progress',obs,flush=True)
    report()
    if args.summary_only:return
    verify=args.verify
    def finish(path,lk,fn):
        if not verify:return v.unit(path,lk,fn)
        oldp=v.read_unit(path,lk);s,r=fn();require(oldp==dict(summary=s,raw=r),'V72 CPU replay mismatch '+str(path));return oldp
    def checkpoint(path,lk,fn):
        return v.read_unit(path,lk) if verify else v.unit(path,lk,fn)
    def shared_for(fam):
        if fam in shared:return shared[fam]
        keys=[k for k,r in old.items() if k.startswith(fam+'/') and train_split(r['index'])=='train' and r['status']=='reference_eligible'];receipts=[]
        for k in keys:
            f,dig=get_fit(r71,k,old[k],st71,s71);receipts.append(dig)
        lk=dict(**link0,family=fam,stage='shared_fit',training_keys=keys,training_fit_digests=receipts)
        def fn():
            rec=[]
            for k in keys:
                r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=b.context_reference(root/k,old[k]);f,_=get_fit(r71,k,old[k],st71,s71);rec.append((D,rx,ry,f))
            f,meta=shared_fit(rec,0 if fam=='llama' else 1);return dict(meta,training_keys=keys),{k:x.tolist() for k,x in f.items()}
        u=checkpoint(out/(fam+'_shared.json'),lk,fn);shared[fam]={k:np.asarray(x) for k,x in u['raw'].items()};return shared[fam]
    lm=enc=None;loaded=None;wmax=bmax=None
    try:
        if args.stage=='matched' and not verify:require(args.device==m['device'] and args.threads==m['threads'],'frozen inference device/threads')
        for k,row in old.items():
            fam=k.split('/')[0]
            if args.family and fam!=args.family:continue
            doms=DOMAINS[:2] if args.stage=='cached' else DOMAINS[2:]
            if verify:require(all(d in rows[k] for d in doms),'verify requires complete selected stage')
            elif all(d in rows[k] for d in doms):continue
            if args.limit and new>=args.limit:break
            new+=1;dest=out/k;dest.mkdir(parents=True,exist_ok=True);print(' START',k,args.stage,flush=True)
            if row['status']!='reference_eligible':
                for d in doms:
                    u=finish(dest/(d+'_result.json'),link(k,d),lambda:(dict(status='not_reference_eligible',reference_status=row['status']),{}));rows[k][d]=u['summary']
                report();continue
            folder=root/k;r,raw,h,D,W,DE,c,ref,M,cost,rx,ry=b.context_reference(folder,row);fit,fit_hash=get_fit(r71,k,row,st71,s71);sf=shared_for(fam) if rows[k]['split']=='heldout' else None;ab=r['candidate_tokens'];apos=[r['tokens'].index(t) for t in ab]
            if args.stage=='cached':
                scales=reference_scales(rx,outputs(ry,apos))
                for d in doms:
                    if d in rows[k] and not verify:continue
                    def fn():
                        q=s71['rows'][k][d];lk=dict(settings_sha=batch.digest(st71),context=k,stage=d,source_files=row['files']);u=v.read_unit(r71/k/(d+'_result.json'),lk);require(q==u['summary'],'V71 result mismatch')
                        if q['status']!='ok':return dict(status=q['status']),{}
                        require(q['fit_sha256']==fit_hash,'V71 fit receipt')
                        X,Y,nat,V,rad,cells,hs=cached_data(d,folder,r71/k,row,r,raw,h,D,W,DE,ref,M,cost,st71,k);require(len(X)==q['states'],'V71 state count');res,w=evaluate(X,outputs(Y,apos),scales,nat,fit,sf,V,rad,cells);res.update(domain=d,new_forwards=0,reference_overlap=len(set(hs)&{h for p in raw['reference'] for h in p['state_hashes']}));require(res['reference_overlap']==q['training_endpoint_overlap'],'V71 reference overlap mismatch');return res,dict(positive_weights=w)
                    u=finish(dest/(d+'_result.json'),link(k,d),fn);rows[k][d]=u['summary'];print(' result',k,d,u['summary']['status'],flush=True)
            else:
                def load_model():
                    nonlocal lm,enc,loaded,wmax,bmax
                    if loaded==fam:return
                    lm=enc=None;gc.collect();torch.cuda.empty_cache();ident=m['identities'][fam];require(batch.identity(ident['model'],ident['sae'],fam)==ident,'model identity');torch.manual_seed(67);torch.set_num_threads(args.threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;la=SimpleNamespace(model=ident['model'],device=args.device,dtype='fp32',layer=23)
                    if fam=='llama':enc=batch.EleutherEncoder(ident['sae'],args.threads);lm=batch.LlamaLM(la)
                    else:enc=batch.Encoder(ident['sae'],23,args.device);lm=batch.LM(la)
                    require(enc.k==b.NATIVE[fam],'SAE k');loaded=fam;wmax,bmax=enc.error_parameters() if fam=='llama' else (max(float(w.abs().max()) for w in enc.W.split(1024)),float(enc.b.abs().max()))
                def design_fn():
                    load_model();return matched_design(enc,r,h,D,c,M,cost,ref,wmax,bmax),{}
                de=checkpoint(dest/'matched_design.json',link(k,'matched_design'),design_fn)['summary']
                if de['status']!='ok':
                    for d in doms:
                        u=finish(dest/(d+'_result.json'),link(k,d),lambda:(dict(status=de['status']),{}));rows[k][d]=u['summary']
                    report();continue
                verify_design(de,h,D,c,cost,r['cap']);dh=batch.digest(de)
                def ref_fn():
                    load_model();before=lm.calls;center=full_logits(lm,r,ref);require(np.array_equal(center[r['tokens']],r['center_logits']),'center logits replay');Y=measure_full(lm,r,rx,ry);sha=save_logits(dest/'reference_logits.npz',Y);return dict(forwards=lm.calls-before,sha=sha),{}
                rr=checkpoint(dest/'full_reference.json',link(k,'full_reference',design=dh),ref_fn)['summary'];Y=read_logits(dest/'reference_logits.npz',rr['sha']);require(np.array_equal(Y[:,r['tokens']],ry),'reference selected logits');O,_=full_outputs(Y,r['tokens'],ab);scales=reference_scales(rx,O);del Y,O
                for arm,d in zip(ARMS,doms):
                    if d in rows[k] and not verify:continue
                    dd=de['arms'][arm];X=states_from_design(h,D,dd)
                    def meas():
                        load_model();before=lm.calls;Y=measure_full(lm,r,X);sha=save_logits(dest/(arm+'_logits.npz'),Y);native=b.native_codes(enc,X,fam,wmax,bmax);return dict(forwards=lm.calls-before,sha=sha,states=len(X),sae_status=native['status']),dict(sae=native)
                    u=checkpoint(dest/(arm+'_measure.json'),link(k,arm+'_measure',design=dh),meas);me=u['summary'];Y=read_logits(dest/(arm+'_logits.npz'),me['sha']);require(len(Y)==len(X),'logits row count');nat=u['raw']['sae'];require(len(nat['codes'])==len(X) and all(len(p['support'])==b.NATIVE[fam] for p in nat['codes']),'native receipt length/count')
                    def fn():
                        O,t=full_outputs(Y,r['tokens'],ab);native=b.native_distances(nat) if nat['status']=='ok' else None;res,w=evaluate(X,O,scales,native,fit,sf,np.asarray(dd['basis']),de['radius'],de['mesh']['cells'],t,ab);res.update(domain=d,design_sha=dh,measurement_sha=batch.digest(u),full_logits_sha=me['sha'],reference_logits_sha=rr['sha'],new_forwards=me['forwards'],reference_forwards=rr['forwards'] if arm=='guided' else 0,actual_pair_dose=dict(min=dd['dose_min'],median=dd['dose_median'],max=dd['dose_max']),ideal_radius=de['radius'],sae_status=me['sae_status'],max_guided_code_upper=dd['max_code_upper'],reference_overlap=len(set(dd['state_hashes'])&{h for p in raw['reference'] for h in p['state_hashes']}));return res,dict(positive_weights=w,output_bounds={k:[z.tolist() for z in a] for k,a in O.items()},top=t)
                    q=finish(dest/(d+'_result.json'),link(k,d),fn);rows[k][d]=q['summary'];del Y;print(' result',k,d,q['summary']['status'],flush=True)
            report()
        if verify:batch.atomic(out/('verification_'+args.stage+('_'+args.family if args.family else '')+'.json'),dict(settings_sha=batch.digest(settings),checked_contexts=new,stage=args.stage,scope='repeat of same interval and integer arithmetic, including full-vocabulary archive digests; no inference'))
    finally:
        lm=enc=None;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v70_prospective_67');p.add_argument('--root71',default='runs/v71_repbenchmark_67');p.add_argument('--output',default='runs/v72_behavior_67');p.add_argument('--stage',choices=('cached','matched'),default='cached');p.add_argument('--family',choices=('llama','qwen'));p.add_argument('--limit',type=int,default=0);p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--summary-only',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args();require(a.limit>=0 and not(a.verify and a.summary_only),'invalid options');out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a)
if __name__=='__main__':main()
