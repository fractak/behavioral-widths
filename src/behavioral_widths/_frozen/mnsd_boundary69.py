#!/usr/bin/env python3
"""V69: matched abstract antipodal meshes with optimized physical embeddings."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse, fcntl, gc
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
from scipy.optimize import linprog
import mnsd_batch63 as batch
import mnsd_review64 as ar
import mnsd_physical65 as phys
import mnsd_fullmetric66 as metric
import mnsd_matched67 as matched
import mnsd_dose68 as dose
from mnsd_finite_modes import ball_geometry
from mnsd_prospective_width import preflight
from mnsd_crossmodel_width import encode_state, compare_code
from mnsd_matched_controls import geom_ok
from mnsd_replication import state_hash, is_budget
from mnsd_sparse_highdim_width import plan, compact_plan, local_matrices
from mnsd_metric_certificate import quad_bounds

PROTOCOL='v69-boundary-adapted-simplicial-width'
INDICES=dose.INDICES
BUDGETS={4:192,5:512}
ARMS=('sphere','recentered','ellipsoid','radial')
EXPONENTS=(-1.,-.5,.5)
BLENDS=(.25,.5,1.)
CENTER_FRACTIONS=(.99,.75,.5,.25,.125,.0625)
SHRINK=(1.,.5,.25,.125)
CUT_ROUNDS=8
CUT_BATCH=64
EPS=dose.EPS
require=dose.require


def shapes(sv):
    s=np.asarray(sv,float);require(np.all(s>0),'invalid spectrum')
    out={}
    for e in EXPONENTS:
        a=(s/s.max())**e;a=np.maximum(.25,a/a.max());out[str(e)]=a
    return out


def center_lp(c,M,z,B,S,cost,rho,cap):
    """Propose center and inscribed radius with fixed active-score equations.
    Cutting planes for inactive support. Solver optimality is not a certificate.
    """
    n=len(c);S=np.asarray(S,int);inactive=np.ones(len(z),bool);inactive[S]=False
    A=B[S];v=np.linalg.norm(A,axis=1);A=A[v>1e-14]/v[v>1e-14,None]
    eq=np.column_stack([A,np.zeros(len(A))]);rhs=A@c
    floor=float((z[S]+B[S]@c).min());T=B@M
    # Active drift ideally zero. Include its norm in support constraints.
    active=float(np.linalg.norm(T[S],axis=1).max(initial=0))
    norms=np.linalg.norm(T,axis=1)+active
    base=np.vstack([np.column_stack([-np.eye(n),np.linalg.norm(M,axis=1)]),np.r_[np.ones(n),np.linalg.norm(M.sum(0))],np.r_[cost,np.linalg.norm(cost@M)]])
    b=np.r_[np.zeros(n),rho,cap];obj=np.r_[np.zeros(n),-1.]
    cuts=set();last=None;trace=[]
    for i in range(CUT_ROUNDS+1):
        ix=np.array(sorted(cuts),int);rows=np.column_stack([B[ix],norms[ix]]);vals=floor-z[ix]
        sc=np.maximum(np.linalg.norm(rows,axis=1),1e-12)
        U=np.vstack([base,rows/sc[:,None]]);u=np.r_[b,vals/sc]
        sol=linprog(obj,A_ub=U,b_ub=u,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
        entry=dict(iteration=i,cuts=len(ix),status=int(sol.status),message=sol.message);trace.append(entry)
        if not sol.success:break
        last=np.asarray(sol.x);viol=z+B@last[:-1]+last[-1]*norms-floor;viol[~inactive]=-np.inf
        entry['max_support_violation']=float(max(0.,viol.max(initial=-np.inf)))
        if entry['max_support_violation']<=1e-9 or i==CUT_ROUNDS:break
        ids=np.flatnonzero(viol>1e-9);ids=ids[np.argsort(-viol[ids],kind='stable')]
        new=[int(k) for k in ids if int(k) not in cuts][:CUT_BATCH]
        if not new:break
        cuts.update(new)
    return last,trace


def surrogate(P,sv,cells,L0):
    """Signed predicted worst-cell error score, using frozen linear model and
    ideal zero leakage. Used only for design selection, never as evidence."""
    P=np.asarray(P,float);rad=max(float(np.linalg.norm(P,axis=1).max()),1e-12)
    A,B=local_matrices(P/rad,P/rad*(np.asarray(sv)/L0),cells)
    C=(A*A+(A*A).transpose(0,2,1))*.5-4*B
    q=quad_bounds(C)[0].min();den=4*A.max()
    return float(q/den*rad*L0) if den>0 else 0.


def center_design(enc,h,D,c,M,shape,z,B,S,ref,cfg,cost,wmax,bmax,vertices,sv,cells,L0):
    lift=M*shape;sol,trace=center_lp(c,lift,z,B,S,cost,cfg['rho'],cfg['cap'])
    meta=dict(shape=shape.tolist(),solver=trace,status='no_center',attempts=[])
    if sol is None:return None,meta
    meta['lp_radius']=float(sol[-1]);meta['lp_center']=sol[:-1].tolist()
    for f in CENTER_FRACTIONS:
        cc=c+f*(sol[:-1]-c);xx=(h+cc@D).astype(np.float32).astype(float)
        if not geom_ok(cc[None,:],cost,cfg['rho'],cfg['cap']):why='geometry'
        elif not is_budget(cc,cc,xx,xx,h,cost,cfg['rho'],cfg['cap']):why='budget'
        else:
            refbound=compare_code(encode_state(enc,xx,wmax,bmax),ref,cfg)
            if refbound is None or refbound>cfg['code_tol']/2:why='code'
            else:
                ball=ball_geometry(cc,lift,z,B,S,cost,cfg['rho'],cfg['cap']);rad=ball['radius']
                if rad is None or rad<=5e-6:why='inradius'
                else:
                    P=.99*rad*vertices*shape;score=surrogate(P,sv,cells,L0)
                    meta.update(status='ok',center_fraction=f,center=cc.tolist(),center_hash=state_hash(xx),center_ref_bound=refbound,ball=ball,score=score)
                    return (cc,P),meta
        meta['attempts'].append(dict(fraction=f,reason=why))
    return None,meta


def ray_limits(c,M,V,z,B,S,cost,rho,cap,chunk=16):
    """Positive ray limits for each (not necessarily opposite) direction.
    Conservative numerical affine support bounds; all endpoints later checked.
    V is in orthonormal activation-mode coordinates, with unit rows."""
    scores=z+B@c;S=np.asarray(S,int);mask=np.ones(len(z),bool);mask[S]=False
    floor=float(scores[S].min());slack=floor-scores[mask];T=B@M
    require(np.min(c)>=-1e-10 and np.min(slack,initial=0)>=-1e-9,'ray center outside affine cell')
    out=[]
    def limit(a,b):
        aa,bb=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));v=np.full(aa.shape,np.inf)
        np.divide(np.maximum(aa,0),bb,out=v,where=bb>0);return v.min(axis=0)
    for start in range(0,len(V),chunk):
        v=V[start:start+chunk].T;P=M@v;F=T@v;drift=np.max(abs(F[S]),axis=0)
        q=np.minimum.reduce([limit(c[:,None],-P),limit(rho-c.sum(),P.sum(0)[None,:]),limit(cap-cost@c,(cost@P)[None,:]),limit(scores[S,None],-F[S])])
        if mask.any():q=np.minimum(q,limit(slack[:,None],F[mask]+drift))
        out.extend(q)
    out=np.asarray(out);require(np.isfinite(out).all() and np.all(out>0),'nonpositive/unbounded ray')
    return out


def radial_design(c,M,P,z,B,S,cost,cfg,sv,cells,L0):
    lengths=np.linalg.norm(P,axis=1);V=P/lengths[:,None]
    lim=ray_limits(c,M,V,z,B,S,cost,cfg['rho'],cfg['cap']);outer=np.maximum(lengths,.99*lim)
    # If numerical conservative support estimates cut a ray shorter than the
    # already feasible ellipsoid, retain its base length; check actual state.
    candidates=[];meta=[]
    for f in BLENDS:
        Q=V*(lengths+f*(outer-lengths))[:,None];score=surrogate(Q,sv,cells,L0);candidates.append(Q);meta.append(dict(blend=f,score=score,min_radius=float(np.linalg.norm(Q,axis=1).min()),max_radius=float(np.linalg.norm(Q,axis=1).max())))
    i=max(range(len(meta)),key=lambda j:(meta[j]['score'],j))
    return candidates[i],dict(candidates=meta,selected=meta[i],ray_limits=lim.tolist())


def prepare_panel(enc,h,D,c,M,P,ref,cfg,cost,wmax,bmax,fractions):
    """Vertex assignments are arbitrary physical states on an abstract sphere.
    Pair ordering is the abstract involution, not physical central symmetry."""
    attempts=[]
    for f in fractions:
        good=[];seen=set();why='ok'
        for i in range(0,len(P),2):
            co=c+f*(P[i:i+2]@M.T)
            # boundary_candidate with fraction 1 checks both endpoints against
            # the ORIGINAL reference, including quantized bins and budgets.
            p,why=dose.boundary_candidate(enc,h,D,c,co,1.,ref,cfg,cost,wmax,bmax)
            if p is None:break
            hh=[state_hash(x) for x in p['states']]
            if len(set(hh))!=2 or any(x in seen for x in hh):why='duplicate_endpoint';break
            seen.update(hh);good.append(p)
        attempts.append(dict(fraction=f,accepted=len(good),reason=why))
        if len(good)==len(P)//2:return good,f,attempts
    return None,None,attempts


def panel_run(lm,enc,r,h,D,c,M,P,mesh,ref,reference,cfg,cost,W,DE,wmax,bmax,eps=EPS,fractions=SHRINK,baseline_radius=None):
    if baseline_radius is None:
        pairs,f,attempts=prepare_panel(enc,h,D,c,M,P,ref,cfg,cost,wmax,bmax,fractions)
    else:
        pairs,n,attempts=preflight(enc,h,D,c,M,mesh['vertices'],2*baseline_radius,ref,cfg,cost,cfg['cap'],wmax,bmax,(1.,));f=1. if pairs is not None else None
    out=dict(status='no_complete_mesh' if pairs is None else 'ok',planned_pairs=len(P)//2,attempts=attempts)
    if pairs is None:return out,{}
    X,Y,raw,forwards=dose.measure_pairs(lm,r,pairs);center=(h+c@D).astype(np.float32).astype(float)
    rad=max(float(np.linalg.norm(P*f,axis=1).max()),5e-6) if baseline_radius is None else baseline_radius
    Z=((X-center)/rad)@(D.T@M);z,e=phys.affine_enclosure(X,reference,W)
    res,arrays=dose.certificate(X,Y,Z,rad,r['L0'],mesh['cells'],z,e,DE,eps)
    # For a task decision, replay the two measured margin extremes, not just
    # the best topological witness. No assertion about untested endpoints.
    stats=dose.margin_stats(Y,r);ids=stats['margin_extreme_indices'];vv=[];before=lm.calls
    for i in ids:
        a=dose.full_winner(lm,r,X[i],Y[i]);b=dose.full_winner(lm,r,X[i],Y[i]);require(a==b,'full-vocab replay mismatch');vv.append(a)
    ab=r['candidate_tokens'];stats['margin_extreme_full_vocab']=vv;stats['robust_full_candidate_switch']=bool(stats['robust_cross_pair_reversal'] and [v['top_token'] for v in vv]==[ab[1],ab[0]] and min(v['top_clearance'] for v in vv)>=.1)
    dist=np.array([p['distance'] for p in pairs]);out.update(**res,**stats,normalization_radius=rad,accepted_fraction=f,pairs=len(pairs),forwards=forwards+lm.calls-before,actual_dose_min=float(dist.min()),actual_dose_median=float(np.median(dist)),actual_dose_max=float(dist.max()),max_code_upper=max(p['code_upper'] for p in pairs),max_ref_bound=max(max(p['ref_bounds']) for p in pairs))
    return out,dict(panel=raw,decoder_columns=DE.tolist(),center=c.tolist(),reference_hash=state_hash(reference),ideal_coordinates=(P*f).tolist(),**arrays)


def design_all(enc,h,D,c,M,mesh,sv,z,B,S,ref,cfg,cost,wmax,bmax,L0,baseline_radius):
    vertices=mesh['vertices'];cells=mesh['cells'];base=vertices*baseline_radius
    designs={'sphere':(c,base)};meta={'sphere':dict(status='ok',radius=baseline_radius,score=surrogate(base,sv,cells,L0))}
    for name,shape in [('recentered',np.ones(len(sv))),*shapes(sv).items()]:
        d,info=center_design(enc,h,D,c,M,shape,z,B,S,ref,cfg,cost,wmax,bmax,vertices,sv,cells,L0);meta[name]=info
        if d is not None:designs[name]=d
    valid=[s for s in shapes(sv) if s in designs];meta['ellipsoid']=dict(status='no_center',candidates=valid);meta['radial']=dict(status='no_ellipsoid')
    if valid:
        chosen=max(valid,key=lambda s:meta[s]['score']);cc,P=designs[chosen];designs['ellipsoid']=(cc,P);meta['ellipsoid']=dict(status='ok',selected=chosen,score=meta[chosen]['score'],candidates=valid)
        try:
            Q,info=radial_design(cc,M,P,z,B,S,cost,cfg,sv,cells,L0);designs['radial']=(cc,Q);meta['radial']=dict(status='ok',**info)
        except ValueError as exc:meta['radial']=dict(status='ray_design_failed',reason=str(exc))
    return {k:v for k,v in designs.items() if k in ARMS},meta


def analyze(lm,enc,r,h,D,cfg,wmax,bmax,family,old,folder,link,progress,budgets=BUDGETS,eps=EPS):
    folder.mkdir(parents=True,exist_ok=True);c=np.asarray(r['center_coefficients']);reference=(h+c@D).astype(np.float32).astype(float);require(state_hash(reference)==r['center_hash'],'reference hash')
    cfg=dict(cfg,cap=r['cap']);ref=encode_state(enc,reference,wmax,bmax);require(set(ref[2])==set(r['center_support']) and compare_code(ref,ref,cfg) is not None,'reference code')
    z,B=enc.affine(h,D);cost=np.linalg.norm(D,axis=1);M=np.asarray(r['mode_coefficient_directions']).T;sv=np.asarray(r['spectrum']);require(np.allclose((D.T@M).T@(D.T@M),np.eye(15),atol=1e-8,rtol=0) and np.max(abs(B[ref[2]]@M))<=1e-8,'frozen modes')
    S=np.sort(ref[2]);ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy();DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy()
    row=dict(status='ok',index=r['index'],task=r['task'],L0=r['L0'],panels={},files={})
    for dim,budget in budgets.items():
        lift=M[:,:dim];mesh=plan(sv[:dim]/r['L0'],budget,margin=1e6);require(len(mesh['vertices'])==2*budget,'mesh budget');mp=compact_plan(mesh);mh=batch.digest(mp);prior=old['panels'][str(dim)];require(mh==prior['mesh_sha256'],'v68 mesh mismatch')
        base=prior['doses']['near_boundary'];require(base['status']=='ok','v68 baseline incomplete');lk=dict(**link,dimension=dim,mesh_sha256=mh);path=folder/f'dim{dim}_design.json'
        def create():
            designs,meta=design_all(enc,h,D,c,lift,mesh,sv[:dim],z,B,S,ref,cfg,cost,wmax,bmax,r['L0'],base['radius']);return dict(metadata=meta,designs={k:[cc.tolist(),P.tolist()] for k,(cc,P) in designs.items()}),dict(mesh=mp)
        design=dose.unit(path,dict(**lk,stage='design'),create);row['files'][path.name]=metric.sha(path);row['panels'][str(dim)]=dict(mesh_sha256=mh,design=design['metadata'],arms={});print(' dimension',dim,'designs',list(design['designs']),flush=True)
        for arm in ARMS:
            path=folder/f'dim{dim}_{arm}.json';print(' arm',dim,arm,flush=True)
            def run():
                if arm not in design['designs']:return dict(status='design_unavailable',planned_pairs=budget),{}
                cc,P=map(np.asarray,design['designs'][arm]);return panel_run(lm,enc,r,h,D,cc,lift,P,mesh,ref,reference,cfg,cost,W,DE,wmax,bmax,eps,(1.,) if arm=='sphere' else SHRINK,base['radius'] if arm=='sphere' else None)
            a=dose.unit(path,dict(**lk,arm=arm,design_sha256=batch.digest(design)),run);row['panels'][str(dim)]['arms'][arm]=a;row['files'][path.name]=metric.sha(path);progress(f'dim{dim}_{arm}',a['status']);print(' result',a['status'],a.get('gains',{}).get('fixed_500',{}).get('raw_lower'),flush=True)
            if arm=='sphere':
                require(a['status']=='ok','v68 baseline unexpectedly failed')
                # Baseline should reproduce v68 at the same geometry. Keep a
                # diagnostic rather than claim bit identity without raw hashes.
                row['panels'][str(dim)]['baseline_delta']=a['gains']['fixed_500']['raw_lower']-base['gains']['fixed_500']['raw_lower']
                row['panels'][str(dim)]['baseline_reproduced']=all(a['gains'][k]==v for k,v in base['gains'].items());require(row['panels'][str(dim)]['baseline_reproduced'],'v68 baseline gain replay mismatch')
    return row


def counts(rows):
    good=[r for r in rows.values() if r['status']=='ok'];out=dict(observed=len(rows),eligible=len(good),statuses=dict(Counter(r['status'] for r in rows.values())),panels={})
    for dim in BUDGETS:
        for arm in ARMS:
            p=[r['panels'][str(dim)]['arms'][arm] for r in good if str(dim) in r['panels']];q=[v for v in p if v['status']=='ok'];a=dict(completed=len(q),statuses=dict(Counter(v['status'] for v in p)),pairs=sum(v['pairs'] for v in q),forwards=sum(v['forwards'] for v in q),robust_reversals=sum(v['robust_cross_pair_reversal'] for v in q),full_switches=sum(v['robust_full_candidate_switch'] for v in q),settings={})
            for name in dose.stability(1.,1.):
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];v=[x['raw_lower'] for x in g];paired=[(r['panels'][str(dim)]['arms']['sphere'],r['panels'][str(dim)]['arms'][arm]) for r in good if str(dim) in r['panels']];paired=[(s['gains'][name]['raw_lower'],t['gains'][name]['raw_lower']) for s,t in paired if s['status']==t['status']=='ok' and s['gains'][name]['status']==t['gains'][name]['status']=='ok'];a['settings'][name]=dict(excluded=sum(x['rank_excluded'] for x in g),exact=sum(x['exact_dimension']==dim for x in g),median_lower=float(np.median(v)) if v else None,max_lower=max(v,default=None),direct={str(e):sum(x['direct'][str(e)] for x in g) for e in EPS},direct_exact={str(e):sum(x['direct'][str(e)] and x['upper_dimension']==dim for x in g) for e in EPS},all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in g),paired_n=len(paired),paired_improved=sum(t>s for s,t in paired),median_paired_delta=float(np.median([t-s for s,t in paired])) if paired else None)
            a['median_dose']=float(np.median([x['actual_dose_median'] for x in q])) if q else None
            a['max_dose']=max((x['actual_dose_max'] for x in q),default=None)
            a['max_margin_gap']=max((x['max_margin_gap'] for x in q),default=None)
            for name in a['settings']:
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];a['settings'][name]['median_k0_lower']=float(np.median([x['k0_pair_lower'] for x in g])) if g else None
            out['panels'][f'{dim}/{arm}']=a
    out['matched_comparisons']={}
    for dim in BUDGETS:
        for a,b in [('sphere','recentered'),('sphere','ellipsoid'),('recentered','ellipsoid'),('ellipsoid','radial'),('sphere','radial')]:
            p=[(r['panels'][str(dim)]['arms'][a],r['panels'][str(dim)]['arms'][b]) for r in good if str(dim) in r['panels']];p=[(x,y) for x,y in p if x['status']==y['status']=='ok'];o={}
            for name in ('fixed_500','fixed_1000','absolute'):
                g=[(x['gains'][name],y['gains'][name]) for x,y in p];delta=[y['raw_lower']-x['raw_lower'] for x,y in g];o[name]=dict(n=len(g),improved=sum(t>0 for t in delta),worsened=sum(t<0 for t in delta),tied=sum(t==0 for t in delta),median_delta=float(np.median(delta)) if delta else None,new_at_001=sum(not x['direct']['0.001'] and y['direct']['0.001'] for x,y in g),lost_at_001=sum(x['direct']['0.001'] and not y['direct']['0.001'] for x,y in g))
            out['matched_comparisons'][f'{dim}/{a}_to_{b}']=o
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--physical',default='runs/v65_logits_67');p.add_argument('--controls',default='runs/v67_controls_67');p.add_argument('--dose',default='runs/v68_dose_67');p.add_argument('--output-dir',default='runs/v69_boundary_67');p.add_argument('--limit',type=int,default=0);p.add_argument('--family',choices=batch.FAMILIES);p.add_argument('--summary-only',action='store_true');a=p.parse_args();require(a.limit>=0,'bad limit')
    root,physical,controls,prior,out=map(Path,(a.root,a.physical,a.controls,a.dose,a.output_dir));out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');batch.validate_manifest(m);v=batch.load(physical/'summary.json');w=batch.load(controls/'summary.json');u=batch.load(prior/'summary.json');uh=metric.sha(prior/'summary.json')
    ph=metric.sha(physical/'summary.json');wh=metric.sha(controls/'summary.json');require(v['settings']['manifest_sha256']==m['manifest_sha256'] and v['settings']['replay_logits'] and len(v['rows'])==64,'need complete v65 replay')
    require(w['complete'] and w['settings']['protocol']==matched.PROTOCOL and w['settings']['physical_sha256']==ph and w['settings']['manifest_sha256']==m['manifest_sha256'] and w['settings']['indices']==list(INDICES) and len(w['rows'])==16,'need matching complete v67')
    require(batch.code_hashes()==m['code_hashes'],'original source mismatch')
    helper={Path(x.__file__).name:metric.sha(x.__file__) for x in (ar,phys,metric,matched)};require(w['settings']['script_sha256']==helper['mnsd_matched67.py'] and all(helper[k]==sha for k,sha in w['settings']['helper_hashes'].items()),'v67 helper mismatch')
    require(u['complete'] and u['settings']['protocol']==dose.PROTOCOL and u['settings']['physical_sha256']==ph and u['settings']['controls_sha256']==wh and u['settings']['manifest_sha256']==m['manifest_sha256'] and u['settings']['indices']==list(INDICES) and len(u['rows'])==16,'need matching complete v68');require(u['settings']['script_sha256']==metric.sha(dose.__file__) and u['settings']['helper_hashes']==helper,'v68 helper mismatch');helper['mnsd_dose68.py']=metric.sha(dose.__file__)
    settings=dict(protocol=PROTOCOL,manifest_sha256=m['manifest_sha256'],physical_sha256=ph,controls_sha256=wh,dose_sha256=uh,script_sha256=metric.sha(__file__),helper_hashes=helper,indices=list(INDICES),budgets={str(k):v for k,v in BUDGETS.items()},arms=list(ARMS),exponents=list(EXPONENTS),blends=list(BLENDS),center_fractions=list(CENTER_FRACTIONS),shrink=list(SHRINK),cut_rounds=CUT_ROUNDS,cut_batch=CUT_BATCH,eps=list(EPS),seed=67,scope='retrospective v68 matched topology; frozen linear surrogate geometry optimization; finite FP32 outputs and IEEE arithmetic assumptions')
    dest=out/'summary.json';done=0
    with (out/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);data=batch.load(dest) if dest.exists() else dict(settings=settings,rows={});require(data['settings']==settings,'resume settings changed')
        for key,row in data['rows'].items():
            for name,sha in row.get('files',{}).items():require(metric.sha(out/key/name)==sha,'checkpoint hash mismatch '+key+'/'+name)
        if a.summary_only:
            data['counts']=counts(data['rows']);batch.atomic(dest,data);print(data['counts'],flush=True);return
        for fam in batch.FAMILIES:
            if a.family and fam!=a.family:continue
            todo=[s for s in m['specs'] if s['index'] in INDICES and f'{fam}/{s["index"]:03d}' not in data['rows']]
            if not todo:continue
            ident=m['identities'][fam];mo,sa=ident['model'],ident['sae'];require(batch.identity(mo,sa,fam)==ident,'model/SAE fingerprint mismatch')
            import scipy,transformers
            require(m['versions']==dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__),'software mismatch')
            torch.manual_seed(67);torch.set_num_threads(m['threads']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;la=SimpleNamespace(model=mo,device=m['device'],dtype='fp32',layer=23)
            if fam=='llama':enc=phys.EleutherEncoder(sa,m['threads']);wmax,bmax=enc.error_parameters();lm=phys.LlamaLM(la)
            else:enc=phys.Encoder(sa,23,m['device']);wmax=max(float(x.abs().max()) for x in enc.W.split(1024));bmax=float(enc.b.abs().max());lm=phys.LM(la)
            try:
                for s in todo:
                    key=f'{fam}/{s["index"]:03d}';r=batch.read_record(batch.record_path(root,fam,s['index']),m,fam,s);old=v['rows'][key];control=w['rows'][key];previous=u['rows'][key];rh=batch.digest(r);require(old['record_sha256']==rh==control['record_sha256']==previous['record_sha256'] and old['status']==r['status'],'source record mismatch');print(key,control['status'],flush=True)
                    def progress(stage,status):batch.atomic(out/'progress.json',dict(context=key,stage=stage,status=status,finished_contexts=len(data['rows']),planned_contexts=16));print(' unit',key,stage,status,flush=True)
                    if previous['status']=='ok':
                        require(control['status']=='ok','v68 eligibility mismatch')
                        require(r['status']=='ok' and old['arithmetic_inputs_verified'] and old['endpoint_logit_replay'] and old['max_logit_replay_error']==0,'unverified context');h,D,err=phys.replay_donors(lm,r,m['cfg']['replay_tol']);require(err==0,'donor replay mismatch')
                        link=dict(settings_sha256=batch.digest(settings),record_sha256=rh,context=key);row=analyze(lm,enc,r,h,D,m['cfg'],wmax,bmax,fam,previous,out/key,link,progress)
                    else:row=dict(status=previous['status'] if previous['status'].startswith('source_') else 'source_'+previous['status'],index=s['index'],task=s['task'])
                    row['record_sha256']=rh;data['rows'][key]=row;data['complete']=len(data['rows'])==16;data['counts']=counts(data['rows']);batch.atomic(dest,data);done+=1;progress('context_complete','ok');print('progress',len(data['rows']),'/',16,flush=True)
                    if a.limit and done>=a.limit:return
            finally:del lm,enc;gc.collect();torch.cuda.empty_cache()
        if data.get('complete'):batch.atomic(out/'progress.json',dict(status='complete',finished_contexts=16,planned_contexts=16))
        print(data['counts'],flush=True)
if __name__=='__main__':main()
