#!/usr/bin/env python3
"""V68: frozen-cohort dose response and donor-hull witness search. Seed 67.
Finite measured domains; no claim of optimality or natural dimensionality.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse, fcntl, gc, time, math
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
from mnsd_prospective_width import preflight
from mnsd_crossmodel_width import encode_state, compare_code
from mnsd_matched_controls import reachable, geom_ok
from mnsd_replication import state_hash, is_budget
from mnsd_finite_modes import ball_geometry, fixed_logits
from mnsd_minimal_completion import vector_jacobian
from mnsd_sparse_highdim_width import plan, compact_plan
from mnsd_metric_certificate import quad_bounds, helmert

PROTOCOL='v68-dose-response-boundary-search'
INDICES=matched.INDICES
BUDGETS={2:32,3:96,4:192,5:512}
DOSES=('half_v67','v67','near_boundary')
BETAS=(0.,500.,1000.)
EPS=(0.,1e-5,5e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1)
FRACTIONS=tuple(2.**-i for i in range(9))
CUT_ROUNDS=8
CUT_BATCH=64
RANDOM_OBJECTIVES=16

def require(ok,msg):
    if not ok:raise ValueError(msg)

def bound_pair(A,R,Hhi,L,K):
    """Lower bounds on W0 and on Wk for EVERY k, respectively."""
    D=ar.down(A-ar.up(K*R));U=ar.up(np.sqrt(Hhi))
    v=np.maximum(0,ar.down(D/2));w=np.maximum(0,ar.down(ar.down(D-ar.up(L*U))/2))
    np.fill_diagonal(v,0);np.fill_diagonal(w,0)
    i,j=np.unravel_index(v.argmax(),v.shape)
    return dict(k0_pair_lower=float(v[i,j]),k0_pair=[int(i),int(j)],all_rank_pair_lower=float(w.max()))

def intrinsic_upper(Y,Hlo):
    """Outward upper on measured full-dimensional contrast slope; a chosen
    empirical scale, not a bound on unmeasured behavior."""
    i,j=np.triu_indices(len(Y),1);m=0.
    for start in range(0,len(i),8192):
        p,q=i[start:start+8192],j[start:start+8192];_,dy=ar.behavior(Y,p,q)
        dx=np.maximum(0,ar.down(np.sqrt(Hlo[p,q])))
        if np.any(dx<=0):raise ValueError('duplicate/uncertain physical states')
        m=max(m,float(ar.up(dy/dx).max(initial=0)))
    return m

def stability(L0,relative):
    # All are exact chosen binary64 scales. Relative is diagnostic, post-measurement.
    return {**{f'fixed_{int(b)}':(L0,b) for b in BETAS},'absolute':(.5,1000.),'intrinsic':(relative,500.)}

def certificate(X,Y,Z,rad,L0,cells,z,e,DE,eps=EPS):
    Hlo,Hhi=phys.squared_interval(X);B=phys.B_upper(Hhi,cells,rad)
    Araw=metric.behavior_lower(Y);Rraw=metric.reconstruction_upper(z,e,DE)
    relative=intrinsic_upper(Y,Hlo);cells=np.asarray(cells,int);i,j=cells[:,:,None],(cells^1)[:,None,:]
    _,cross_hi=ar.behavior(Y,i,j);gains={};weights={};projections={};k=cells.shape[1]-1
    for name,(scale0,beta) in stability(L0,relative).items():
        if not scale0>1e-12:
            gains[name]=dict(status='zero_scale');continue
        a,d,_,scale=metric.normalized(Araw,Rraw,Hhi,rad,scale0)
        A,D=a[i,j],d[i,j];den=ar.up(4*ar.up(cross_hi/ar.down(rad*scale0)).max())
        C=ar.matrix_int(A,D,B,2.,beta,0.)
        _,_,w,_,_=quad_bounds(C.astype(float)/ar.S)
        q=ar.lower(C,w);qmin=int(q.min())
        raw=max(0.,float(ar.down(ar.down(ar.down(qmin/ar.S)/den)*scale))) if den>0 else 0.
        direct={}
        for t in eps:
            # The exact minimum of the quadratic is nonincreasing in epsilon.
            # A nonpositive witness LOWER bound is merely inconclusive.
            if qmin<=0:direct[str(t)]=False;continue
            if t==0:direct[str(t)]=True;continue
            Ce=ar.matrix_int(A,D,B,2.,beta,float(ar.up(t/scale)))
            qe=q-np.max(C-Ce,axis=(1,2))
            # Exact witness recheck only for cells where the transfer bound fails.
            bad=qe<=0
            if np.any(bad):qe[bad]=np.maximum(qe[bad],ar.lower(Ce[bad],w[bad]))
            direct[str(t)]=bool(qe.min()>0)
        # Round K upward and L upward for lower-bound pair certificates.
        # Exact topological proof uses real products of chosen scale and beta.
        pair=bound_pair(Araw,Rraw,Hhi,float(ar.up(2*scale0)),float(ar.up(beta*scale0)))
        # Upper bound ignores source representation. Test full projected coordinates
        # after finite nonexpansiveness contraction; no orthogonality assumption.
        if scale0 not in projections:projections[scale0]=phys.projection_check(Hlo,Y,Z,rad,scale0)
        proj=projections[scale0]
        gains[name]=dict(status='ok',L=2*scale0,K=beta*scale0,scale=scale0,beta=beta,q_int=qmin,raw_lower=raw,rank_excluded=bool(qmin>0),exact_dimension=k+1 if qmin>0 and proj['pass_all'] else None,upper_dimension=k+1 if proj['pass_all'] else None,direct=direct,projection=proj,**pair)
        weights[name]=w.tolist()
    return dict(excluded_rank=k,relative_scale_upper=relative,diameter_lower=float(Araw.max()),max_reconstruction_distance_upper=float(Rraw.max()),gains=gains),dict(weights=weights,B_upper=B.tolist(),projected_coordinates=Z.tolist(),active_delta=z.tolist(),active_error=e.tolist())

def measure_pairs(lm,r,pairs,progress=True):
    X=[];Y=[];raw=[];before=lm.calls
    for i,p in enumerate(pairs):
        xs=p['states'];ys=np.array([fixed_logits(lm,r['text'],r['tokens'],x) for x in xs]);ys2=np.array([fixed_logits(lm,r['text'],r['tokens'],x) for x in xs[::-1]])[::-1]
        require(np.array_equal(ys,ys2),'endpoint logit replay mismatch')
        X.extend(xs);Y.extend(ys);raw.append(dict({k:v for k,v in p.items() if k!='states'},state_hashes=[state_hash(x) for x in xs],logits=ys.tolist(),repeat_error=0.))
        if progress and (i+1)%128==0:print('  measured',i+1,'/',len(pairs),flush=True)
    return np.asarray(X),np.asarray(Y),raw,lm.calls-before

def margin_stats(Y,r):
    ab=[r['tokens'].index(a) for a in r['candidate_tokens']];m=Y[:,ab[0]]-Y[:,ab[1]]
    i,j=int(np.argmin(m)),int(np.argmax(m));p=m.reshape(-1,2)
    return dict(min_margin=float(m[i]),max_margin=float(m[j]),max_margin_gap=float(m[j]-m[i]),margin_extreme_indices=[i,j],robust_cross_pair_reversal=bool(m[i]<=-.1 and m[j]>=.1),robust_antipodal_or_candidate_reversals=int(np.sum((p.min(1)<=-.1)&(p.max(1)>=.1))))

def panel_run(lm,enc,r,h,D,c,center,ref,M,mesh,rad,cfg,cost,W,DE,wmax,bmax,eps=EPS):
    # Never replace the intended dose or incomplete mesh with a smaller success.
    pairs,n,attempts=preflight(enc,h,D,c,M,mesh['vertices'],2*rad,ref,cfg,cost,cfg['cap'],wmax,bmax,(1.,))
    out=dict(status='no_complete_mesh' if pairs is None else 'ok',radius=rad,attempts=attempts,planned_pairs=len(mesh['vertices'])//2)
    if pairs is None:return out,{}
    X,Y,raw,forwards=measure_pairs(lm,r,pairs);rad=n/2;Z=((X-center)/rad)@(D.T@M);z,e=phys.affine_enclosure(X,center,W)
    res,arrays=certificate(X,Y,Z,rad,r['L0'],mesh['cells'],z,e,DE,eps)
    out.update(**res,**margin_stats(Y,r),pairs=len(pairs),forwards=forwards,max_code_upper=max(p['code_upper'] for p in pairs),actual_dose_min=min(p['distance'] for p in pairs),actual_dose_max=max(p['distance'] for p in pairs))
    return out,dict(panel=raw,decoder_columns=DE.tolist(),**arrays)

def lp_extremes(c,D,A,cost,rho,cap,g,support=None):
    """Linear surrogate optimization. Optional support separation by cutting
    planes, followed by actual FP32 state and full SAE checks by caller.
    A solver result is a proposal, not a certified optimum.
    """
    obj=D@g;norm=np.max(abs(obj))
    if norm<=1e-14:return None,{'status':'zero_objective'}
    A=np.asarray(A,float);n=np.linalg.norm(A,axis=1);A=A[n>1e-14]/n[n>1e-14,None]
    U=np.vstack([np.ones(len(c)),cost/max(cap,1e-12)]);b=np.array([rho,1.])
    if support is not None:
        z,B,S=support;S=np.asarray(S,int);sc=z+B@c;mask=np.ones(len(z),bool);mask[S]=False
        floor=float(sc[S].min());gap=floor-float(sc[mask].max()) if mask.any() else 0.
        if gap<0:raise ValueError('center support inconsistent with affine geometry')
        # Leave a fraction of center slack, capped at 1e-6 score units.
        threshold=floor-min(1e-6,.1*gap)
    co=[];logs=[]
    for sign in (-1,1):
        cuts=set();last=None;trace=[]
        for iteration in range(CUT_ROUNDS+1):
            if cuts:
                ids=np.array(sorted(cuts));R=B[ids];rhs=threshold-z[ids];scale=np.maximum(np.linalg.norm(R,axis=1),1e-12)
                uu=np.vstack([U,R/scale[:,None]]);bb=np.concatenate([b,rhs/scale])
            else:uu,bb=U,b
            sol=linprog(sign*obj/norm,A_ub=uu,b_ub=bb,A_eq=A,b_eq=A@c,bounds=(0,None),method='highs')
            entry=dict(iteration=iteration,cuts=len(cuts),lp_status=int(sol.status),message=sol.message);trace.append(entry)
            if not sol.success:break
            last=np.asarray(sol.x)
            if support is None:break
            violation=z+B@last-threshold;violation[~mask]=-np.inf
            entry['max_support_violation']=float(max(0.,violation.max(initial=-np.inf)))
            if entry['max_support_violation']<=1e-9:break
            if iteration==CUT_ROUNDS:break
            ids=np.flatnonzero(violation>1e-9);ids=ids[np.argsort(-violation[ids],kind='stable')];new=[int(i) for i in ids if int(i) not in cuts][:CUT_BATCH]
            if not new:break
            cuts.update(new)
        logs.append(trace)
        if last is None:return None,dict(status='lp_failed',solver_traces=logs)
        co.append(last)
    co=np.stack(co);return co,dict(status='ok',solver_traces=logs,relaxed_objective_span=float((co[0]-co[1])@obj),affine_residual=float(np.max(abs(co@A.T-(A@c)),initial=0.)))

def boundary_candidate(enc,h,D,c,co,f,ref,cfg,cost,wmax,bmax):
    # Interpolate independently toward both LP endpoints; may be asymmetric.
    coef=c+f*(co-c);cap=cfg['cap'];rho=cfg['rho']
    if not geom_ok(coef,cost,rho,cap):return None,'geometry'
    X=np.array([(h+x@D).astype(np.float32).astype(float) for x in coef]);dist=float(np.linalg.norm(X[0]-X[1]))
    if dist<=1e-5:return None,'distance'
    if not is_budget(*coef,*X,h,cost,rho,cap):return None,'budget'
    checks=[encode_state(enc,x,wmax,bmax) for x in X];b=[compare_code(x,ref,cfg) for x in checks];p=compare_code(*checks,cfg)
    if p is None or any(x is None or x>cfg['code_tol']/2 for x in b):return None,'code'
    return dict(states=X,coefficients=coef.tolist(),distance=dist,ref_bounds=b,code_upper=p,fraction=f),'ok'

def objective_set(lm,r,center,D,B,S,c):
    hh,_,tok,vals,J=vector_jacobian(lm,r['text'],r['candidate_tokens'],center)
    require(np.array_equal(hh,center) and tok==r['tokens'] and np.array_equal(vals,np.asarray(r['center_logits'])),'center Jacobian replay mismatch')
    P=reachable(D,B[S],c);Q=D.T@P;require(Q.shape[1]>=15,'fiber rank')
    U,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    require(np.allclose(sv,np.asarray(r['spectrum']),rtol=1e-4,atol=1e-7),'historical sensitivity mismatch')
    ab=[tok.index(x) for x in r['candidate_tokens']];v=np.zeros(len(tok));v[ab[0]]=1.;v[ab[1]]=-1.
    margin=J.T@(helmert(len(tok))@v)
    guided={'margin':margin,**{f'mode{i+1:02d}':J.T@U[:,i] for i in range(15)}}
    rng=np.random.default_rng(np.random.SeedSequence([67,6801,r['index']]))
    R=rng.normal(size=(RANDOM_OBJECTIVES,Q.shape[1]));R/=np.linalg.norm(R,axis=1,keepdims=True)
    random={f'random{i+1:02d}':Q@v for i,v in enumerate(R)}
    return dict(guided=guided,random=random),sv

def boundary_stats(X,Y,z,e,DE,r,raw,ids):
    # Deduplicate exact FP32 states; verify consistent outputs across all repeats.
    keep=[];seen={}
    for i in ids:
        k=state_hash(X[i])
        if k in seen:require(np.array_equal(X[i],X[seen[k]]) and np.array_equal(Y[i],Y[seen[k]]),'duplicate output mismatch')
        else:seen[k]=i;keep.append(i)
    if len(keep)<2:return dict(status='insufficient_states',distinct_states=len(keep))
    xx,yy=X[keep],Y[keep];hl,hu=phys.squared_interval(xx);A=metric.behavior_lower(yy);R=metric.reconstruction_upper(z[keep],e[keep],DE)
    relative=intrinsic_upper(yy,hl);gains={}
    for name,(s,b) in stability(r['L0'],relative).items():
        if s<=1e-12:continue
        p=bound_pair(A,R,hu,float(ar.up(2*s)),float(ar.up(b*s)));p['k0_pair']=[keep[j] for j in p['k0_pair']];p.update(L=2*s,K=b*s);gains[name]=p
    ab=[r['tokens'].index(a) for a in r['candidate_tokens']];m=yy[:,ab[0]]-yy[:,ab[1]];i,j=int(m.argmin()),int(m.argmax())
    return dict(status='ok',distinct_states=len(keep),relative_scale_upper=relative,gains=gains,diameter_lower=float(A.max()),max_activation_distance=float(ar.up(np.sqrt(hu.max()))),max_reconstruction_distance_upper=float(R.max()),min_margin=float(m[i]),max_margin=float(m[j]),max_margin_gap=float(m[j]-m[i]),margin_extreme_indices=[keep[i],keep[j]],robust_cross_pair_reversal=bool(m[i]<=-.1 and m[j]>=.1))

def full_winner(lm,r,x,expected):
    """Replay one selected endpoint, capture full-vocabulary winner and gap.
    This is a descriptive FP32 measurement, not a numerical real-model bound."""
    ids=torch.tensor([lm.ids(r['text'])],device=lm.device);leaf=torch.tensor(x,device=lm.device,dtype=torch.float32);capture={}
    def hook(mod,inp,out):
        h=out[0] if isinstance(out,tuple) else out
        require(h.ndim==3 and h.dtype==torch.float32,'expected FP32 hook')
        new=torch.cat([h[:,:-1,:],leaf[None,None,:]],1);capture['h']=new[0,-1].detach().cpu().numpy().copy()
        return (new,)+out[1:] if isinstance(out,tuple) else new
    handle=lm.blocks[lm.layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            lm.calls+=1;y=lm.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits[0,-1].float().cpu().numpy().astype(float)
    finally:handle.remove()
    require(np.array_equal(capture['h'],x) and np.isfinite(y).all() and np.array_equal(y[r['tokens']],expected),'full-vocab replay mismatch')
    # Argmax and maximum of all other entries; tie gives clearance 0.
    top=int(np.argmax(y));other=float(max(y[:top].max(initial=-np.inf),y[top+1:].max(initial=-np.inf)))
    return dict(top_token=top,top_clearance=float(y[top]-other))

def boundary_run(lm,enc,r,h,D,c,center,ref,z,B,cfg,cost,W,DE,wmax,bmax):
    objectives,sv=objective_set(lm,r,center,D,B,ref[2],c);pairs=[];attempts=[];groups={'guided':[],'random':[]}
    for group,items in objectives.items():
        for name,g in items.items():
            co,info=lp_extremes(c,D,B[ref[2]],cost,cfg['rho'],cfg['cap'],g,(z,B,ref[2]));rec=dict(group=group,objective=name,**info,attempts=[]);attempts.append(rec)
            if co is None:continue
            rec['lp_coefficients']=co.tolist();rec['objective_vector']=g.tolist();accepted=None
            for f in FRACTIONS:
                p,why=boundary_candidate(enc,h,D,c,co,f,ref,cfg,cost,wmax,bmax);rec['attempts'].append(dict(fraction=f,reason=why))
                if p is not None:accepted=f;break
            if accepted is None:continue
            # Largest passing dyadic fraction, plus precommitted half/quarter.
            # No observed behavior is used to select these doses.
            for f in (accepted,accepted/2,accepted/4):
                if f!=accepted:
                    p,why=boundary_candidate(enc,h,D,c,co,f,ref,cfg,cost,wmax,bmax);rec['attempts'].append(dict(fraction=f,reason=why))
                if p is None:continue
                p.update(group=group,objective=name);groups[group].extend([2*len(pairs),2*len(pairs)+1]);pairs.append(p)
            print(' boundary',group,name,'accepted',accepted,flush=True)
    out=dict(status='ok' if pairs else 'no_valid_pairs',objectives=len(attempts),accepted_objectives=sum(any(a['reason']=='ok' for a in x['attempts']) for x in attempts),pairs=len(pairs),spectrum=sv.tolist(),attempts_summary=[dict(group=x['group'],objective=x['objective'],status=x['status'],attempts=x['attempts']) for x in attempts])
    if not pairs:return out,dict(attempts=attempts)
    X,Y,raw,forwards=measure_pairs(lm,r,pairs);z,e=phys.affine_enclosure(X,center,W)
    out.update(forwards=forwards,max_code_upper=max(p['code_upper'] for p in pairs),max_pair_distance=max(p['distance'] for p in pairs),**margin_stats(Y,r));out['groups']={k:boundary_stats(X,Y,z,e,DE,r,raw,ids) for k,ids in {**groups,'all':list(range(len(X)))}.items()}
    # Verify actual full-vocabulary decisions at the selected margin extrema
    # in each group. Deduplicate the small confirmation set.
    before=lm.calls;verified={}
    for g in out['groups'].values():
        if g['status']!='ok':continue
        ids=g['margin_extreme_indices'];vv=[]
        for i in ids:
            if i not in verified:
                a=full_winner(lm,r,X[i],Y[i]);b=full_winner(lm,r,X[i],Y[i]);require(a==b,'full-vocab decision replay mismatch');verified[i]=a
            vv.append(verified[i])
        g['margin_extreme_full_vocab']=vv
        ab=r['candidate_tokens'];g['robust_full_candidate_switch']=bool(g['robust_cross_pair_reversal'] and [v['top_token'] for v in vv]==[ab[1],ab[0]] and min(v['top_clearance'] for v in vv)>=.1)
    out['forwards']+=lm.calls-before;out['full_vocab_replay_forwards']=lm.calls-before
    print(' boundary primary', {k:dict(k0=v['gains']['fixed_500']['k0_pair_lower'],margin_gap=v['max_margin_gap'],full_switch=v['robust_full_candidate_switch']) for k,v in out['groups'].items() if v['status']=='ok'},flush=True)
    return out,dict(attempts=attempts,panel=raw,active_delta=z.tolist(),active_error=e.tolist(),decoder_columns=DE.tolist())

def unit(path,link,fn):
    """Atomic receipt per panel. Never accept stale settings or altered records."""
    if path.exists():
        e=batch.load(path);require(e['link']==link and e['sha256']==batch.digest(e['payload']),'unit receipt mismatch '+str(path));print('  resumed',path.name,flush=True);return e['payload']['summary']
    summary,raw=fn();payload=dict(summary=summary,raw=raw);batch.atomic(path,dict(link=link,sha256=batch.digest(payload),payload=payload));return summary

def analyze(lm,enc,r,h,D,cfg,wmax,bmax,family,old,folder,link,progress,budgets=BUDGETS,eps=EPS):
    folder.mkdir(parents=True,exist_ok=True);c=np.asarray(r['center_coefficients']);center=(h+c@D).astype(np.float32).astype(float);require(state_hash(center)==r['center_hash'],'center mismatch')
    cfg=dict(cfg,cap=r['cap']);ref=encode_state(enc,center,wmax,bmax);require(set(ref[2])==set(r['center_support']) and compare_code(ref,ref,cfg) is not None,'center code mismatch')
    z,B=enc.affine(h,D);cost=np.linalg.norm(D,axis=1);M=np.asarray(r['mode_coefficient_directions']).T;sv=np.asarray(r['spectrum']);require(M.shape==(len(D),15),'mode shape')
    require(np.allclose((D.T@M).T@(D.T@M),np.eye(15),atol=1e-8,rtol=0) and np.max(abs(B[ref[2]]@M))<=1e-8,'invalid frozen modes')
    S=np.sort(ref[2]);ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy();DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy()
    base=float(old['common_radius']);result=dict(status='ok',task=r['task'],index=r['index'],L0=r['L0'],v67_radius=base,panels={});files={}
    path=folder/'boundary.json';result['boundary']=unit(path,dict(**link,stage='boundary'),lambda:boundary_run(lm,enc,r,h,D,c,center,ref,z,B,cfg,cost,W,DE,wmax,bmax));files[path.name]=metric.sha(path);progress('boundary',result['boundary']['status'])
    for dim,budget in budgets.items():
        lift=M[:,:dim];ball=ball_geometry(c,lift,z,B,ref[2],cost,cfg['rho'],cfg['cap']);rad=ball['radius'];require(rad is not None and rad>0,'invalid numerical ball')
        mesh=plan(sv[:dim]/r['L0'],budget,margin=1e6);require(len(mesh['vertices'])==2*budget,'mesh budget');mp=compact_plan(mesh);mh=batch.digest(mp);mpath=folder/f'mesh{dim}.json'
        if mpath.exists():require(batch.digest(batch.load(mpath))==mh,'mesh mismatch')
        else:batch.atomic(mpath,mp)
        files[mpath.name]=metric.sha(mpath);result['panels'][str(dim)]=dict(ball=ball,mesh_sha256=mh,doses={})
        for label,dose in zip(DOSES,(base/2,base,.99*rad)):
            print(' rank',dim-1,label,'radius',dose,flush=True);path=folder/f'dim{dim}_{label}.json';lk=dict(**link,mesh_sha256=mh,dimension=dim,dose=label,radius=dose)
            def run():
                if dose<=5e-6 or dose>rad*(1+1e-10):return dict(status='outside_ball',radius=dose,planned_pairs=budget),{}
                return panel_run(lm,enc,r,h,D,c,center,ref,lift,mesh,dose,cfg,cost,W,DE,wmax,bmax,eps)
            o=unit(path,lk,run);files[path.name]=metric.sha(path);result['panels'][str(dim)]['doses'][label]=o;progress(f'dim{dim}_{label}',o['status'])
            print('  result',o['status'],o.get('gains',{}).get('fixed_500',{}).get('raw_lower'),flush=True)
    result['files']=files
    return result

def counts(rows):
    good=[r for r in rows.values() if r['status']=='ok'];out=dict(observed=len(rows),eligible=len(good),statuses=dict(Counter(r['status'] for r in rows.values())),panels={},boundary={})
    for dim in BUDGETS:
        for dose in DOSES:
            p=[r['panels'][str(dim)]['doses'][dose] for r in good];q=[v for v in p if v['status']=='ok'];a=dict(completed=len(q),statuses=dict(Counter(v['status'] for v in p)),pairs=sum(v['pairs'] for v in q),forwards=sum(v['forwards'] for v in q),settings={})
            for name in stability(1.,1.):
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];a['settings'][name]=dict(excluded=sum(x['rank_excluded'] for x in g),exact=sum(x['exact_dimension']==dim for x in g),median_lower=float(np.median([x['raw_lower'] for x in g])) if g else None,max_lower=max((x['raw_lower'] for x in g),default=None),direct={str(e):sum(x['direct'][str(e)] for x in g) for e in EPS},all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in g),median_k0_lower=float(np.median([x['k0_pair_lower'] for x in g])) if g else None,max_k0_lower=max((x['k0_pair_lower'] for x in g),default=None),direct_exact={str(e):sum(x['direct'][str(e)] and x['upper_dimension']==dim for x in g) for e in EPS})
            out['panels'][f'{dim}/{dose}']=a
    for name in ('guided','random','all'):
        g=[r['boundary']['groups'][name] for r in good if r['boundary']['status']=='ok' and r['boundary']['groups'][name]['status']=='ok'];v=[x['gains']['fixed_500']['k0_pair_lower'] for x in g];out['boundary'][name]=dict(completed=len(g),median_k0_lower=float(np.median(v)) if v else None,max_k0_lower=max(v,default=None),above={str(e):sum(x>e for x in v) for e in (.001,.01,.03,.1,.3,1.)},robust_reversal_contexts=sum(x['robust_cross_pair_reversal'] for x in g),robust_full_switch_contexts=sum(x['robust_full_candidate_switch'] for x in g),max_margin_gap=max((x['max_margin_gap'] for x in g),default=None))
    out['boundary_pairs']=sum(r['boundary']['pairs'] for r in good);out['boundary_forwards']=sum(r['boundary'].get('forwards',0) for r in good)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--physical',default='runs/v65_logits_67');p.add_argument('--controls',default='runs/v67_controls_67');p.add_argument('--output-dir',default='runs/v68_dose_67');p.add_argument('--limit',type=int,default=0);p.add_argument('--family',choices=batch.FAMILIES);p.add_argument('--summary-only',action='store_true');a=p.parse_args();require(a.limit>=0,'bad limit')
    root,physical,controls,out=map(Path,(a.root,a.physical,a.controls,a.output_dir));out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');batch.validate_manifest(m);v=batch.load(physical/'summary.json');w=batch.load(controls/'summary.json')
    ph=metric.sha(physical/'summary.json');wh=metric.sha(controls/'summary.json');require(v['settings']['manifest_sha256']==m['manifest_sha256'] and v['settings']['replay_logits'] and len(v['rows'])==64,'need complete v65 replay')
    require(w['complete'] and w['settings']['protocol']==matched.PROTOCOL and w['settings']['physical_sha256']==ph and w['settings']['manifest_sha256']==m['manifest_sha256'] and w['settings']['indices']==list(INDICES) and len(w['rows'])==16,'need matching complete v67')
    require(batch.code_hashes()==m['code_hashes'],'original source mismatch')
    helper={Path(x.__file__).name:metric.sha(x.__file__) for x in (ar,phys,metric,matched)};require(w['settings']['script_sha256']==helper['mnsd_matched67.py'] and all(helper[k]==sha for k,sha in w['settings']['helper_hashes'].items()),'v67 helper mismatch')
    settings=dict(protocol=PROTOCOL,manifest_sha256=m['manifest_sha256'],physical_sha256=ph,controls_sha256=wh,script_sha256=metric.sha(__file__),helper_hashes=helper,indices=list(INDICES),budgets={str(k):b for k,b in BUDGETS.items()},doses=list(DOSES),boundary_fractions=list(FRACTIONS),boundary_cut_rounds=CUT_ROUNDS,boundary_cut_batch=CUT_BATCH,random_objectives=RANDOM_OBJECTIVES,beta=list(BETAS),eps=list(EPS),seed=67,scope='retrospective fixed cohorts; dose meshes use frozen spectrum; boundary LP proposals checked against actual code; finite FP32 outputs; IEEE arithmetic assumptions')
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
                    key=f'{fam}/{s["index"]:03d}';r=batch.read_record(batch.record_path(root,fam,s['index']),m,fam,s);old=v['rows'][key];control=w['rows'][key];rh=batch.digest(r);require(old['record_sha256']==rh==control['record_sha256'] and old['status']==r['status'],'source record mismatch');print(key,control['status'],flush=True)
                    def progress(stage,status):batch.atomic(out/'progress.json',dict(context=key,stage=stage,status=status,finished_contexts=len(data['rows']),planned_contexts=16));print(' unit',key,stage,status,flush=True)
                    if control['status']=='ok':
                        require(r['status']=='ok' and old['arithmetic_inputs_verified'] and old['endpoint_logit_replay'] and old['max_logit_replay_error']==0,'unverified context');h,D,err=phys.replay_donors(lm,r,m['cfg']['replay_tol']);require(err==0,'donor replay mismatch')
                        link=dict(settings_sha256=batch.digest(settings),record_sha256=rh,context=key);row=analyze(lm,enc,r,h,D,m['cfg'],wmax,bmax,fam,control,out/key,link,progress)
                    else:row=dict(status=control['status'] if control['status'].startswith('source_') else 'source_'+control['status'],index=s['index'],task=s['task'])
                    row['record_sha256']=rh;data['rows'][key]=row;data['complete']=len(data['rows'])==16;data['counts']=counts(data['rows']);batch.atomic(dest,data);done+=1;progress('context_complete','ok');print('progress',len(data['rows']),'/',16,flush=True)
                    if a.limit and done>=a.limit:return
            finally:del lm,enc;gc.collect();torch.cuda.empty_cache()
        if data.get('complete'):batch.atomic(out/'progress.json',dict(status='complete',finished_contexts=16,planned_contexts=16))
        print(data['counts'],flush=True)
if __name__=='__main__':main()
