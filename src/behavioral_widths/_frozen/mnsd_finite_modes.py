"""V44: finite secants of frozen v43 modes and numerical continuous-ball geometry.
No learned features or behavioral dose selection. No formal nonlinear certificate.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_completion_v34_core import source, resolved_settings, sha, CONFIG_KEYS, load_anchor
from mnsd_replication import state_hash
from mnsd_topk import support
from mnsd_matched_controls import preflight, geom_ok, cert, FRACTIONS, unit_role, METHODS
from mnsd_minimal_completion import helmert, vector_jacobian


def ball_geometry(c,P,z,B,S,cost,rho,cap):
    """For coefficients c+P@v, ||v||<=r, compute numerical inradius.
    P columns lift orthonormal activation modes. Support inequalities and
    selected-score positivity included; ideal real arithmetic, no FP proof.
    """
    c=np.asarray(c); P=np.asarray(P); cost=np.asarray(cost); S=np.asarray(S)
    if np.any(c<0) or c.sum()>rho or cost@c>cap:
        return dict(radius=0.,limiting='center_outside_budget',bounds={})
    bounds={}
    def add(name,slack,norm):
        slack,norm=np.broadcast_arrays(np.asarray(slack,float),np.asarray(norm,float))
        if np.any(slack<0):bounds[name]=0.;return
        good=norm>0
        if np.any(good):bounds[name]=float(np.min(slack[good]/norm[good]))
    add('nonnegative',c,np.linalg.norm(P,axis=1));add('mass',rho-c.sum(),np.linalg.norm(P.sum(0)));add('cost',cap-cost@c,np.linalg.norm(cost@P))
    scores=z+B@c; T=B@P; other=np.ones(len(z),bool);other[S]=False
    add('active_positive',scores[S],np.linalg.norm(T[S],axis=1))
    for i in S:
        name='support_order';slack=scores[i]-scores[other];norm=np.linalg.norm(T[other]-T[i],axis=1)
        if len(slack):
            prior=bounds.get(name);add(name,slack,norm)
            if prior is not None:bounds[name]=min(prior,bounds.get(name,prior))
    if not bounds:return dict(radius=None,limiting='unbounded',bounds={})
    key=min(bounds,key=bounds.get)
    return dict(radius=bounds[key],limiting=key,bounds=bounds,active_score_null_error=float(np.max(abs(T[S]),initial=0)))


def fixed_logits(lm,text,tokens,patch):
    ids=torch.tensor([lm.ids(text)],device=lm.device);leaf=torch.tensor(patch,device=lm.device,dtype=torch.float32);capture={}
    def hook(mod,inp,out):
        h=out[0] if isinstance(out,tuple) else out
        if h.ndim!=3 or h.dtype!=torch.float32:raise RuntimeError('expected FP32 output')
        new=torch.cat([h[:,:-1,:],leaf[None,None,:]],1);capture['h']=new[0,-1].detach().cpu().numpy().copy()
        return (new,)+out[1:] if isinstance(out,tuple) else new
    handle=lm.blocks[lm.layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            lm.calls+=1;out=lm.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False);v=out.logits[0,-1,tokens].float().cpu().numpy().astype(float)
    finally:handle.remove()
    if not np.array_equal(capture['h'],patch) or not np.isfinite(v).all():raise RuntimeError('finite replay mismatch')
    return v


def summarize_matrix(pred,actual,ideal):
    """Columns are secants, not a Jacobian or uniform error bound."""
    sp=np.linalg.svd(pred,compute_uv=False);sa=np.linalg.svd(actual,compute_uv=False);si=np.linalg.svd(ideal,compute_uv=False)
    return dict(predicted_spectrum=sp.tolist(),observed_spectrum=sa.tolist(),ideal_spectrum=si.tolist(),operator_error=float(np.linalg.norm(actual-pred,2)),ideal_operator_error=float(np.linalg.norm(actual-ideal,2)),max_column_error=float(np.max(np.linalg.norm(actual-pred,axis=0))),observed_rank_at_threshold={str(e):int(sum(sa>e)) for e in (.025,.05,.1,.2)})


def prepare(enc,h,D,c,p,n,S,center,cfg,cap,wmax,bmax,cost):
    x,why=preflight(enc,h,D,c,p,n,S,center,cfg,cap,wmax,bmax,cost)
    if x is not None and max(x['ref_bounds'])>cfg['code_tol']/2:
        return None,'cross_panel_code_bound'
    return x,why


def run(a):
    keys=('source','prospective','factorial','minimal');hashes={k+'_sha256':sha(getattr(a,k)) for k in keys};src=source(a.source);cfg=resolved_settings(src,a.source,a.discovery);prev=source(a.prospective);fac=source(a.factorial);audit=source(a.minimal)
    if audit['settings'].get('protocol')!='v43-local-multioutput-svd' or fac['settings'].get('protocol')!='v382-common-center-matched-dose':raise ValueError('prior protocol mismatch')
    for k in ('source','prospective','factorial'):
        if audit['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('minimal provenance mismatch '+k)
    for k in ('source','prospective'):
        if fac['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('factorial provenance mismatch '+k)
    for k,p in zip(CONFIG_KEYS,(a.model,a.sae)):
        if sha(Path(p)/'config.json')!=cfg[k]:raise ValueError('config mismatch '+k)
    rows=audit['anchors'];fby={r['index']:r for r in fac['anchors'] if r['status']=='ok'};by={r['index']:r for r in prev['anchors']}
    if len(rows)!=20 or len({r['index'] for r in rows})!=20 or set(fby)!={r['index'] for r in rows}:raise ValueError('expected full v43 panel')
    settings=dict(seed=67,protocol='v44-frozen-multioutput-finite-modes',**hashes,model=a.model,sae=a.sae,device=a.device,fractions=list(FRACTIONS),code_reference='frozen_center',cross_panel_half_bound=True);out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item());H=helmert(16)
    for r in rows[:a.anchors] if a.anchors else rows:
        idx=r['index']
        if any(x['index']==idx for x in data['anchors']):continue
        start=lm.calls,lm.grads;s=by[idx];f=fby[idx];h,D=load_anchor(lm,s,cfg['replay_tol']);z,B=enc.affine(h,D);c=np.array(r['center_coefficients']);t,ab=s['text'],s['tokens'];cost=np.linalg.norm(D,axis=1);cap=s['panel']['cap'];co={k:np.array(f['methods'][k]['coefficients']) for k in METHODS}
        for k in METHODS:
            if not np.allclose(c,co[k].mean(0),atol=1e-10,rtol=0) or [state_hash(h+x@D) for x in co[k]]!=f['methods'][k]['state_hashes']:raise RuntimeError('historical factorial mismatch')
        center=(h+c@D).astype(np.float32).astype(float);S=support(enc.encode(center),enc.k)
        if state_hash(center)!=r['center_hash'] or cert(enc,center,center,cfg,wmax,bmax) is None:
            # A center whose own quantization is uncertain cannot serve as a shared code reference.
            if state_hash(center)!=r['center_hash']:raise RuntimeError('center hash mismatch')
            data['anchors'].append(dict(index=idx,status='center_code_uncertain',forwards=lm.calls-start[0],gradients=0));atomic(out,data);continue
        P=np.asarray(r['mode_coefficient_directions'],float).T;V=D.T@P
        if P.shape!=(len(D),15) or not np.allclose(V.T@V,np.eye(15),atol=1e-8,rtol=0) or np.max(abs(B[S]@P))>1e-8:raise RuntimeError('saved modes invalid')
        hh,m,tok,vals,J=vector_jacobian(lm,t,ab,center);ideal=J@V;ss=np.asarray(r['panels']['16']['singular_values']);gram=ideal.T@ideal
        if not np.array_equal(hh,center) or tok!=r['tokens'] or np.max(abs(vals-np.asarray(r['center_logits'])))>cfg['replay_tol'] or np.max(abs(gram-np.diag(ss**2)))>1e-5:raise RuntimeError('historical spectrum replay mismatch')
        _,n=unit_role(co['gradient'],D);rec=dict(index=idx,status='ok',tokens=tok,center_hash=r['center_hash'],center_audit_status=r.get('center_audit_status','legacy_strict_ok'),role_distance=n,ball=ball_geometry(c,P,z,B,S,cost,cfg['rho'],cap),spectrum=ss.tolist(),attempts=[],panels=[])
        cache={}
        def candidate(i,j):
            key=(i,j)
            if key not in cache:
                cache[key]=prepare(enc,h,D,c,P[:,i],n*FRACTIONS[j],S,center,cfg,cap,wmax,bmax,cost)
                if cache[key][0] is None:rec['attempts'].append([i+1,FRACTIONS[j],cache[key][1]])
            return cache[key][0]
        common=None
        for j in range(len(FRACTIONS)):
            if all(candidate(i,j) is not None for i in range(15)):common=j;break
        def measure(indices,js,label):
            pred=[];actual=[];modes=[]
            for i,j in zip(indices,js):
                x=candidate(i,j);st=x['states'];v=[fixed_logits(lm,t,tok,s) for s in st];repeat=[fixed_logits(lm,t,tok,s) for s in st[::-1]][::-1];err=float(np.max(np.abs(np.array(v)-np.array(repeat))))
                if err>cfg['replay_tol']:raise RuntimeError('vector replay mismatch')
                delta=st[0]-st[1];p=J@delta/x['distance'];obs=H@(v[0]-v[1])/x['distance'];pred.append(p);actual.append(obs)
                modes.append(dict(mode=i+1,fraction=FRACTIONS[j],distance=x['distance'],coefficients=x['coefficients'],state_hashes=[state_hash(s) for s in st],ref_bounds=x['ref_bounds'],code_upper=x['code_upper'],logits=[q.tolist() for q in v],repeat_max_error=err,predicted=p.tolist(),observed=obs.tolist(),direction_error=float(np.linalg.norm(delta/x['distance']-V[:,i]))))
            res=dict(label=label,modes=modes)
            if modes:res.update(summarize_matrix(np.array(pred).T,np.array(actual).T,ideal[:,indices]))
            return res
        if common is not None:
            rec['panels'].append(measure(list(range(15)),[common]*15,'common'))
            if common+1<len(FRACTIONS) and all(candidate(i,common+1) is not None for i in range(15)):
                rec['panels'].append(measure(list(range(15)),[common+1]*15,'half'))
        else:
            ids=[];js=[]
            for i in range(15):
                j=next((j for j in range(len(FRACTIONS)) if candidate(i,j) is not None),None)
                if j is not None:ids.append(i);js.append(j)
            rec['panels'].append(measure(ids,js,'individual_fallback'));rec['status']='no_common_dose'
        rec.update(forwards=lm.calls-start[0],gradients=lm.grads-start[1]);data['anchors'].append(rec);atomic(out,data);print('anchor',idx,rec['status'],'ball',rec['ball']['radius'],'panels',[(p['label'],len(p['modes']),p.get('ideal_operator_error')) for p in rec['panels']],flush=True)
    data.update(complete=len(data['anchors'])==len(rows),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)


def main():
    p=argparse.ArgumentParser()
    for k in ('source','prospective','factorial','minimal','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--discovery');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0:p.error('invalid anchors')
    run(a)
if __name__=='__main__':main()
