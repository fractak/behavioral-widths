"""v49: test frozen v48 encoders on new, gradient-selected within-context pairs.
No refitting, no behavioral dose selection, no claim of global completeness.
"""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ARMS=(('joint',3),('joint',13),('frozen',13))
LIMIT=1.0
LEAK_TOL=1e-5
EPS=(0.,.0001,.0005,.001,.002,.005)

def worst_direction(J,Q,U):
    """Strongest local output response in the common kernel of U^T and existing fiber."""
    J,Q,U=map(lambda x:np.asarray(x,float),(J,Q,U))
    if not all(np.isfinite(x).all() for x in (J,Q,U)):raise ValueError('nonfinite input')
    if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),rtol=0,atol=1e-8):raise ValueError('fiber basis not orthonormal')
    if not np.allclose(U.T@U,np.eye(U.shape[1]),rtol=0,atol=1e-8):raise ValueError('augmentation not orthonormal')
    _,s,V=np.linalg.svd(U.T@Q,full_matrices=True)
    rank=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    N=V[rank:].T
    if not N.shape[1]:return None,0.,rank
    _,s,W=np.linalg.svd(J@Q@N,full_matrices=False)
    if not len(s) or s[0]<=1e-12:return None,0.,rank
    v=N@W[0]
    if np.linalg.norm(U.T@Q@v)>1e-8:raise ValueError('kernel direction leakage')
    return v,float(s[0]),rank

def obstruction(delta,dy,U,L=LIMIT):
    """Recorded-pair endpoint error lower bound for any L-Lipschitz decoder."""
    delta,dy,U=map(lambda x:np.asarray(x,float),(delta,dy,U))
    if L<0 or not np.isfinite(L) or not all(np.isfinite(x).all() for x in (delta,dy,U)):raise ValueError('invalid pair')
    d=float(np.linalg.norm(delta)); z=float(np.linalg.norm(U.T@delta)); b=float(np.linalg.norm(dy))
    if d<=0:raise ValueError('duplicate endpoints')
    # Numerical, not interval-certified. Small guard on recorded norms only.
    guard=1e-10*max(1.,b,z)
    lower=max(0.,(b-L*z-guard)/2)
    return dict(activation_distance=d,coordinate_distance=z,output_distance=b,normalized_slope=b/d,required_L=(b/z if z>0 else None),zero_coordinate_collision=(z==0 and b>0),endpoint_error_lower=lower,excluded_eps=[e for e in EPS if lower>e])

def run(a):
    import torch
    from mnsd_models_v251 import LM,Encoder,atomic
    from mnsd_completion_v34_core import source,resolved_settings,sha,CONFIG_KEYS,load_anchor
    from mnsd_replication import state_hash
    from mnsd_topk import support
    from mnsd_matched_controls import reachable,cert,FRACTIONS
    from mnsd_minimal_completion import vector_jacobian,helmert
    from mnsd_finite_modes import prepare,fixed_logits
    keys=('source','prospective','minimal','finite','shared');hs={k+'_sha256':sha(getattr(a,k)) for k in keys}
    src=source(a.source);cfg=resolved_settings(src,a.source,a.discovery);prev=source(a.prospective);loc=source(a.minimal);fin=source(a.finite);shared=source(a.shared)
    for o,protocol in [(loc,'v43-local-multioutput-svd'),(fin,'v44-frozen-multioutput-finite-modes'),(shared,'v48-shared-completion')]:
        if not o.get('complete') or o['settings'].get('protocol')!=protocol or o['settings'].get('seed')!=67:raise ValueError('invalid historical run '+protocol)
    for o,ks in [(loc,('source','prospective')),(fin,('source','prospective','minimal')),(shared,('source','prospective','minimal','finite'))]:
        for k in ks:
            if o['settings'].get(k+'_sha256')!=hs[k+'_sha256']:raise ValueError('historical provenance '+k)
    for k,p in zip(CONFIG_KEYS,(a.model,a.sae)):
        if sha(Path(p)/'config.json')!=cfg[k]:raise ValueError('checkpoint config mismatch '+k)
    bases={f'{arm}:{k}':np.asarray(shared[arm]['bases'][str(k)],float) for arm,k in ARMS}
    for arm,k in ARMS:
        U=bases[f'{arm}:{k}']
        if U.ndim!=2 or U.shape[1]!=k or not np.allclose(U.T@U,np.eye(k),rtol=0,atol=1e-8):raise ValueError('bad saved basis')
        vals=[r['upper'] for g in ('train','test','half') for r in shared[arm][g][str(k)]]
        if any(v is None or not np.isfinite(v) or v>LIMIT for v in vals):raise ValueError('historical basis did not meet limit')
    old={r['index']:r for r in fin['anchors']};by={r['index']:r for r in prev['anchors']};rows=loc['anchors'];test=set(shared['test_indices'])
    if len(rows)!=20 or set(old)!={r['index'] for r in rows} or len(test)!=10:raise ValueError('unexpected panel')
    # Prioritize the ten withheld contexts, preserving all 20 for the final audit.
    rows=sorted(rows,key=lambda r:(r['index'] not in test,r['index']))
    settings=dict(seed=67,protocol='v49-frozen-shared-falsification',**hs,model=a.model,sae=a.sae,device=a.device,limit=LIMIT,leak_tol=LEAK_TOL,fractions=list(FRACTIONS),arms=list(bases));out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item());H=helmert(16)
    for r in (rows[:a.anchors] if a.anchors else rows):
        idx=r['index']
        if any(q['index']==idx for q in data['anchors']):continue
        start=lm.calls,lm.grads;s=by[idx];f=old[idx];h,D=load_anchor(lm,s,cfg['replay_tol']);_,B=enc.affine(h,D);c=np.asarray(r['center_coefficients'],float);center=(h+c@D).astype(np.float32).astype(float);S=support(enc.encode(center),enc.k);cost=np.linalg.norm(D,axis=1);cap=s['panel']['cap']
        if state_hash(center)!=r['center_hash'] or r['center_hash']!=f['center_hash']:raise RuntimeError('center hash mismatch')
        if cert(enc,center,center,cfg,wmax,bmax) is None:
            data['anchors'].append(dict(index=idx,withheld=idx in test,status='center_code_uncertain',arms={},forwards=lm.calls-start[0],gradients=0));atomic(out,data);continue
        P=reachable(D,B[S],c);Q=D.T@P
        if Q.shape[1]!=r['reachable_rank'] or np.max(abs(B[S]@P),initial=0)>1e-8:raise RuntimeError('historical reachable space mismatch')
        t,ab=s['text'],s['tokens'];hh,_,tok,vals,J=vector_jacobian(lm,t,ab,center)
        if not np.array_equal(hh,center) or tok!=r['tokens'] or np.max(abs(vals-np.asarray(r['center_logits'])))>cfg['replay_tol']:raise RuntimeError('historical center logits mismatch')
        sp=np.linalg.svd(J@Q,compute_uv=False)
        if np.max(abs(sp-np.asarray(r['panels']['16']['singular_values'])))>1e-5:raise RuntimeError('historical spectrum mismatch')
        historical={x for panel in f['panels'] for m in panel['modes'] for x in m['state_hashes']}
        rec=dict(index=idx,withheld=idx in test,status='ok',tokens=tok,center_hash=r['center_hash'],reachable_rank=Q.shape[1],base_sensitivity=float(sp[0]),arms={})
        for name,U in bases.items():
            v,sigma,rank=worst_direction(J,Q,U);q=dict(status='no_feasible_new_pair',rank_removed=rank,remaining_rank=Q.shape[1]-rank,predicted_worst=sigma,attempts=[]);rec['arms'][name]=q
            if v is None:q['status']='no_nonzero_direction';continue
            p=P@v
            for frac in FRACTIONS:
                x,why=prepare(enc,h,D,c,p,f['role_distance']*frac,S,center,cfg,cap,wmax,bmax,cost)
                if x is None:q['attempts'].append([frac,why]);continue
                st=x['states'];hashes=[state_hash(y) for y in st];delta=st[0]-st[1]
                if len(set(hashes))!=2 or any(z in historical for z in hashes):q['attempts'].append([frac,'historical_endpoint']);continue
                if np.linalg.norm(U.T@delta)>LEAK_TOL:q['attempts'].append([frac,'coordinate_leak']);continue
                # First geometrically/numerically feasible dose; no output-conditioned retries.
                logits=[fixed_logits(lm,t,tok,y) for y in st];repeat=[fixed_logits(lm,t,tok,y) for y in st[::-1]][::-1];err=float(np.max(abs(np.asarray(logits)-np.asarray(repeat))))
                if err>cfg['replay_tol']:raise RuntimeError('new endpoint replay mismatch')
                dy=H@(logits[0]-logits[1]);metric=obstruction(delta,dy,U)
                q.update(status='ok',fraction=frac,coefficients=x['coefficients'],state_hashes=hashes,ref_bounds=x['ref_bounds'],code_upper=x['code_upper'],logits=[y.tolist() for y in logits],repeat_max_error=err,predicted_slope=float(np.linalg.norm(J@delta)/x['distance']),secant_vector_error=float(np.linalg.norm(dy-J@delta)/x['distance']),**metric);break
        rec.update(forwards=lm.calls-start[0],gradients=lm.grads-start[1]);data['anchors'].append(rec);atomic(out,data);print('anchor',idx,'withheld',idx in test,{k:(v['status'],v.get('endpoint_error_lower')) for k,v in rec['arms'].items()},flush=True)
    data.update(complete=len(data['anchors'])==len(rows),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','prospective','minimal','finite','shared','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--discovery');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0:p.error('invalid anchors')
    run(a)
if __name__=='__main__':main()
