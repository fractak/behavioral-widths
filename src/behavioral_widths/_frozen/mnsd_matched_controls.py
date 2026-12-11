"""V39: frozen-center norm-matched random controls for v38.2.
No behavior-based direction/dose selection; samples are not replaced on failure.
"""
import argparse, json, itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_completion_v34_core import source, resolved_settings, sha, CONFIG_KEYS, load_anchor
from mnsd_completion_prospective import frozen
from mnsd_replication import state_hash, is_budget
from mnsd_topk import support
from mnsd_verify_fibers import code_check
from mnsd_witness_dissection import semantic_axes

METHODS=('gradient','conditional')
FRACTIONS=(1.,.5,.25,.125,.0625,.03125,.015625)
DOSE_RESPONSE=(1.,.5,.25)
GROUPS=('random_fiber','orthogonal_to_both')

def reachable(D,A,c,extra=None):
    """Return coefficient lift for orthonormal activation directions on center face."""
    J=np.flatnonzero(c>1e-10)
    if not len(J):return np.zeros((len(D),0))
    M=A[:,J]
    if extra is not None:M=np.vstack([M,extra@D[J].T])
    norms=np.linalg.norm(M,axis=1); M=M[norms>1e-14]/norms[norms>1e-14,None]
    _,s,V=np.linalg.svd(M,full_matrices=True)
    rank=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    N=V[rank:].T
    if not N.shape[1]:return np.zeros((len(D),0))
    _,s,V=np.linalg.svd(D[J].T@N,full_matrices=False)
    keep=s>max(1e-12,1e-10*s[0]) if len(s) else np.zeros(0,bool)
    L=np.zeros((len(D),int(keep.sum())))
    L[J]=(N@V[keep].T)/s[keep]
    return L

def sample_direction(L,rng):
    if not L.shape[1]:return None
    v=rng.normal(size=L.shape[1]); n=np.linalg.norm(v)
    return L@(v/n) if n else None

def unit_role(coef,D):
    """Original factorial role-edge direction, normalized in activation norm."""
    c=np.asarray(coef,float); delta=((c[0]-c[2])+(c[1]-c[3]))/2
    n=float(np.linalg.norm(delta@D))
    if n<=1e-8:raise ValueError('degenerate saved role displacement')
    return delta/n,n

def endpoints(c,p,n):return np.array([c+n*p/2,c-n*p/2])

def geom_ok(coef,cost,rho,cap):
    return bool(coef.min()>=-1e-9 and coef.sum(1).max()<=rho+1e-9 and (coef@cost).max()<=cap+1e-8*max(1,cap))

def cert(enc,a,b,cfg,wmax,bmax):
    x,_=code_check(enc,a,b,[cfg['q']],wmax,bmax); e=x['code_l2_upper']
    return e if x['same_support'] and x['robust_support'] and e is not None and e<=cfg['code_tol'] and x['quantized_equal'][str(cfg['q'])] else None

def preflight(enc,h,D,c,p,n,S,ref,cfg,cap,wmax,bmax,cost):
    coef=endpoints(c,p,n)
    if not geom_ok(coef,cost,cfg['rho'],cap):return None,'geometry'
    states=[(h+x@D).astype(np.float32).astype(float) for x in coef]
    if not is_budget(*coef,*states,h,cost,cfg['rho'],cap):return None,'budget'
    dist=float(np.linalg.norm(states[0]-states[1]))
    if dist<=1e-5 or abs(dist-n)>max(1e-6,1e-3*n):return None,'norm'
    if any(set(support(enc.encode(x),enc.k))!=set(S) for x in states):return None,'support'
    checks=[cert(enc,x,ref,cfg,wmax,bmax) for x in states]
    pair=cert(enc,*states,cfg,wmax,bmax)
    if pair is None or any(x is None for x in checks):return None,'code'
    return dict(states=states,coefficients=coef.tolist(),distance=dist,ref_bounds=checks,code_upper=pair),'ok'

def common_code(enc,a,b,cfg,wmax,bmax):
    for i,j in itertools.product(range(2),repeat=2):
        if a['ref_bounds'][i]+b['ref_bounds'][j]<=cfg['code_tol']:continue
        if cert(enc,a['states'][i],b['states'][j],cfg,wmax,bmax) is None:return False
    return True

def replay(lm,t,ab,x,axes,tol):
    st=x['states']; runs=[lm.run(t,ab,s) for s in st]; rep=[lm.run(t,ab,s) for s in st[::-1]][::-1]
    if any(not np.array_equal(r[0],s) or not np.array_equal(q[0],s) or abs(r[1]-q[1])>tol for r,q,s in zip(runs,rep,st)):raise RuntimeError('matched replay mismatch')
    delta=st[0]-st[1];m=[r[1] for r in runs];effect=float(m[0]-m[1]); return dict({k:v for k,v in x.items() if k!='states'},margins=m,effect=effect,slope=effect/x['distance'],state_hashes=[state_hash(s) for s in st],coordinates={k:(np.stack(v)@delta).tolist() for k,v in axes.items()})

def run(a):
    src=source(a.source);cfg=resolved_settings(src,a.source,a.discovery);fit,U=frozen(a.fitted,a.source,cfg);prev=source(a.prospective);sem=source(a.semantic);old=source(a.factorial)
    for k,p in zip(CONFIG_KEYS,(a.model,a.sae)):
        if sha(Path(p)/'config.json')!=cfg[k]:raise ValueError('checkpoint config mismatch '+k)
    for k,p in [('source',a.source),('fitted',a.fitted),('prospective',a.prospective),('semantic',a.semantic)]:
        if old['settings'].get(k+'_sha256')!=sha(p):raise ValueError('factorial provenance mismatch '+k)
    if old['settings'].get('protocol')!='v382-common-center-matched-dose' or old['settings'].get('anchors')!=0:raise ValueError('expected full v38.2 run')
    axes={k:semantic_axes(U[k],sem['results']['train_original_test_new']['targets']['recipient_first'][k]['coordinate_readout']) for k in METHODS}
    extra=np.vstack([np.stack(axes[k]) for k in METHODS]);settings=dict(seed=67,protocol='v39-frozen-center-matched-control',source_sha256=sha(a.source),fitted_sha256=sha(a.fitted),prospective_sha256=sha(a.prospective),semantic_sha256=sha(a.semantic),factorial_sha256=sha(a.factorial),samples=a.samples,anchors=a.anchors,fractions=list(FRACTIONS),model=a.model,sae=a.sae,device=a.device)
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    by={r['index']:r for r in prev['anchors']}; selected=[r for r in old['anchors'] if r['status']=='ok']; selected=selected[:a.anchors] if a.anchors else selected
    for r in selected:
        idx=r['index']
        if any(q['index']==idx for q in data['anchors']):continue
        start=lm.calls;s=by[idx];h,D=load_anchor(lm,s,cfg['replay_tol']);cap=s['panel']['cap'];cost=np.linalg.norm(D,axis=1);t,ab=s['text'],s['tokens'];z,B=enc.affine(h,D)
        co={k:np.asarray(r['methods'][k]['coefficients'],float) for k in METHODS};c=co['gradient'].mean(0)
        if not np.allclose(c,co['conditional'].mean(0),atol=1e-10,rtol=0):raise RuntimeError('saved centers differ')
        for k in METHODS:
            states=[(h+x@D).astype(np.float32).astype(float) for x in co[k]]
            if [state_hash(x) for x in states]!=r['methods'][k]['state_hashes']:raise RuntimeError('factorial hash mismatch')
        ref=(h+co['gradient'][0]@D).astype(np.float32).astype(float);S=support(enc.encode(ref),enc.k)
        rec=dict(index=idx,text=t,role_sign=r['role_sign'],methods={},face_size=int(sum(c>1e-10)),status='ok')
        lifts={GROUPS[0]:reachable(D,B[S],c),GROUPS[1]:reachable(D,B[S],c,extra)};rec['face_ranks']={k:v.shape[1] for k,v in lifts.items()}
        # Shared random samples across the two learned methods. No replacement.
        rng=np.random.default_rng(np.random.SeedSequence([67,idx,39]));draws={k:[sample_direction(L,rng) for _ in range(a.samples)] for k,L in lifts.items()}
        for k in METHODS:
            p,n=unit_role(co[k],D); cache={}; replay_cache={}
            def target(f):
                if f not in cache:
                    x,why=preflight(enc,h,D,c,p,n*f,S,ref,cfg,cap,wmax,bmax,cost)
                    if x is not None and abs(axes[k][1]@(x['states'][0]-x['states'][1]))>cfg['code_tol']:x,why=None,'other_coordinate'
                    cache[f]=(x,why)
                return cache[f]
            def target_result(f):
                if f not in replay_cache:replay_cache[f]=replay(lm,t,ab,target(f)[0],axes,cfg['replay_tol'])
                return replay_cache[f]
            method=dict(original_distance=n,dose_response=[],controls=[])
            for f in DOSE_RESPONSE:
                x,why=target(f);method['dose_response'].append(dict(fraction=f,status=why,result=target_result(f) if x is not None else None))
            for group,ds in draws.items():
                for j,d in enumerate(ds):
                    row=dict(group=group,draw=j,attempts=[],status='no_match')
                    if d is None:row['status']='rank_zero';method['controls'].append(row);continue
                    for f in FRACTIONS:
                        x,why=target(f)
                        if x is None:row['attempts'].append([f,'target_'+why]);continue
                        y,why=preflight(enc,h,D,c,d,n*f,S,ref,cfg,cap,wmax,bmax,cost)
                        if y is None:row['attempts'].append([f,'control_'+why]);continue
                        if group==GROUPS[1] and np.max(abs(extra@(y['states'][0]-y['states'][1])))>cfg['code_tol']:
                            row['attempts'].append([f,'orthogonal_coordinate']);continue
                        if abs(x['distance']-y['distance'])>max(1e-6,1e-3*n*f):row['attempts'].append([f,'distance_mismatch']);continue
                        if not common_code(enc,x,y,cfg,wmax,bmax):row['attempts'].append([f,'cross_code']);continue
                        row.update(status='ok',fraction=f,target=target_result(f),control=replay(lm,t,ab,y,axes,cfg['replay_tol']));break
                    method['controls'].append(row)
            rec['methods'][k]=method
        rec['forwards']=lm.calls-start;data['anchors'].append(rec);atomic(out,data);print('anchor',idx,'face ranks',rec['face_ranks'],flush=True)
    data.update(complete=True,selected_indices=[r['index'] for r in selected],peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','fitted','prospective','semantic','factorial','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--anchors',type=int,default=0);p.add_argument('--samples',type=int,default=8);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0 or a.samples<1:p.error('invalid sample counts')
    run(a)
if __name__=='__main__':main()
