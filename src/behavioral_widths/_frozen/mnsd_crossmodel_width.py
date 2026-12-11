"""v50: matched-prompt cross-model finite-width replication, seed 67.
One fixed donor centroid per prompt, 15-mode panel, local rank 2/3/4 fit,
new kernel-direction challenge. No behavioral center/dose selection.
"""
import argparse, hashlib, json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_llama import LlamaLM, EleutherEncoder, HOOK
from mnsd_completion_v34_core import source, resolved_settings, sha, load_anchor
from mnsd_replication import state_hash, is_budget
from mnsd_verify_fibers import bound_dot, robust_support, bins
from mnsd_matched_controls import reachable, geom_ok
from mnsd_minimal_completion import vector_jacobian, helmert
from mnsd_finite_modes import fixed_logits, ball_geometry
from mnsd_packing_completion import packing_search, orth, optimize, upper, distances
from mnsd_stable_geometry import mst_length
from mnsd_shared_falsification import worst_direction, obstruction

SEED=67
FRACTIONS=tuple(.9*2.**-i for i in range(9))
RANKS=(2,3,4)
EPS=(0.,.0001,.0005,.001,.002,.005)
ABS=(.025,.05,.1,.2)
LIMIT=1.
GUARD=1e-9

def centroid(cost,rho,cap):
    cost=np.asarray(cost,float)
    if len(cost)==0 or np.any(cost<0) or not np.isfinite(cost).all() or not (rho>0 and cap>0):raise ValueError('bad hull')
    total=.5*min(rho,cap/max(cost.mean(),1e-30))
    return np.full(len(cost),total/len(cost))

def max_distance(c,P,cost,rho,cap):
    """Symmetric endpoint separation for ALL columns independently, not a ball."""
    P=np.asarray(P,float).reshape(len(c),-1); vals=[]
    for slack,den in [(c[:,None],abs(P)),(rho-c.sum(),abs(P.sum(0))),(cap-cost@c,abs(cost@P))]:
        s,d=np.broadcast_arrays(slack,den)
        if np.any(s<0):return 0.
        if np.any(d>0):vals.append(float(np.min(s[d>0]/d[d>0])))
    return 2*min(vals) if vals else 0.

def encode_state(enc,h,wmax,bmax):
    z=enc.encode(h);e=bound_dot(h,wmax,bmax);S,ok,gap=robust_support(z,enc.k,e)
    return z,e,S,ok,gap

def compare_code(a,b,cfg):
    z,e,S,ok,gap=a;v,f,T,ok2,gap2=b
    if not(ok and ok2 and np.array_equal(np.sort(S),np.sort(T))):return None
    if not bins(z,v,S,T,e,f,[cfg['q']])[str(cfg['q'])]:return None
    u=float(np.linalg.norm(z[S]-v[S])+np.sqrt(len(S))*(e+f))
    return u if u<=cfg['code_tol'] else None

def prepare(enc,h,D,c,p,n,ref,cfg,cost,cap,wmax,bmax):
    coef=np.array([c+n*p/2,c-n*p/2]);rho=cfg['rho']
    if not geom_ok(coef,cost,rho,cap):return None,'geometry'
    st=np.array([(h+x@D).astype(np.float32).astype(float) for x in coef]);delta=st[0]-st[1];d=float(np.linalg.norm(delta))
    if not is_budget(*coef,*st,h,cost,rho,cap):return None,'budget'
    if d<=1e-5 or abs(d-n)>max(1e-6,1e-3*n):return None,'distance'
    checks=[encode_state(enc,x,wmax,bmax) for x in st]
    b=[compare_code(x,ref,cfg) for x in checks];pair=compare_code(*checks,cfg)
    if pair is None or any(x is None or x>cfg['code_tol']/2 for x in b):return None,'code'
    return dict(states=st,coefficients=coef.tolist(),distance=d,ref_bounds=b,code_upper=pair),'ok'

def measure(lm,t,tokens,x,J,tol):
    st=x['states']; a=np.array([fixed_logits(lm,t,tokens,v) for v in st]); b=np.array([fixed_logits(lm,t,tokens,v) for v in st[::-1]])[::-1]
    err=float(np.max(abs(a-b)))
    if err>tol:raise RuntimeError('endpoint logits replay mismatch')
    H=helmert(len(tokens));delta=st[0]-st[1];dy=H@(a[0]-a[1]);d=x['distance']
    return dict({k:v for k,v in x.items() if k!='states'},state_hashes=[state_hash(v) for v in st],logits=a.tolist(),repeat_error=err,observed=(dy/d).tolist(),predicted=(J@delta/d).tolist()),H@a.T

def local_fit(X,Y,index,steps):
    """Projection fit only to the measured primary panel. Rank-one necessity
    and explicit rank-k upper bounds; no new challenge outputs used in fitting."""
    X=np.asarray(X,float);Y=np.asarray(Y,float);X=X-X.mean(0)
    Q,_=np.linalg.qr(X.T,mode='reduced');Z=X@Q
    d=distances(X);g=distances(Y);i,j=np.triu_indices(len(X),1)
    if np.min(d[i,j])<=1e-12 or np.max(abs(distances(Z)-d))>1e-9:raise ValueError('endpoint geometry invalid')
    mst=max(0.,mst_length(g)/d.max()-GUARD);pack,w=packing_search(Z,Y,0.,1)
    lower=max(mst,pack,float(np.max(g[i,j]/d[i,j]))-GUARD)
    rng=np.random.default_rng(np.random.SeedSequence([SEED,index,50]));V=np.linalg.svd(Z,full_matrices=True)[2].T;W=np.linalg.svd(np.linalg.pinv(Z,rcond=1e-8)@(Y-Y.mean(0)),full_matrices=True)[0]
    res=dict(rank_one_lower=lower,mst_lower=mst,packing_lower=pack,packing_witness=w,candidates={})
    for k in RANKS:
        if k>Z.shape[1]:continue
        starts=[V[:,:k],W[:,:k]]+[orth(rng.normal(size=(Z.shape[1],k)),k) for _ in range(4)]
        U0,_=optimize(Z,Y,k,starts,steps);U=Q@U0
        if not np.allclose(U.T@U,np.eye(k),atol=1e-10,rtol=0):raise RuntimeError('nonorthogonal fitted projection')
        val=upper(X,Y,U);res['candidates'][str(k)]=float(val+GUARD) if np.isfinite(val) else None
        if val+GUARD<=LIMIT:
            res.update(rank=k,upper=float(val+GUARD),projection=U.T.tolist(),exact_minimum_two=bool(k==2 and lower>LIMIT+GUARD));return res,U
    res.update(rank=None,upper=None,exact_minimum_two=False);return res,None

def analyze_anchor(lm,enc,r,cfg,wmax,bmax,steps):
    idx=r['index'];rec=dict(index=idx,text=r['text'],source_status=r['status'],status='ineligible',challenge={'status':'not_run'})
    if r['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);t,ab=r['text'],r['tokens'];cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);c=centroid(cost,cfg['rho'],cap)
    center=(h+c@D).astype(np.float32).astype(float);ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    rec.update(center_coefficients=c.tolist(),center_hash=state_hash(center),center_support=S.tolist(),center_gap=ref[-1],center_rounding_l2=float(np.linalg.norm(center-(h+c@D))))
    if compare_code(ref,ref,cfg) is None:rec['status']='center_code_uncertain';return rec
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P;ideal=z+B@c
    rec['reachable_rank']=Q.shape[1];rec['ideal_center_support_match']=bool(np.array_equal(np.sort(S),np.sort(robust_support(ideal,enc.k,0.)[0])))
    if Q.shape[1]<15 or not rec['ideal_center_support_match']:
        rec['status']='insufficient_fiber_or_support';return rec
    if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0) or np.max(abs(B[S]@P),initial=0)>1e-8:raise RuntimeError('fiber lift check failed')
    hh,margin,tok,vals,J=vector_jacobian(lm,t,ab,center)
    if not np.array_equal(hh,center):raise RuntimeError('center hook mismatch')
    _,s,V=np.linalg.svd(J@Q,full_matrices=False);modes=P@V.T
    rec.update(tokens=tok,center_logits=vals.tolist(),center_margin=margin,spectrum=s.tolist(),numerical_rank=int(np.sum(s>max(1e-12,1e-10*s[0]))),min_rank={str(e):int(sum(s>e)) for e in ABS},active_null_error=float(np.max(abs(B[S]@P),initial=0)),ball=ball_geometry(c,modes,z,B,S,cost,cfg['rho'],cap))
    # No dependence on outputs except selection of the fixed local SVD directions.
    nmax=max_distance(c,modes,cost,cfg['rho'],cap);rec['max_axis_distance']=nmax;rec['attempts']=[];pairs=None
    for frac in FRACTIONS:
        n=frac*nmax;good=[];why='ok'
        for p in modes.T:
            x,why=prepare(enc,h,D,c,p,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:break
            good.append(x)
        if len(good)==15:pairs=good;break
        rec['attempts'].append(dict(fraction=frac,accepted_prefix=len(good),reason=why))
    if pairs is None:rec['status']='no_common_dose';return rec
    X=np.vstack([x['states'] for x in pairs]);Y=[];out=[]
    hashes=[state_hash(v) for v in X]
    if len(set(hashes))!=len(hashes):rec['status']='duplicate_panel_endpoint';return rec
    for x in pairs:
        m,y=measure(lm,t,tok,x,J,cfg['replay_tol']);out.append(m);Y.extend(y.T)
    Y=np.array(Y);A=np.array([m['observed'] for m in out]).T;pred=np.array([m['predicted'] for m in out]).T
    rec.update(status='ok',fraction=frac,distance=n,panel=out,finite_spectrum=np.linalg.svd(A,compute_uv=False).tolist(),secant_operator_error=float(np.linalg.norm(A-pred,2)),ideal_operator_error=float(np.linalg.norm(A-J@D.T@modes,2)))
    fit,U=local_fit(X,Y,idx,steps);rec['fit']=fit
    if U is None:rec['challenge']['status']='no_stable_projection';return rec
    v,sigma,removed=worst_direction(J,Q,U);ch=dict(status='no_new_pair',predicted_worst=sigma,removed=removed,attempts=[]);rec['challenge']=ch
    if v is None:ch['status']='no_nonzero_direction';return rec
    p=P@v; # Start at same primary panel dose, contract if necessary.
    for f in (1.,.5,.25,.125,.0625,.03125,.015625):
        x,why=prepare(enc,h,D,c,p,n*f,ref,cfg,cost,cap,wmax,bmax)
        if x is None:ch['attempts'].append([f,why]);continue
        st=x['states'];delta=st[0]-st[1];new=[state_hash(a) for a in st]
        if len(set(new))!=2 or any(a in hashes for a in new):ch['attempts'].append([f,'historical_endpoint']);continue
        if np.linalg.norm(U.T@delta)>cfg['code_tol']:ch['attempts'].append([f,'coordinate_leak']);continue
        m,y=measure(lm,t,tok,x,J,cfg['replay_tol']);ch.update(m,status='ok',fraction=f,**obstruction(delta,y[:,0]-y[:,1],U,LIMIT));break
    return rec

def run(a):
    q=source(a.qwen_source);src=source(a.source);cfg=resolved_settings(q,a.qwen_source,a.discovery)
    if len(q['anchors'])!=24 or len(src['anchors'])!=24 or [r['index'] for r in q['anchors']]!=list(range(24)) or [(r['index'],r['text']) for r in src['anchors']]!=[(r['index'],r['text']) for r in q['anchors']]:raise ValueError('expected identical full 24 IOI prompts in same order')
    if a.family=='qwen':
        if sha(a.source)!=sha(a.qwen_source):raise ValueError('Qwen run must use Qwen source')
        scfg=cfg;saecfg=Path(a.sae)/'config.json'
    else:
        scfg=src['settings'];saecfg=Path(a.sae)/HOOK/'cfg.json'
        if scfg.get('task')!='ioi' or scfg.get('source_sha256')!=sha(a.qwen_source) or scfg.get('native_k')!=32 or scfg.get('dtype')!='fp32':raise ValueError('wrong Llama v31 source')
    for k in ('seed','layer','rho','q','code_tol','replay_tol','donors','cap_factor'):
        if scfg.get(k)!=cfg.get(k):raise ValueError('protocol mismatch '+k)
    if sha(Path(a.model)/'config.json')!=scfg['model_config_sha256'] or sha(saecfg)!=scfg['sae_config_sha256']:raise ValueError('model/SAE configuration mismatch')
    settings=dict(protocol='v50-crossmodel-finite-width',seed=SEED,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),model=a.model,sae=a.sae,device=a.device,threads=a.threads,steps=a.steps,fractions=list(FRACTIONS),center='half_uniform_donor_budget',limit=LIMIT,torch=str(torch.__version__),q=cfg['q'],code_tol=cfg['code_tol'])
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer'])
    if a.family=='llama':
        enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
        if enc.checkpoint_sha!=scfg['sae_sha256']:raise ValueError('Llama SAE hash mismatch')
    else:
        lm=LM(la);enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    done={r['index'] for r in data['anchors']}
    for r in src['anchors'][:a.anchors] if a.anchors else src['anchors']:
        if r['index'] in done:continue
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,r,cfg,wmax,bmax,a.steps);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data)
        print('anchor',r['index'],rec['status'],'local rank',rec.get('numerical_rank'),'fit rank',rec.get('fit',{}).get('rank'),'challenge',rec['challenge']['status'],rec['challenge'].get('endpoint_error_lower'),flush=True)
    data.update(complete=len(data['anchors'])==24,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['llama','qwen'])
    for k in ('source','qwen-source','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--steps',type=int,default=120);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=24 or a.steps<0 or a.threads<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
