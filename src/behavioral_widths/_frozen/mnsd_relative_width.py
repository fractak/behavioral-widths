"""v51: retrospective scale-relative completion of the v50 panels, seed 67.
Reconstruct historical endpoints, preserve verification, challenge new projections.
"""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_packing_completion import distances, packing_search, orth, optimize, upper
from mnsd_stable_geometry import mst_length, frame_lower

GUARD=1e-9
FACTOR=4.
RANKS=(1,2,3,4,5,6,9,13,15)
EPS=(0.,.0001,.0005,.001,.002,.005)

def intervals(rows,L,intrinsic):
    if intrinsic-GUARD>L:return dict(status='incompatible',lower=None,upper=None)
    excluded=[k for k,b in rows.items() if b['lower']>L]
    feasible=[k for k,b in rows.items() if b['upper'] is not None and b['upper']<=L]
    return dict(status='bounded',lower=max([1]+[k+1 for k in excluded]),upper=min(feasible) if feasible else None)

def fit_geometry(X,Y,index,steps=120,old_fit=None):
    X=np.asarray(X,float);Y=np.asarray(Y,float)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)!=30 or not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('expected complete finite panel')
    X=X-X.mean(0);Q,_=np.linalg.qr(X.T,mode='reduced');Z=X@Q
    i,j=np.triu_indices(len(X),1);d=distances(X);g=distances(Y)
    if np.min(d[i,j])<=1e-12 or np.max(abs(distances(Z)-d))>1e-9:raise ValueError('bad geometry')
    a=g[i,j]/d[i,j];intrinsic=float(a.max());D=((Z[i]-Z[j])/d[i,j,None]).T
    if intrinsic<=0:raise ValueError('constant output panel')
    opp=np.flatnonzero((i%2==0)&(j==i+1));mst=mst_length(g)/d.max()
    # Normalize outputs only for fitting and all-pair lower bounds. Report L in original units.
    T=(Y-Y.mean(0))/intrinsic;an=a/intrinsic
    V=np.linalg.svd(Z,full_matrices=True)[2].T
    W=np.linalg.svd(np.linalg.pinv(Z,rcond=1e-8)@T,full_matrices=True)[0]
    rng=np.random.default_rng(np.random.SeedSequence([67,index,51]));rows={};bases={};last=None
    ranks=sorted(set([k for k in RANKS if k<=Z.shape[1]]+[Z.shape[1]]))
    for k in ranks:
        pack,witness=packing_search(Z,T,0.,k);frame=frame_lower(D,an,k,opp)
        lo=max(intrinsic-GUARD,pack*intrinsic-GUARD,frame['lower']*intrinsic-GUARD,mst-GUARD if k==1 else 0.)
        starts=[V[:,:k],W[:,:k]]+[orth(rng.normal(size=(Z.shape[1],k)),k) for _ in range(4)]
        if last is not None:starts.append(orth(np.column_stack([last,rng.normal(size=(Z.shape[1],k-last.shape[1]))]),k))
        if k==Z.shape[1]:u=np.eye(k)
        else:u,_=optimize(Z,T,k,starts,steps)
        U=Q@u;hi=upper(X,Y,U)+GUARD
        if old_fit and old_fit.get('rank')==k:
            prev=np.asarray(old_fit['projection'],float).T
            if prev.shape!=U.shape or not np.allclose(prev.T@prev,np.eye(k),atol=1e-10,rtol=0):raise RuntimeError('bad historical projection')
            old_hi=upper(X,Y,prev)+GUARD
            if abs(old_hi-old_fit['upper'])>1e-7:raise RuntimeError('historical upper mismatch')
            if old_hi<hi:U,hi=prev,old_hi
        if not np.allclose(U.T@U,np.eye(k),atol=1e-10,rtol=0):raise RuntimeError('orthogonality')
        if np.isfinite(hi) and lo>hi+1e-7:raise RuntimeError('lower > upper')
        rows[k]=dict(lower=lo,upper=float(hi) if np.isfinite(hi) else None,packing_lower=pack*intrinsic,frame_lower=frame['lower']*intrinsic,packing_witness=witness)
        bases[k]=U;last=u
    # A lower bound at rank k also excludes smaller ranks. An actual candidate
    # at smaller rank suffices without extrapolating or changing its coordinates.
    limits={'absolute':1.,'relative':FACTOR*intrinsic}
    out=dict(intrinsic=intrinsic,relative_factor=FACTOR,rank_bounds=rows,limits={})
    for label,L in limits.items():
        b=intervals(rows,L,intrinsic);b['L']=L
        if b['upper'] is not None and b['lower']>b['upper']:raise RuntimeError('inconsistent rank bounds')
        out['limits'][label]=b
    return out,bases

def reconstruct(v,h,D,cfg,enc,ref,wmax,bmax):
    from mnsd_crossmodel_width import encode_state,compare_code,state_hash,is_budget
    X=[];Y=[];hashes=[];cost=np.linalg.norm(D,axis=1);cap=cfg['cap'];H=__import__('mnsd_minimal_completion').helmert(16)
    for p in v['panel']:
        co=np.asarray(p['coefficients'],float);st=np.array([(h+x@D).astype(np.float32).astype(float) for x in co]);hs=[state_hash(x) for x in st]
        if hs!=p['state_hashes']:raise RuntimeError('historical endpoint hash mismatch')
        if not is_budget(*co,*st,h,cost,cfg['rho'],cap):raise RuntimeError('historical budget mismatch')
        checks=[encode_state(enc,x,wmax,bmax) for x in st];bb=[compare_code(x,ref,cfg) for x in checks];pair=compare_code(*checks,cfg)
        if pair is None or any(b is None or b>cfg['code_tol']/2 for b in bb):raise RuntimeError('historical code verification mismatch')
        dd=np.linalg.norm(st[0]-st[1]);y=np.asarray(p['logits'],float)@H.T
        if abs(dd-p['distance'])>1e-9 or not np.allclose((y[0]-y[1])/dd,p['observed'],rtol=1e-8,atol=1e-8):raise RuntimeError('historical response mismatch')
        if p['repeat_error']>cfg['replay_tol']:raise RuntimeError('historical repeat failed')
        X.extend(st);Y.extend(y);hashes.extend(hs)
    if len(set(hashes))!=30:raise RuntimeError('duplicate historical endpoint')
    return np.array(X),np.array(Y),set(hashes)

def analyze_anchor(lm,enc,r,v,cfg,wmax,bmax,steps):
    from mnsd_crossmodel_width import load_anchor,encode_state,compare_code,reachable,vector_jacobian,state_hash,prepare,measure,worst_direction,obstruction
    idx=r['index'];rec=dict(index=idx,status=v['status'])
    if v['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);cfg=dict(cfg,cap=cap);c=np.asarray(v['center_coefficients']);center=(h+c@D).astype(np.float32).astype(float)
    if state_hash(center)!=v['center_hash']:raise RuntimeError('historical center mismatch')
    ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    if set(S)!=set(v['center_support']) or compare_code(ref,ref,cfg) is None:raise RuntimeError('center certificate mismatch')
    X,Y,hashes=reconstruct(v,h,D,cfg,enc,ref,wmax,bmax)
    hashes.update(v.get('challenge',{}).get('state_hashes',[]))
    fit,bases=fit_geometry(X,Y,idx,steps,v.get('fit'));rec.update(fit=fit,status='ok',challenges={})
    # Historical response values are reused only after exact state hash checks.
    # Fresh Jacobian and endpoint forwards for the new challenge.
    _,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P
    hh,margin,tok,vals,J=vector_jacobian(lm,r['text'],r['tokens'],center)
    if not np.array_equal(hh,center) or tok!=v['tokens'] or np.max(abs(vals-np.asarray(v['center_logits'])))>cfg['replay_tol']:raise RuntimeError('center output replay mismatch')
    sv=np.linalg.svd(J@Q,compute_uv=False)
    if not np.allclose(sv,v['spectrum'],atol=1e-5,rtol=1e-4):raise RuntimeError('historical spectrum mismatch')
    seen={}
    for label,b in fit['limits'].items():
        k=b['upper'];ch=dict(status='no_stable_projection',rank=k,L=b['L']);rec['challenges'][label]=ch
        if k is None:continue
        if k in seen:
            import copy
            prev=copy.deepcopy(rec['challenges'][seen[k]]);prev['L']=b['L'];prev['reused_from']=seen[k]
            if prev['status']=='ok':
                y=float(prev['output_distance']);z=float(prev['coordinate_distance']);lo=max(0.,(y-b['L']*z-1e-10*max(1.,y,z))/2);prev['endpoint_error_lower']=lo;prev['excluded_eps']=[e for e in EPS if lo>e]
            rec['challenges'][label]=prev;continue
        seen[k]=label
        U=bases[k];ch['projection']=U.T.tolist();direction,sigma,removed=worst_direction(J,Q,U);ch.update(predicted_worst=sigma,removed=removed,status='no_nonzero_direction')
        if direction is None:continue
        ch.update(status='no_new_pair',attempts=[]);p=P@direction
        for f in (1.,.5,.25,.125,.0625,.03125,.015625):
            x,why=prepare(enc,h,D,c,p,v['distance']*f,ref,cfg,cost,cap,wmax,bmax)
            if x is None:ch['attempts'].append([f,why]);continue
            st=x['states'];delta=st[0]-st[1];hs=[state_hash(a) for a in st]
            if len(set(hs))!=2 or any(a in hashes for a in hs):ch['attempts'].append([f,'historical_endpoint']);continue
            if np.linalg.norm(U.T@delta)>cfg['code_tol']:ch['attempts'].append([f,'coordinate_leak']);continue
            m,y=measure(lm,r['text'],tok,x,J,cfg['replay_tol']);ch.update(m,status='ok',fraction=f,**obstruction(delta,y[:,0]-y[:,1],U,b['L']));break
    return rec

def run(a):
    from mnsd_crossmodel_width import source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic
    SEED=67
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
    old=source(a.previous);os=old['settings']
    if os.get('protocol')!='v50-crossmodel-finite-width' or os.get('family')!=a.family or os.get('source_sha256')!=sha(a.source) or os.get('qwen_source_sha256')!=sha(a.qwen_source) or os.get('q')!=cfg['q'] or os.get('code_tol')!=cfg['code_tol']:raise ValueError('v50 provenance mismatch')
    hist={r['index']:r for r in old['anchors']}
    if set(hist)!=set(range(24)) or len(old['anchors'])!=24:raise ValueError('incomplete v50 panel')
    settings=dict(previous_sha256=sha(a.previous),protocol='v51-relative-width',seed=SEED,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),model=a.model,sae=a.sae,device=a.device,threads=a.threads,steps=a.steps,relative_factor=FACTOR,absolute_limit=1.,torch=str(torch.__version__),q=cfg['q'],code_tol=cfg['code_tol'])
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
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,r,hist[r['index']],cfg,wmax,bmax,a.steps);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data)
        print('anchor',r['index'],rec['status'],rec.get('fit',{}).get('limits'),{k:(v['status'],v.get('endpoint_error_lower')) for k,v in rec.get('challenges',{}).items()},flush=True)
    data.update(complete=len(data['anchors'])==24,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['llama','qwen'])
    for k in ('source','qwen-source','previous','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--steps',type=int,default=120);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=24 or a.steps<0 or a.threads<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
