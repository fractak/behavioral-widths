"""v53: finite simplicial Borsuk-Ulam obstruction for <=3 nonexpansive coordinates.
No evaluation between vertices, no continuous-model curvature assumption.
"""
import argparse, itertools, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_cover_width import (source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic,
    load_anchor,encode_state,compare_code,reachable,vector_jacobian,state_hash,prepare,measure,ball_geometry,upper,intrinsic,
    reconstruct,INDICES,DOSES,SEED)

DIM=4
GRID=4
DEPTH=6
FACTORS=(1.,1.25,1.5,2.,3.,4.,6.)
GUARD=1e-9


def mesh(dim=DIM,grid=GRID):
    """Freudenthal (Kuhn) triangulation of the cube boundary. Reflection
    reverses each vertex chain, so opposite simplices match exactly. Store
    one simplex from each antipodal orbit; order vertices as (+,-) pairs.
    """
    if dim<2 or grid<1:raise ValueError('bad mesh')
    pts=[p for p in itertools.product(range(grid+1),repeat=dim) if min(p)==0 or max(p)==grid]
    neg=lambda p:tuple(grid-x for x in p)
    reps=[p for p in pts if p<neg(p)]
    ordered=[q for p in reps for q in (p,neg(p))];idx={p:i for i,p in enumerate(ordered)}
    full=set()
    for axis in range(dim):
        axes=[j for j in range(dim) if j!=axis]
        for side in (0,grid):
            for base in itertools.product(range(grid),repeat=dim-1):
                for perm in itertools.permutations(axes):
                    p=[0]*dim;p[axis]=side
                    for j,v in zip(axes,base):p[j]=v
                    v=[idx[tuple(p)]]
                    for j in perm:p[j]+=1;v.append(idx[tuple(p)])
                    full.add(tuple(sorted(v)))
    if len(full)!=2*dim*grid**(dim-1)*__import__('math').factorial(dim-1):raise RuntimeError('mesh cardinality')
    opposite=lambda s:tuple(sorted(i^1 for i in s))
    if any(opposite(s) not in full or opposite(s)==s for s in full):raise RuntimeError('bad antipodal triangulation')
    # Each codimension-1 face has exactly two incident simplices.
    from collections import Counter
    faces=Counter(f for s in full for f in itertools.combinations(s,dim-1))
    if any(v!=2 for v in faces.values()) or len({i for s in full for i in s})!=len(ordered):raise RuntimeError('mesh incidence')
    W=np.asarray(ordered,float)*2/grid-1;W/=np.linalg.norm(W,axis=1)[:,None]
    if not np.allclose(W[::2],-W[1::2],atol=1e-14,rtol=0):raise RuntimeError('bad directions')
    C=np.asarray(sorted(s for s in full if s<opposite(s)),int)
    return dict(dim=dim,grid=grid,vertices=W,integer_vertices=ordered,simplices=C)


def subdivisions(dim,depth):
    """Bisection on longest barycentric edge: each leaf T maps a simplex
    onto a closed subsimplex, and leaves cover the full weight simplex.
    No model calls. T rows are convex weights, exactly dyadic in FP64.
    """
    out=[np.eye(dim)]
    for _ in range(depth):
        nxt=[]
        for T in out:
            d=np.sum((T[:,None]-T[None,:])**2,axis=-1);i,j=np.unravel_index(np.argmax(d),d.shape)
            if i==j:raise RuntimeError('degenerate subdivision')
            a,b=T.copy(),T.copy();mid=(T[i]+T[j])/2;a[i]=mid;b[j]=mid;nxt.extend((a,b))
        out=nxt
    return np.array(out)


def squared_distances(X):
    X=np.asarray(X,float);X=X-X.mean(0);G=X@X.T;s=np.diag(G);D=s[:,None]+s[None,:]-2*G
    if np.min(D)<-1e-8*max(1.,float(np.max(s))):raise ValueError('invalid distances')
    return np.maximum(0.,D)


def matrices(X,Y,simplices,r,L0):
    """A=w^T A w: squared cross-output mean. B=w^T B w:
    sum of plus and minus input variances. All normalized by r and rL0.
    Use actual rounded endpoint geometry, no ideal sphere approximation.
    """
    if not (r>0 and L0>0):raise ValueError('bad scale')
    X=np.asarray(X,float);Y=np.asarray(Y,float);s=np.asarray(simplices,int);t=s^1
    if not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('nonfinite panel')
    DX=squared_distances((X-X.mean(0))/r);DY=squared_distances((Y-Y.mean(0))/(r*L0))
    cross=DY[s[:,:,None],t[:,None,:]];A=(cross+cross.transpose(0,2,1))/2
    B=(DX[s[:,:,None],s[:,None,:]]+DX[t[:,:,None],t[:,None,:]])/2
    return A,B


def quadratic_lower(C):
    """A valid (possibly loose) lower for w>=0, sum w=1, using sum w_i^2>=1/m."""
    m=C.shape[-1];d=np.min(np.diagonal(C,axis1=-2,axis2=-1),axis=-1);off=np.min(C[...,~np.eye(m,dtype=bool)],axis=-1)
    return np.minimum(d,off+np.maximum(d-off,0.)/m)


def leaf_lower(A,B,factor):
    """Lower bound on (sqrt(w^T A w)-factor sqrt(w^T B w))/2.
    A,B nonnegative entrywise; guard is numerical, not interval arithmetic.
    """
    C=A-factor*factor*B
    num=quadratic_lower(C)-GUARD*np.maximum(1.,np.max(abs(C),axis=(-2,-1)))
    den=2*(np.sqrt(np.max(A,axis=(-2,-1)))+factor*np.sqrt(np.max(B,axis=(-2,-1))))+GUARD
    return np.maximum(0.,num/den)


def certificate(A,B,r,L0,depth=DEPTH,factors=FACTORS):
    """For any <=dim-1 nonexpansive finite encoder with L=factor*L0 decoder,
    max endpoint error >= relative*r*L0. Borsuk-Ulam applied to PL interpolant.
    """
    A,B=np.asarray(A,float),np.asarray(B,float)
    if A.shape!=B.shape or A.ndim!=3 or A.shape[1]!=A.shape[2] or not len(A) or not np.isfinite(A).all() or not np.isfinite(B).all() or min(A.min(),B.min())<0:raise ValueError('bad matrices')
    T=subdivisions(A.shape[-1],depth);bounds={}
    for factor in factors:
        coarse=leaf_lower(A,B,factor);fine=np.full(len(A),np.inf)
        for t in T:
            At=(t@A)@t.T;Bt=(t@B)@t.T
            fine=np.minimum(fine,leaf_lower(At,Bt,factor))
        v=np.maximum(coarse,fine);i=int(np.argmin(v));lo=float(v[i]);bounds[str(factor)]=dict(L=factor*L0,lower=lo*r*L0,relative=lo,coarse_relative=float(coarse.min()),subdivided_relative=float(fine.min()),worst_simplex=i,positive_simplexes=int(sum(v>0)))
    return bounds


def analyze_anchor(lm,enc,r,v,prev,cover,cfg,wmax,bmax,net):
    rec=dict(index=r['index'],status='historical_panel_unavailable',attempts=[],expected_pairs=len(net['vertices'])//2)
    if v['status']!='ok' or prev['status']!='ok' or cover['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);cfg=dict(cfg,cap=cap);c=np.asarray(v['center_coefficients'],float);ideal=h+c@D;center=ideal.astype(np.float32).astype(float)
    if state_hash(center)!=v['center_hash'] or cover['center_hash']!=v['center_hash']:raise RuntimeError('historical center hash mismatch')
    ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    if set(S)!=set(v['center_support']) or compare_code(ref,ref,cfg) is None:raise RuntimeError('historical center code')
    X0,Y0,oldhashes=reconstruct(v,h,D,cfg,enc,ref,wmax,bmax);L0=intrinsic(X0,Y0)
    if abs(L0-prev['fit']['intrinsic'])>1e-8 or abs(L0-cover['intrinsic'])>1e-8:raise RuntimeError('historical intrinsic mismatch')
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P
    if Q.shape[1]!=v['reachable_rank'] or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0) or np.max(abs(B[S]@P),initial=0)>1e-8:raise RuntimeError('historical reachable space mismatch')
    hh,margin,tok,vals,J=vector_jacobian(lm,r['text'],r['tokens'],center)
    if not np.array_equal(hh,center) or tok!=v['tokens'] or tok!=cover['tokens'] or np.max(abs(vals-np.asarray(v['center_logits'])))>cfg['replay_tol']:raise RuntimeError('historical center replay mismatch')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if not np.allclose(sv,v['spectrum'],atol=1e-5,rtol=1e-4) or not np.allclose(sv,cover['spectrum'],atol=1e-5,rtol=1e-4):raise RuntimeError('historical spectrum mismatch')
    dim=net['dim'];M=P@Vt[:dim].T;V=D.T@M;ortho=float(np.linalg.norm(V.T@V-np.eye(dim),2))
    if ortho>1e-8 or np.max(abs(B[S]@M),initial=0)>1e-8:raise RuntimeError('mode check')
    ball=ball_geometry(c,M,z,B,S,cost,cfg['rho'],cap);rec.update(intrinsic=L0,center_hash=v['center_hash'],tokens=tok,spectrum=sv.tolist(),ball=ball,orthogonality_error=ortho,mode_coefficient_directions=M.T.tolist(),center_coefficients=c.tolist(),historical_cover_radius=cover['radius'])
    rad=ball['radius'];n0=min(float(v['distance']),1.8*rad) if rad is not None else float(v['distance'])
    if n0<=1e-5:rec['status']='insufficient_radius';return rec
    pairs=None
    for frac in DOSES:
        n=n0*frac;good=[];seen=set();why='ok'
        if n<=1e-5:break
        for w in net['vertices'][::2]:
            x,why=prepare(enc,h,D,c,M@w,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:break
            hs=[state_hash(t) for t in x['states']]
            if len(set(hs))!=2 or any(t in seen for t in hs):why='duplicate_endpoint';break
            seen.update(hs);good.append(x)
        rec['attempts'].append(dict(fraction=frac,distance=n,accepted=len(good),reason=why))
        if len(good)==rec['expected_pairs']:pairs=good;break
    if pairs is None:rec['status']='no_complete_mesh';return rec
    X=[];Y=[];out=[]
    for i,(w,x) in enumerate(zip(net['vertices'][::2],pairs)):
        target=n/2*(V@w);st=x['states'];err=float(np.linalg.norm(st[0]-(ideal+target))+np.linalg.norm(st[1]-(ideal-target)))
        m,y=measure(lm,r['text'],tok,x,J,cfg['replay_tol']);m.update(pair=i,vector=w.tolist(),endpoint_rounding_sum=err);X.extend(st);Y.extend(y.T);out.append(m)
        if (i+1)%50==0:print(' anchor',r['index'],'measured pairs',i+1,'/',len(pairs),flush=True)
    X=np.asarray(X);Y=np.asarray(Y);A,B=matrices(X,Y,net['simplices'],n/2,L0);bounds=certificate(A,B,n/2,L0)
    U=np.linalg.qr(V,mode='reduced')[0];hi=upper(X,Y,U)+GUARD;Li=intrinsic(X,Y)
    if hi+1e-7<Li:raise RuntimeError('upper below intrinsic')
    oldcoverhashes={h for m in cover['panel'] for h in m['state_hashes']}
    rec.update(status='ok',fraction=frac,distance=n,radius=n/2,verified_pairs=len(out),panel=out,rank3_error_bounds=bounds,rank4_mesh_upper=float(hi) if np.isfinite(hi) else None,mesh_intrinsic=Li,max_rounding_sum=max(m['endpoint_rounding_sum'] for m in out),historical_overlap=len(oldhashes&seen),cover_overlap=len(oldcoverhashes&seen),A=A.tolist(),B=B.tolist())
    return rec


def run(a):
    q=source(a.qwen_source);src=source(a.source);cfg=resolved_settings(q,a.qwen_source,a.discovery);old=source(a.previous);prev=source(a.relative);cover=source(a.cover)
    if len(q['anchors'])!=24 or len(src['anchors'])!=24 or [r['index'] for r in q['anchors']]!=list(range(24)) or [(r['index'],r['text']) for r in src['anchors']]!=[(r['index'],r['text']) for r in q['anchors']]:raise ValueError('expected identical 24 IOI prompts')
    if a.family=='qwen':
        if sha(a.source)!=sha(a.qwen_source):raise ValueError('Qwen source mismatch')
        scfg=cfg;saecfg=Path(a.sae)/'config.json'
    else:
        scfg=src['settings'];saecfg=Path(a.sae)/HOOK/'cfg.json'
        if scfg.get('task')!='ioi' or scfg.get('source_sha256')!=sha(a.qwen_source) or scfg.get('native_k')!=32 or scfg.get('dtype')!='fp32':raise ValueError('wrong Llama source')
    for k in ('seed','layer','rho','q','code_tol','replay_tol','donors','cap_factor'):
        if scfg.get(k)!=cfg.get(k):raise ValueError('protocol mismatch '+k)
    if sha(Path(a.model)/'config.json')!=scfg['model_config_sha256'] or sha(saecfg)!=scfg['sae_config_sha256']:raise ValueError('model/SAE config mismatch')
    for d,protocol,ids in [(old,'v50-crossmodel-finite-width',range(24)),(prev,'v51-relative-width',range(24)),(cover,'v52-finite-cover-width',INDICES)]:
        s=d['settings']
        if not d.get('complete') or s.get('seed')!=67 or s.get('protocol')!=protocol or s.get('family')!=a.family or s.get('source_sha256')!=sha(a.source) or s.get('qwen_source_sha256')!=sha(a.qwen_source) or s.get('q')!=cfg['q'] or s.get('code_tol')!=cfg['code_tol']:raise ValueError('prior protocol mismatch '+protocol)
        if len(d['anchors'])!=len(ids) or {r['index'] for r in d['anchors']}!=set(ids):raise ValueError('incomplete history')
    if prev['settings']['previous_sha256']!=sha(a.previous) or prev['settings']['relative_factor']!=4. or cover['settings']['previous_sha256']!=sha(a.previous) or cover['settings']['relative_sha256']!=sha(a.relative):raise ValueError('historical linkage mismatch')
    net=mesh();settings=dict(protocol='v53-simplicial-width',seed=67,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),previous_sha256=sha(a.previous),relative_sha256=sha(a.relative),cover_sha256=sha(a.cover),model=a.model,sae=a.sae,device=a.device,threads=a.threads,indices=list(INDICES),dim=DIM,grid=GRID,depth=DEPTH,pairs=len(net['vertices'])//2,simplices=len(net['simplices']),factors=list(FACTORS),q=cfg['q'],code_tol=cfg['code_tol'],torch=str(torch.__version__))
    out=Path(a.output);data=dict(settings=settings,anchors=[],integer_vertices=net['integer_vertices'],simplices=net['simplices'].tolist())
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer'])
    if a.family=='llama':
        enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
        if enc.checkpoint_sha!=scfg['sae_sha256']:raise ValueError('Llama SAE hash mismatch')
    else:
        lm=LM(la);enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    maps=[{r['index']:r for r in d['anchors']} for d in (src,old,prev,cover)];done={r['index'] for r in data['anchors']}
    for idx in (INDICES[:a.anchors] if a.anchors else INDICES):
        if idx in done:continue
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,*(m[idx] for m in maps),cfg,wmax,bmax,net);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data);print('anchor',idx,rec['status'],'rank3 bound at 2L0',rec.get('rank3_error_bounds',{}).get('2.0'),flush=True)
    data.update(complete=len(data['anchors'])==len(INDICES),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['llama','qwen'],required=True)
    for k in ('source','qwen-source','previous','relative','cover','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=len(INDICES) or a.threads<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
