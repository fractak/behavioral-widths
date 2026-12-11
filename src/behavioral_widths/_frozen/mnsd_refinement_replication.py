"""v56: fixed-protocol replication of adaptive refinement, with frozen Jacobian control."""
import argparse, itertools, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_cover_width import (source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic,
    load_anchor,encode_state,compare_code,reachable,vector_jacobian,state_hash,prepare,measure,ball_geometry,upper,intrinsic,
    reconstruct,DOSES,SEED)

from mnsd_simplicial_width import mesh, matrices, certificate, DIM, GRID, DEPTH, GUARD
from mnsd_adaptive_width import (topology,split,choose,cell_scores,snapshot,cross_all,bounds,allpair_upper,TARGET,FACTORS,BUDGET)
from mnsd_minimal_completion import helmert
from mnsd_finite_modes import fixed_logits
from collections import Counter

INDICES=(3,9,15,21)
POLICIES=("adaptive","geometric","surrogate")

def refine(W,X,Y,cells,measure_pair,policy,surrogate,budget=BUDGET):
    """X and Y are normalized by radius and radius*L0, respectively.
    Callback returns (two actual normalized states, outputs, record), or (None,reason).
    No failed attempt changes topology. Continue through fixed budget even after success.
    """
    if policy not in POLICIES:raise ValueError("unknown policy")
    surrogate=np.asarray(surrogate,float)
    if surrogate.shape!=(4,) or not np.isfinite(surrogate).all() or np.any(surrogate<0):raise ValueError("bad frozen spectrum")
    W=np.array(W,float);X=np.array(X,float);Y=np.array(Y,float);cells={tuple(map(int,s)) for s in cells};topology(cells,len(W));scores=cell_scores(X,Y,cells);blocked=set();history=[];records=[];trace=[snapshot(scores,0,0)]
    selection=cell_scores(W,W*surrogate,cells) if policy=="surrogate" else scores
    for _ in range(2*budget):
        if len(records)>=budget:break
        e=choose(cells,selection,W,blocked,"adaptive" if policy=="surrogate" else policy)
        if e is None:break
        v=W[e[0]]+W[e[1]];v/=np.linalg.norm(v)
        # Detect existing ideal direction before model evaluation. No vertex merging.
        if np.min(np.linalg.norm(W-v,axis=1))<1e-10:result,why=None,'existing_direction'
        else:result,why=measure_pair(v)
        step=dict(edge=list(e),status=why)
        if result is None:blocked.add(e);history.append(step);continue
        x,y,rec=result;new=len(W);rm,ad=split(cells,e,new);cells=(cells-rm)|ad
        W=np.vstack([W,v,-v]);X=np.vstack([X,x]);Y=np.vstack([Y,y]);records.append(rec)
        step.update(new_vertex=new,incident_cells=len(rm));history.append(step)
        for s in rm:del scores[s]
        scores.update(cell_scores(X,Y,ad))
        if policy=="surrogate":
            for s in rm:del selection[s]
            selection.update(cell_scores(W,W*surrogate,ad))
        if len(records)%16==0:trace.append(snapshot(scores,len(records),len(history)))
    topology(cells,len(W));trace.append(snapshot(scores,len(records),len(history)));return W,X,Y,sorted(cells),history,records,trace

def analyze_anchor(lm,enc,r,v,prev,cfg,wmax,bmax,net,budget=BUDGET):
    rec=dict(index=r['index'],status='historical_panel_unavailable',attempts=[],expected_pairs=len(net['vertices'])//2)
    if v['status']!='ok' or prev['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);cfg=dict(cfg,cap=cap);c=np.asarray(v['center_coefficients'],float);ideal=h+c@D;center=ideal.astype(np.float32).astype(float)
    if state_hash(center)!=v['center_hash']:raise RuntimeError('historical center hash mismatch')
    ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    if set(S)!=set(v['center_support']) or compare_code(ref,ref,cfg) is None:raise RuntimeError('historical center code')
    X0,Y0,oldhashes=reconstruct(v,h,D,cfg,enc,ref,wmax,bmax);L0=intrinsic(X0,Y0)
    if abs(L0-prev['fit']['intrinsic'])>1e-8:raise RuntimeError('historical intrinsic mismatch')
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P
    if Q.shape[1]!=v['reachable_rank'] or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0) or np.max(abs(B[S]@P),initial=0)>1e-8:raise RuntimeError('historical reachable space mismatch')
    hh,margin,tok,vals,J=vector_jacobian(lm,r['text'],r['tokens'],center)
    if not np.array_equal(hh,center) or tok!=v['tokens'] or np.max(abs(vals-np.asarray(v['center_logits'])))>cfg['replay_tol']:raise RuntimeError('historical center replay mismatch')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if not np.allclose(sv,v['spectrum'],atol=1e-5,rtol=1e-4):raise RuntimeError('historical spectrum mismatch')
    dim=net['dim'];M=P@Vt[:dim].T;V=D.T@M;ortho=float(np.linalg.norm(V.T@V-np.eye(dim),2))
    if ortho>1e-8 or np.max(abs(B[S]@M),initial=0)>1e-8:raise RuntimeError('mode check')
    ball=ball_geometry(c,M,z,B,S,cost,cfg['rho'],cap);rec.update(intrinsic=L0,center_hash=v['center_hash'],tokens=tok,spectrum=sv.tolist(),ball=ball,orthogonality_error=ortho,mode_coefficient_directions=M.T.tolist(),center_coefficients=c.tolist())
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
        m,y=measure(lm,r['text'],tok,x,J,cfg['replay_tol'])
        if m['repeat_error']!=0:raise RuntimeError('initial endpoint replay mismatch')
        m.update(pair=i,vector=w.tolist(),endpoint_rounding_sum=err);X.extend(st);Y.extend(y.T);out.append(m)
        if (i+1)%50==0:print(' anchor',r['index'],'measured pairs',i+1,'/',len(pairs),flush=True)
    X=np.asarray(X);Y=np.asarray(Y);A,B=matrices(X,Y,net['simplices'],n/2,L0);base_bounds=certificate(A,B,n/2,L0)
    U=np.linalg.qr(V,mode='reduced')[0];hi=upper(X,Y,U)+GUARD;Li=intrinsic(X,Y)
    if hi+1e-7<Li:raise RuntimeError('upper below intrinsic')
    rec.update(status='ok',fraction=frac,distance=n,radius=n/2,verified_pairs=len(out),panel=out,rank3_error_bounds=base_bounds,rank4_mesh_upper=float(hi) if np.isfinite(hi) else None,mesh_intrinsic=Li,max_rounding_sum=max(m['endpoint_rounding_sum'] for m in out),historical_overlap=len(oldhashes&seen),A=A.tolist(),B=B.tolist())
    base=rec
    # All arms have the same initial mesh, lift, radius, L0 and verification.
    # Frozen surrogate is the center SVD, not fitted to the mesh outputs.
    surrogate=sv[:dim]/L0
    origin=Y.mean(0);Xn=(X-center)/(n/2);Yn=(Y-origin)/(n/2*L0);H=helmert(16);arms={}
    for policy in POLICIES:
        known=set(seen)
        def measure_pair(w):
            x,why=prepare(enc,h,D,c,M@w,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:return None,why
            st=x['states'];hs=[state_hash(z) for z in st]
            if len(set(hs))!=2 or any(k in known for k in hs):return None,'duplicate_endpoint'
            a=np.array([fixed_logits(lm,r['text'],tok,z) for z in st]);b=np.array([fixed_logits(lm,r['text'],tok,z) for z in st[::-1]])[::-1]
            if not np.array_equal(a,b):raise RuntimeError('new endpoint replay mismatch')
            known.update(hs);record=dict({k:z for k,z in x.items() if k!='states'},vector=w.tolist(),state_hashes=hs,logits=a.tolist(),repeat_error=0.)
            return ((st-center)/(n/2),(a@H.T-origin)/(n/2*L0),record),'ok'
        W,XX,YY,cells,history,records,trace=refine(net['vertices'],Xn,Yn,net['simplices'],measure_pair,policy,surrogate,budget)
        cross,B= cross_all(XX,YY,cells);b=bounds(cross,B);full,hi,Z=allpair_upper(XX,YY,V)
        arms[policy]=dict(new_pairs=len(records),attempts=len(history),history=history,records=records,trace=trace,cells=[list(t) for t in cells],B=B.tolist(),bounds=b,intrinsic_ratio=full,rank4_upper_ratio=hi,projected_coordinates=Z.tolist())
        print(' anchor',r['index'],policy,'pairs',len(records),'factor3',b['3.0']['relative_lower'],'rank4 upper',hi,flush=True)
    return dict(index=r['index'],status='ok',radius=n/2,intrinsic=L0,base=base,surrogate_singular_values=surrogate.tolist(),arms=arms)

def run(a):
    q=source(a.qwen_source);src=source(a.source);cfg=resolved_settings(q,a.qwen_source,a.discovery);old=source(a.previous);prev=source(a.relative)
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
    for d,protocol,ids in [(old,'v50-crossmodel-finite-width',range(24)),(prev,'v51-relative-width',range(24))]:
        s=d['settings']
        if not d.get('complete') or s.get('seed')!=67 or s.get('protocol')!=protocol or s.get('family')!=a.family or s.get('source_sha256')!=sha(a.source) or s.get('qwen_source_sha256')!=sha(a.qwen_source) or s.get('q')!=cfg['q'] or s.get('code_tol')!=cfg['code_tol']:raise ValueError('prior protocol mismatch '+protocol)
        if len(d['anchors'])!=len(ids) or {r['index'] for r in d['anchors']}!=set(ids):raise ValueError('incomplete history')
    if prev['settings']['previous_sha256']!=sha(a.previous) or prev['settings']['relative_factor']!=4.:raise ValueError('historical linkage mismatch')
    net=mesh();settings=dict(protocol='v56-refinement-replication',seed=67,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),previous_sha256=sha(a.previous),relative_sha256=sha(a.relative),model=a.model,sae=a.sae,device=a.device,threads=a.threads,indices=list(INDICES),dim=DIM,grid=GRID,depth=DEPTH,pairs=len(net['vertices'])//2,simplices=len(net['simplices']),factors=list(FACTORS),policies=list(POLICIES),target=TARGET,budget=a.budget,q=cfg['q'],code_tol=cfg['code_tol'],torch=str(torch.__version__))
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
    maps=[{r['index']:r for r in d['anchors']} for d in (src,old,prev)];done={r['index'] for r in data['anchors']}
    for idx in (INDICES[:a.anchors] if a.anchors else INDICES):
        if idx in done:continue
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,*(m[idx] for m in maps),cfg,wmax,bmax,net,a.budget);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);data['complete']=len(data['anchors'])==len(INDICES);atomic(out,data);print('anchor',idx,rec['status'],'completed',list(rec.get('arms',{})),flush=True)
    data.update(complete=len(data['anchors'])==len(INDICES),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['llama','qwen'],required=True)
    for k in ('source','qwen-source','previous','relative','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');p.add_argument('--budget',type=int,default=BUDGET);a=p.parse_args()
    if not 0<=a.anchors<=len(INDICES) or a.threads<1 or a.budget<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
