"""v59: frozen cross-polytope refinement, finite universal dimension >=5.
All mesh directions selected before intervention output measurement; topology
is an abstract antipodal sphere. No continuous model or curvature claim.
"""
import argparse, heapq, itertools, json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_cover_width import (source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic,load_anchor,encode_state,compare_code,reachable,vector_jacobian,state_hash,prepare,measure,ball_geometry,intrinsic,reconstruct,DOSES,SEED)
from mnsd_adaptive_width import canon,split,local_matrices,cross_all,allpair_upper
from mnsd_metric_certificate import quad_bounds,direct_matrix,check_lower,helmert
from mnsd_reconstruction_width import reconstruct as reconstruct_refinement, stream_sha
from mnsd_simplicial_width import squared_distances
from summarize_refinement_replication import verify as verify_v56

PROTOCOL='v59-sparse-highdim-width'
DIM=5
INDICES=(3,9,15,21)
TARGET=2.
MARGIN=.15
CAP=768
FACTORS=(1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)
GUARD=1e-9


def topology(cells,n,d):
    cells=set(map(tuple,cells));full=cells|{tuple(sorted(i^1 for i in s)) for s in cells}
    if len(full)!=2*len(cells) or any(len(s)!=d or len(set(s))!=d or any(i<0 or i>=n or (i^1) in s for i in s) for s in full):raise ValueError('invalid cells')
    if set(range(n))!={i for s in full for i in s}:raise ValueError('unused vertex')
    if any(v!=2 for v in Counter(f for s in full for f in itertools.combinations(s,d-1)).values()):raise ValueError('incidence failure')


def plan(sv,budget=CAP,target=TARGET,margin=MARGIN):
    """Only frozen spectrum and ideal geometry. Cross-polytope boundary is S^(d-1).
    Every antipodal stellar edge split preserves its abstract PL topology.
    Stop on predicted guarded margin or cap; do not inspect real outputs.
    """
    sv=np.asarray(sv,float);d=len(sv)
    if d<2 or d>6 or budget<d or not np.isfinite(sv).all() or np.any(sv<=0) or target<=0 or margin<0:raise ValueError('bad plan')
    W=np.array([s*np.eye(d)[i] for i in range(d) for s in (1,-1)])
    cells={canon(s) for s in itertools.product(*[(2*i,2*i+1) for i in range(d)])}
    heap=[];scores={};trace=[];edges=[]
    def score(cs):
        cs=sorted(cs)
        for start in range(0,len(cs),256):
            ss=cs[start:start+256];cross,B=local_matrices(W,W*sv,ss);lo,*_=quad_bounds(direct_matrix(cross,B,target,0.))
            for s,l in zip(ss,lo):scores[s]=float(l);heapq.heappush(heap,(float(l),s))
    score(cells)
    while True:
        while heap[0][1] not in scores:heapq.heappop(heap)
        l,s=heap[0];n=len(W)//2
        if (n-d)%32==0 or l>=margin or n==budget:trace.append([n,len(cells),l])
        if l>=margin or n==budget:break
        edge=min({canon(e) for e in itertools.combinations(s,2)},key=lambda e:(-float(np.linalg.norm(W[e[0]]-W[e[1]])),e))
        v=W[edge[0]]+W[edge[1]];v/=np.linalg.norm(v)
        if np.min(np.linalg.norm(W-v,axis=1))<1e-12:raise RuntimeError('duplicate ideal direction')
        new=len(W);rm,ad=split(cells,edge,new);cells=(cells-rm)|ad;W=np.vstack([W,v,-v]);edges.append(list(edge))
        for x in rm:del scores[x]
        score(ad)
    topology(cells,len(W),d)
    if not np.allclose(W[::2],-W[1::2],rtol=0,atol=1e-14):raise RuntimeError('antipodal error')
    return dict(vertices=W,cells=sorted(cells),edges=edges,trace=trace,stop='predicted_margin' if l>=margin else 'budget',predicted_min=float(l))


def compact_plan(p):return dict(vertices=p['vertices'].tolist(),cells=[list(s) for s in p['cells']],edges=p['edges'],trace=p['trace'],stop=p['stop'],predicted_min=p['predicted_min'])


def certificate(cross,B,factors=FACTORS):
    cross=np.asarray(cross,float);B=np.asarray(B,float)
    if cross.shape!=B.shape or cross.ndim!=3 or not len(B) or not np.isfinite(cross).all() or not np.isfinite(B).all() or min(cross.min(),B.min())<0:raise ValueError('bad certificate matrices')
    out={};den=4*float(cross.max())+GUARD
    for a in factors:
        C=direct_matrix(cross,B,a,0.);low,high,lw,uw,_=quad_bounds(C);i=int(np.argmin(high));q=float(low.min())
        out[str(a)]=dict(min_lower=q,min_upper=float(high[i]),relative_lower=max(0.,q/den),weights=lw.tolist(),upper_cell=i,upper_weights=uw[i].tolist(),nonpositive_cells=int(sum(low<=0)))
    return out


def panel_rows(rows):
    H=helmert(16);Y=[];hashes=[]
    for p in rows:
        a=np.asarray(p['logits'],float)
        if a.shape!=(2,16) or not np.isfinite(a).all() or p['repeat_error']!=0 or len(p['state_hashes'])!=2:raise ValueError('bad endpoint record')
        Y.extend(a@H.T);hashes.extend(p['state_hashes'])
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate endpoints')
    return np.asarray(Y),hashes


def merge(X,Y,hh,X0,Y0,hh0):
    """Preserve old points, then append genuinely new hashes; exact duplicate replay."""
    ix={h:i for i,h in enumerate(hh0)};keep=[]
    for i,h in enumerate(hh):
        if h in ix:
            j=ix[h]
            if not np.array_equal(X[i],X0[j]) or not np.allclose(Y[i],Y0[j],atol=1e-12,rtol=0):raise ValueError('historical duplicate mismatch')
        else:keep.append(i)
    return np.vstack([X0,X[keep]]),np.vstack([Y0,Y[keep]]),list(hh0)+[hh[i] for i in keep]


def analyze_anchor(lm,enc,r,v,prev,old,cfg,wmax,bmax,budget=CAP):
    rec=dict(index=r['index'],status='historical_panel_unavailable',attempts=[])
    if v['status']!='ok' or prev['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);cfg=dict(cfg,cap=cap)
    c=np.asarray(v['center_coefficients'],float);ideal=h+c@D;center=ideal.astype(np.float32).astype(float)
    if state_hash(center)!=v['center_hash']:raise ValueError('center hash')
    ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    if set(S)!=set(v['center_support']) or compare_code(ref,ref,cfg) is None:raise ValueError('center code')
    X0,Y0,oldhashes=reconstruct(v,h,D,cfg,enc,ref,wmax,bmax);L0=intrinsic(X0,Y0)
    if abs(L0-prev['fit']['intrinsic'])>1e-8:raise ValueError('historical intrinsic')
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P
    if Q.shape[1]!=v['reachable_rank'] or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0) or np.max(abs(B[S]@P),initial=0)>1e-8:raise ValueError('fiber geometry')
    hh,margin,tok,vals,J=vector_jacobian(lm,r['text'],r['tokens'],center)
    if not np.array_equal(hh,center) or tok!=v['tokens'] or np.max(abs(vals-np.asarray(v['center_logits'])))>cfg['replay_tol']:raise ValueError('center replay')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if not np.allclose(sv,v['spectrum'],atol=1e-5,rtol=1e-4):raise ValueError('spectrum replay')
    M=P@Vt[:DIM].T;V=D.T@M
    if not np.allclose(V.T@V,np.eye(DIM),atol=1e-8,rtol=0) or np.max(abs(B[S]@M),initial=0)>1e-8:raise ValueError('mode check')
    # Frozen plan uses no new endpoint observations; selected before preflight.
    ratios=sv[:DIM]/L0;net=plan(ratios,budget);W=net['vertices'];cells=net['cells'];ball=ball_geometry(c,M,z,B,S,cost,cfg['rho'],cap)
    rec.update(intrinsic=L0,center_hash=v['center_hash'],tokens=tok,spectrum=sv.tolist(),frozen_ratios=ratios.tolist(),plan=compact_plan(net),ball=ball,center_coefficients=c.tolist(),mode_coefficient_directions=M.T.tolist(),orthogonality_error=float(np.linalg.norm(V.T@V-np.eye(DIM),2)),full_center_jacobian_ratio=float(np.linalg.norm(J,2)/L0))
    # Full Jacobian ratio is only an empirical local diagnostic, not a global bound.
    rad=ball['radius'];n0=min(float(v['distance']),1.8*rad) if rad is not None else float(v['distance']);pairs=None
    if n0<=1e-5:rec['status']='insufficient_radius';return rec
    for frac in DOSES:
        n=n0*frac;good=[];seen=set();why='ok'
        if n<=1e-5:break
        for w in W[::2]:
            x,why=prepare(enc,h,D,c,M@w,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:break
            hs=[state_hash(t) for t in x['states']]
            if len(set(hs))!=2 or any(t in seen for t in hs):why='duplicate_endpoint';break
            seen.update(hs);good.append(x)
        rec['attempts'].append(dict(fraction=frac,distance=n,accepted=len(good),reason=why))
        if len(good)==len(W)//2:pairs=good;break
    if pairs is None:rec['status']='no_complete_mesh';return rec
    X=[];Y=[];records=[]
    for i,(w,x) in enumerate(zip(W[::2],pairs)):
        m,y=measure(lm,r['text'],tok,x,J,cfg['replay_tol'])
        if m['repeat_error']!=0:raise ValueError('endpoint replay mismatch')
        m.update(pair=i,vector=w.tolist());X.extend(x['states']);Y.extend(y.T);records.append(m)
        if (i+1)%100==0:print(' anchor',r['index'],'measured',i+1,'/',len(pairs),flush=True)
    X=np.asarray(X);Y,hh=panel_rows(records);rad=n/2;Xn=(X-center)/rad;Yn=(Y-Y.mean(0))/(rad*L0)
    cross,BB=cross_all(Xn,Yn,cells);bounds=certificate(cross,BB);full,hi,Z=allpair_upper(Xn,Yn,V)
    if hi is not None and hi+1e-7<full:raise ValueError('invalid upper')
    # Old four-dimensional panel is reconstructed from v56, not re-evaluated.
    union=dict(status='old_mesh_unavailable')
    if old['status']=='ok':
        base=old['base'];arm=old['arms']['surrogate']
        if base['center_hash']!=v['center_hash'] or base['tokens']!=tok or abs(base['intrinsic']-L0)>1e-8:raise ValueError('v56 center linkage')
        XO,co,_=reconstruct_refinement(h,D,base,arm,cfg);YO,HO=panel_rows(base['panel']+arm['records'])
        if not np.array_equal(co,center):raise ValueError('v56 center replay')
        XX,YY,HH=merge(X,Y,hh,XO,YO,HO);fu,hu,ZZ=allpair_upper((XX-center)/rad,(YY-YY.mean(0))/(rad*L0),V)
        union=dict(status='ok',old_rank4_upper_ratio=arm['rank4_upper_ratio'],old_exact4_at_2=bool(arm['bounds']['2.0']['relative_lower']>0 and arm['rank4_upper_ratio'] is not None and arm['rank4_upper_ratio']<=2.),endpoints=len(HH),overlap=len(hh)+len(HO)-len(HH),intrinsic_ratio=fu,rank5_upper_ratio=hu,projected_coordinates=ZZ.tolist(),hashes=HH)
    for a,b in bounds.items():
        b['raw_lower']=b['relative_lower']*rad*L0;b['exact5_mesh']=bool(b['relative_lower']>0 and hi is not None and hi<=float(a));b['exact5_union']=bool(b['relative_lower']>0 and union.get('rank5_upper_ratio') is not None and union['rank5_upper_ratio']<=float(a))
    rec.update(status='ok',radius=rad,distance=n,verified_pairs=len(records),panel=records,B=BB.tolist(),intrinsic_ratio=full,rank5_upper_ratio=hi,projected_coordinates=Z.tolist(),bounds=bounds,union=union,historical_v50_overlap=len(set(hh)&oldhashes))
    return rec

def run(a):
    q=source(a.qwen_source);src=source(a.source);cfg=resolved_settings(q,a.qwen_source,a.discovery);old=source(a.previous);prev=source(a.relative);refinement=source(a.refinement)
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
    verify_v56(refinement)
    rs=refinement['settings']
    if not refinement.get('complete') or rs['protocol']!='v56-refinement-replication' or rs['family']!=a.family or rs['seed']!=SEED or rs['source_sha256']!=sha(a.source) or rs['qwen_source_sha256']!=sha(a.qwen_source) or rs['previous_sha256']!=sha(a.previous) or rs['relative_sha256']!=sha(a.relative) or rs['indices']!=list(INDICES) or rs['budget']!=128:raise ValueError('v56 linkage mismatch')
    weightpath=Path(a.sae)/(f"layer{cfg['layer']}.sae.pt" if a.family=='qwen' else HOOK+'/sae.safetensors');weightsha=stream_sha(weightpath)
    if a.family=='llama' and weightsha!=scfg['sae_sha256']:raise ValueError('SAE weight hash mismatch')
    settings=dict(sae_weight_sha256=weightsha,protocol=PROTOCOL,seed=SEED,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),previous_sha256=sha(a.previous),relative_sha256=sha(a.relative),refinement_sha256=sha(a.refinement),model=a.model,sae=a.sae,device=a.device,threads=a.threads,indices=list(INDICES),dim=DIM,factors=list(FACTORS),target=TARGET,margin=MARGIN,budget=CAP,q=cfg['q'],code_tol=cfg['code_tol'],torch=str(torch.__version__))
    out=Path(a.output);data=dict(settings=settings,anchors=[])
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
    maps=[{r['index']:r for r in d['anchors']} for d in (src,old,prev,refinement)];done={r['index'] for r in data['anchors']}
    for idx in (INDICES[:a.anchors] if a.anchors else INDICES):
        if idx in done:continue
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,*(m[idx] for m in maps),cfg,wmax,bmax);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);data['complete']=len(data['anchors'])==len(INDICES);atomic(out,data);print('anchor',idx,rec['status'],'pairs',rec.get('verified_pairs'), 'rank5 upper',rec.get('rank5_upper_ratio'),flush=True)
    data.update(complete=len(data['anchors'])==len(INDICES),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['llama','qwen'],required=True)
    for k in ('source','qwen-source','previous','relative','refinement','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=len(INDICES) or a.threads<1:p.error('bad settings')
    run(a)
if __name__=='__main__':main()
