"""v55: conforming antipodal adaptive edge refinement of v53 meshes.
Compare certificate-guided against geometric refinement, same fixed budget.
"""
import argparse, json, itertools
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from mnsd_cover_width import (source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic,load_anchor,encode_state,compare_code,state_hash,prepare,intrinsic,INDICES,SEED)
from mnsd_minimal_completion import helmert
from mnsd_finite_modes import fixed_logits
from mnsd_simplicial_width import mesh,matrices,squared_distances
from mnsd_metric_certificate import direct_matrix,quad_bounds,metric_eval,check_lower,verify_record

TARGET=3.
FACTORS=(2.,2.5,3.,3.5,4.)
BUDGET=128
GUARD=1e-9

def canon(s):
    a=tuple(sorted(map(int,s)));b=tuple(sorted(i^1 for i in a));return min(a,b)

def topology(cells,n):
    full=set(cells)|{tuple(sorted(i^1 for i in s)) for s in cells}
    if len(full)!=2*len(cells) or any(len(s)!=4 or len(set(s))!=4 or any(i<0 or i>=n for i in s) or any((i^1) in s for i in s) for s in full):raise ValueError('invalid tetrahedra')
    if set(range(n))!={i for s in full for i in s}:raise ValueError('unused vertex')
    if any(v!=2 for v in Counter(f for s in full for f in itertools.combinations(s,3)).values()):raise ValueError('mesh incidence failure')
    return full

def split(cells,edge,new):
    """Subdivide all tetrahedra incident to either antipodal edge. IDs new,new^1.
    A stellar subdivision of an edge preserves the abstract PL sphere.
    """
    if new%2 or tuple(edge)!=canon(edge) or edge[0]^1==edge[1]:raise ValueError('bad edge')
    op=tuple(sorted(i^1 for i in edge));removed=set();added=set()
    for s in cells:
        if set(edge)<=set(s):a,b=edge;m=new
        elif set(op)<=set(s):a,b=op;m=new^1
        else:continue
        removed.add(s)
        added.add(canon([i for i in s if i!=a]+[m]));added.add(canon([i for i in s if i!=b]+[m]))
    if not removed or len(added)!=2*len(removed) or (added&(cells-removed)):raise ValueError('invalid subdivision')
    return removed,added

def local_matrices(X,Y,cells):
    s=np.asarray(list(cells),int);t=s^1;xp=X[s];xm=X[t];yp=Y[s];ym=Y[t]
    cross=np.linalg.norm(yp[:,:,None,:]-ym[:,None,:,:],axis=-1)
    B=(np.sum((xp[:,:,None,:]-xp[:,None,:,:])**2,axis=-1)+np.sum((xm[:,:,None,:]-xm[:,None,:,:])**2,axis=-1))/2
    return cross,B

def cell_scores(X,Y,cells):
    # Chunk ambient distance calculations to avoid a large ncell*4*4*d buffer.
    scores={};cells=sorted(cells)
    for i in range(0,len(cells),32):
        s=cells[i:i+32];cross,B=local_matrices(X,Y,s);lo,hi,*_=quad_bounds(direct_matrix(cross,B,TARGET,0.))
        for key,a,b,g in zip(s,lo,hi,B.max(axis=(1,2))):scores[key]=(float(a),float(b),float(g))
    return scores

def choose(cells,scores,W,blocked,policy):
    order=sorted(cells,key=lambda s:(scores[s][0],s) if policy=='adaptive' else (-scores[s][2],s))
    for s in order:
        edges={canon(e) for e in itertools.combinations(s,2)}-blocked
        if edges:
            return min(edges,key=lambda e:(-float(np.linalg.norm(W[e[0]]-W[e[1]])),e))
    return None

def snapshot(scores,n,attempts):
    v=np.array(list(scores.values()));return dict(new_pairs=n,attempts=attempts,cells=len(v),min_lower=float(v[:,0].min()),min_upper=float(v[:,1].min()),nonpositive_cells=int(sum(v[:,0]<=0)))

def refine(W,X,Y,cells,measure_pair,policy,budget=BUDGET):
    """X and Y are normalized by radius and radius*L0, respectively.
    Callback returns (two actual normalized states, outputs, record), or (None,reason).
    No failed attempt changes topology. Continue through fixed budget even after success.
    """
    W=np.array(W,float);X=np.array(X,float);Y=np.array(Y,float);cells={tuple(map(int,s)) for s in cells};topology(cells,len(W));scores=cell_scores(X,Y,cells);blocked=set();history=[];records=[];trace=[snapshot(scores,0,0)]
    for _ in range(2*budget):
        if len(records)>=budget:break
        e=choose(cells,scores,W,blocked,policy)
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
        if len(records)%16==0:trace.append(snapshot(scores,len(records),len(history)))
    topology(cells,len(W));trace.append(snapshot(scores,len(records),len(history)));return W,X,Y,sorted(cells),history,records,trace

def cross_all(X,Y,cells):
    s=np.asarray(sorted(cells) if isinstance(cells,set) else cells,int);t=s^1;DX=squared_distances(X);DY=squared_distances(Y)
    cross=np.sqrt(DY[s[:,:,None],t[:,None,:]]);B=(DX[s[:,:,None],s[:,None,:]]+DX[t[:,:,None],t[:,None,:]])/2
    return cross,B

def bounds(cross,B):
    out={}
    for a in FACTORS:
        e=metric_eval(cross,B,a,0.);q=e['min_lower']
        # For any eps>=0, (d-2eps)_+^2 >= d^2-4eps*d.
        # A positive min q yields a conservative error bound without repeated searches.
        lo=max(0.,q/(4*float(cross.max())+GUARD))
        out[str(a)]=dict(min_lower=q,min_upper=e['min_upper'],relative_lower=lo,weights=e['weights'].tolist(),nonpositive_witness=dict(cell=e['upper_cell'],weights=e['upper_weights'].tolist()))
    return out

def allpair_upper(X,Y,V):
    Q=np.linalg.qr(V,mode='reduced')[0];Z=X@Q;DY=squared_distances(Y);DX=squared_distances(X);DZ=squared_distances(Z);i,j=np.triu_indices(len(X),1)
    if np.any(DX[i,j]<=0):raise ValueError('duplicate actual endpoint')
    full=float(np.max(np.sqrt(DY[i,j]/DX[i,j])));z=DZ[i,j];g=DY[i,j]
    hi=None if np.any((z<=0)&(g>0)) else float(np.max(np.sqrt(np.divide(g,z,out=np.zeros_like(g),where=z>0)))+GUARD)
    return full,hi,Z

def reconstruct_mesh(h,D,r,net,cfg):
    X=[];Y=[];hashes=[];H=helmert(16);c=np.asarray(r['center_coefficients']);M=np.asarray(r['mode_coefficient_directions']).T;n=r['distance']
    if len(r['tokens'])!=16 or len(r['panel'])!=len(net['vertices'])//2:raise ValueError('bad historical panel')
    for i,p in enumerate(r['panel']):
        w=net['vertices'][2*i];coef=np.asarray(p['coefficients']);expected=np.array([c+n/2*(M@w),c-n/2*(M@w)])
        if p['pair']!=i or not np.allclose(coef,expected,rtol=0,atol=1e-12) or not np.allclose(p['vector'],w,rtol=0,atol=1e-14):raise ValueError('historical coefficient mismatch')
        st=np.array([(h+a@D).astype(np.float32).astype(float) for a in coef]);hh=[state_hash(x) for x in st]
        if hh!=p['state_hashes'] or p['repeat_error']!=0 or not 0<=p['code_upper']<=cfg['code_tol'] or len(p['ref_bounds'])!=2 or not all(0<=a<=cfg['code_tol']/2 for a in p['ref_bounds']):raise ValueError('historical endpoint verification')
        hashes.extend(hh);X.extend(st);Y.extend(np.asarray(p['logits'])@H.T)
    if len(set(hashes))!=len(hashes):raise ValueError('historical duplicate')
    X=np.asarray(X);Y=np.asarray(Y);A,B=matrices(X,Y,net['simplices'],r['radius'],r['intrinsic'])
    if not np.allclose(A,r['A'],rtol=0,atol=1e-8) or not np.allclose(B,r['B'],rtol=0,atol=1e-8):raise ValueError('historical distance mismatch')
    return X,Y,hashes

def analyze_anchor(lm,enc,s,r,metric,cfg,wmax,bmax,net,budget):
    if r['status']!='ok':return dict(index=r['index'],status=r['status'])
    verify_record(r,metric,net['simplices']);h,D=load_anchor(lm,s,cfg['replay_tol']);c=np.asarray(r['center_coefficients']);M=np.asarray(r['mode_coefficient_directions']).T;V=D.T@M;rad=r['radius'];L0=r['intrinsic'];center=(h+c@D).astype(np.float32).astype(float);cost=np.linalg.norm(D,axis=1);cap=s['panel']['cap'];cfg=dict(cfg,cap=cap)
    if state_hash(center)!=r['center_hash'] or not np.allclose(V.T@V,np.eye(4),rtol=0,atol=1e-8):raise ValueError('historical center or lift')
    ref=encode_state(enc,center,wmax,bmax);_,B=enc.affine(h,D)
    if compare_code(ref,ref,cfg) is None or np.max(abs(B[ref[2]]@M),initial=0)>1e-8:raise ValueError('historical SAE nullspace')
    X,Y,hashes=reconstruct_mesh(h,D,r,net,cfg);H=helmert(16);tok=r['tokens'];t=s['text']
    for x,p in zip(X[:2],r['panel'][0]['logits']):
        if not np.array_equal(fixed_logits(lm,t,tok,x),p):raise ValueError('historical logit replay mismatch')
    X=(X-center)/rad;origin=Y.mean(0);Y=(Y-origin)/(rad*L0)
    arms={}
    for policy in ('adaptive','geometric'):
        seen=set(hashes)
        def measure_pair(v):
            x,why=prepare(enc,h,D,c,M@v,2*rad,ref,cfg,cost,cap,wmax,bmax)
            if x is None:return None,why
            st=x['states'];hh=[state_hash(a) for a in st]
            if len(set(hh))!=2 or any(k in seen for k in hh):return None,'duplicate_endpoint'
            a=np.array([fixed_logits(lm,t,tok,z) for z in st]);b=np.array([fixed_logits(lm,t,tok,z) for z in st[::-1]])[::-1]
            if not np.array_equal(a,b):raise RuntimeError('new endpoint replay not exact')
            seen.update(hh);rec=dict({k:v for k,v in x.items() if k!='states'},vector=v.tolist(),state_hashes=hh,logits=a.tolist(),repeat_error=0.)
            return ((st-center)/rad,(a@H.T-origin)/(rad*L0),rec),'ok'
        W,XX,YY,cells,history,records,trace=refine(net['vertices'],X,Y,net['simplices'],measure_pair,policy,budget)
        cross,B=cross_all(XX,YY,cells);b=bounds(cross,B);full,hi,Z=allpair_upper(XX,YY,V)
        arms[policy]=dict(new_pairs=len(records),attempts=len(history),history=history,records=records,trace=trace,cells=[list(s) for s in cells],B=B.tolist(),bounds=b,intrinsic_ratio=full,rank4_upper_ratio=hi,projected_coordinates=Z.tolist())
        print(' anchor',r['index'],policy,'pairs',len(records),'factor3',b['3.0']['relative_lower'],'rank4 upper',hi,flush=True)
    return dict(index=r['index'],status='ok',radius=rad,intrinsic=L0,arms=arms)

def run(a):
    q=source(a.qwen_source);src=source(a.source);cfg=resolved_settings(q,a.qwen_source,a.discovery);d=source(a.mesh);v54=source(a.metric);m=d['settings'];v=v54['settings'];net=mesh()
    if m['protocol']!='v53-simplicial-width' or m['family']!=a.family or m['source_sha256']!=sha(a.source) or m['qwen_source_sha256']!=sha(a.qwen_source) or m['dim']!=4 or m['grid']!=4 or m['q']!=cfg['q'] or m['code_tol']!=cfg['code_tol'] or d['simplices']!=net['simplices'].tolist() or d['integer_vertices']!=[list(x) for x in net['integer_vertices']]:raise ValueError('mesh provenance')
    if v['protocol']!='v54-metric-simplex-certificate' or v['mesh_sha256']!=sha(a.mesh) or v['family']!=a.family:raise ValueError('metric provenance')
    if sorted(r['index'] for r in d['anchors'])!=list(INDICES) or sorted(r['index'] for r in v54['anchors'])!=list(INDICES):raise ValueError('missing anchors')
    if a.family=='qwen':
        if sha(a.source)!=sha(a.qwen_source):raise ValueError('Qwen source mismatch')
        scfg=cfg;saecfg=Path(a.sae)/'config.json'
    else:
        scfg=src['settings'];saecfg=Path(a.sae)/HOOK/'cfg.json'
        if scfg.get('task')!='ioi' or scfg.get('source_sha256')!=sha(a.qwen_source) or scfg.get('native_k')!=32 or scfg.get('dtype')!='fp32':raise ValueError('wrong Llama source')
    for k in ('seed','layer','rho','q','code_tol','replay_tol','donors','cap_factor'):
        if scfg.get(k)!=cfg.get(k):raise ValueError('protocol mismatch '+k)
    if sha(Path(a.model)/'config.json')!=scfg['model_config_sha256'] or sha(saecfg)!=scfg['sae_config_sha256']:raise ValueError('model/SAE config mismatch')
    settings=dict(protocol='v55-adaptive-simplicial-width',seed=SEED,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),mesh_sha256=sha(a.mesh),metric_sha256=sha(a.metric),model=a.model,sae=a.sae,device=a.device,threads=a.threads,budget=a.budget,target=TARGET,factors=list(FACTORS),torch=str(torch.__version__))
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer'])
    if a.family=='llama':
        enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
        if enc.checkpoint_sha!=scfg['sae_sha256']:raise ValueError('Llama SAE hash mismatch')
    else:
        lm=LM(la);enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    maps=[{r['index']:r for r in d['anchors']} for d in (src,d,v54)];done={r['index'] for r in data['anchors']}
    for idx in (INDICES[:a.anchors] if a.anchors else INDICES):
        if idx in done:continue
        start=lm.calls;rec=analyze_anchor(lm,enc,*(m[idx] for m in maps),cfg,wmax,bmax,net,a.budget);rec.update(forwards=lm.calls-start);data['anchors'].append(rec);data['complete']=len(data['anchors'])==len(INDICES);atomic(out,data);print('anchor',idx,rec['status'],flush=True)
    data['peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None;atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['llama','qwen'])
    for k in ('source','qwen-source','mesh','metric','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--discovery');p.add_argument('--threads',type=int,default=8);p.add_argument('--budget',type=int,default=BUDGET);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=4 or a.budget<1 or a.threads<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
