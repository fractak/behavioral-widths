"""v52: finite spherical covering obstruction for every nonexpansive rank-2 encoder.
Uses verified finite endpoints, not a model Hessian/continuous behavior certificate.
"""
import argparse, math, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mnsd_crossmodel_width import (source,resolved_settings,sha,torch,LM,Encoder,LlamaLM,EleutherEncoder,HOOK,atomic,
    load_anchor,encode_state,compare_code,reachable,vector_jacobian,state_hash,prepare,measure,ball_geometry,upper,distances)
from mnsd_relative_width import reconstruct

SEED=67
INDICES=(0,6,12,18)  # fixed evenly spaced historical prompt indices; no selection on widths
BANDS=10
CHORD=.12
FACTORS=(1.,2.,3.,4.,6.)
DOSES=tuple(2.**-i for i in range(9))
GUARD=1e-9

def sphere_cells(bands=BANDS,target=CHORD):
    """Hemisphere cells; antipodal copies cover S^2. Each center w has
    a conservative analytic Euclidean chord bound for its entire cell.
    No empirical random coverage estimates.
    """
    if bands<1 or not 0<target<2:raise ValueError('invalid net settings')
    step=math.pi/(2*bands);half=step/2;base=2*(1-math.cos(half))
    if target**2<=base:raise ValueError('too few latitude bands')
    cells=[]
    for i in range(bands):
        lo=i*step;hi=(i+1)*step;theta=(lo+hi)/2
        weight=2*math.sin(hi)*math.sin(theta)
        arg=1-(target**2-base)/weight
        n=max(1,math.ceil(math.pi/math.acos(max(-1.,min(1.,arg)))))
        def cover(n):return math.sqrt(base+weight*(1-math.cos(math.pi/n)))
        while cover(n)>target:n+=1
        delta=cover(n)+1e-12
        for j in range(n):
            phi=2*math.pi*(j+.5)/n;w=[math.sin(theta)*math.cos(phi),math.sin(theta)*math.sin(phi),math.cos(theta)]
            cells.append(dict(band=i,sector=j,sectors=n,theta_lo=lo,theta_hi=hi,phi_lo=2*math.pi*j/n,phi_hi=2*math.pi*(j+1)/n,vector=w,chord=delta))
    return cells

def lower_bounds(records,n,L0,opnorm=1.):
    """All cells needed. z <= n ||V|| chord + sum endpoint lift/round errors.
    Worst endpoint error at least min_cell (b-L z)/2, clipped at zero.
    """
    if not records or n<=0 or L0<=0:raise ValueError('invalid cover records')
    bounds={}
    for a in FACTORS:
        L=a*L0;terms=[]
        for m in records:
            b=float(m['output_distance']);z=n*opnorm*m['cell']['chord']+m['endpoint_rounding_sum']
            if not np.isfinite([b,z]).all() or min(b,z)<0:raise ValueError('invalid pair')
            terms.append((b-L*z-GUARD)/2)
        j=int(np.argmin(terms));lo=max(0.,float(terms[j]));bounds[str(a)]=dict(L=L,lower=lo,relative=lo/(n*L0/2),worst_cell=j,unclipped=float(terms[j]))
    return bounds

def intrinsic(X,Y):
    """All pair Lipschitz constant; centered Gram avoids ambient n*n*d array."""
    X=np.asarray(X,float);Y=np.asarray(Y,float);C=X-X.mean(0);G=C@C.T;s=np.diag(G);d2=s[:,None]+s[None,:]-2*G;i,j=np.triu_indices(len(X),1);d=d2[i,j]
    if np.any(d<=0):raise ValueError('duplicate or unresolved input pair')
    return float(np.max(np.linalg.norm(Y[i]-Y[j],axis=1)/np.sqrt(d)))

def analyze_anchor(lm,enc,r,v,prev,cfg,wmax,bmax,cells):
    rec=dict(index=r['index'],status='historical_panel_unavailable',expected_cells=len(cells),attempts=[])
    if v['status']!='ok' or prev['status']!='ok':return rec
    h,D=load_anchor(lm,r,cfg['replay_tol']);cost=np.linalg.norm(D,axis=1);cap=float(r['panel']['cap']);cfg=dict(cfg,cap=cap);c=np.asarray(v['center_coefficients'],float);ideal=h+c@D;center=ideal.astype(np.float32).astype(float)
    if state_hash(center)!=v['center_hash']:raise RuntimeError('historical center hash mismatch')
    ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    if set(S)!=set(v['center_support']) or compare_code(ref,ref,cfg) is None:raise RuntimeError('historical center certificate mismatch')
    X0,Y0,oldhashes=reconstruct(v,h,D,cfg,enc,ref,wmax,bmax)
    L0=intrinsic(X0,Y0)
    if abs(L0-prev['fit']['intrinsic'])>1e-8:raise RuntimeError('historical intrinsic mismatch')
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P
    if Q.shape[1]!=v['reachable_rank'] or not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0) or np.max(abs(B[S]@P),initial=0)>1e-8:raise RuntimeError('historical reachable space mismatch')
    hh,margin,tok,vals,J=vector_jacobian(lm,r['text'],r['tokens'],center)
    if not np.array_equal(hh,center) or tok!=v['tokens'] or np.max(abs(vals-np.asarray(v['center_logits'])))>cfg['replay_tol']:raise RuntimeError('historical center replay mismatch')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if not np.allclose(sv,v['spectrum'],atol=1e-5,rtol=1e-4):raise RuntimeError('historical spectrum mismatch')
    M=P@Vt[:3].T;V=D.T@M;op=float(np.linalg.norm(V,2));ortho=float(np.linalg.norm(V.T@V-np.eye(3),2))
    if ortho>1e-8 or np.max(abs(B[S]@M),initial=0)>1e-8:raise RuntimeError('mode check')
    ball=ball_geometry(c,M,z,B,S,cost,cfg['rho'],cap);rec.update(intrinsic=L0,center_hash=v['center_hash'],tokens=tok,spectrum=sv.tolist(),top3_ball=ball,orthogonality_error=ortho,mode_coefficient_directions=M.T.tolist(),operator_norm=op,center_coefficients=c.tolist())
    rad=ball['radius'];n0=min(float(v['distance']),1.8*rad) if rad is not None else float(v['distance'])
    if n0<=1e-5:rec['status']='insufficient_radius';return rec
    # Fixed common radius is needed for the nonlinear Borsuk-Ulam argument.
    # Preflight every cell; select by geometry and code only, before measuring outputs.
    pairs=None
    for frac in DOSES:
        n=n0*frac;good=[];seen=set();why='ok'
        if n<=1e-5:break
        for cell in cells:
            w=np.asarray(cell['vector']);x,why=prepare(enc,h,D,c,M@w,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:break
            hs=[state_hash(t) for t in x['states']]
            if len(set(hs))!=2 or any(t in seen for t in hs):why='duplicate_endpoint';break
            seen.update(hs);good.append(x)
        rec['attempts'].append(dict(fraction=frac,distance=n,accepted=len(good),reason=why))
        if len(good)==len(cells):pairs=good;break
    if pairs is None:rec['status']='no_complete_cover';return rec
    out=[];X=[];Y=[]
    for i,(cell,x) in enumerate(zip(cells,pairs)):
        w=np.asarray(cell['vector']);target=n/2*(V@w);st=x['states']
        error=float(np.linalg.norm(st[0]-(ideal+target))+np.linalg.norm(st[1]-(ideal-target)))
        m,y=measure(lm,r['text'],tok,x,J,cfg['replay_tol']);dy=y[:,0]-y[:,1];m.update(cell=cell,endpoint_rounding_sum=error,output_distance=float(np.linalg.norm(dy)))
        X.extend(st);Y.extend(y.T);out.append(m)
        if (i+1)%50==0:print(' anchor',r['index'],'measured cells',i+1,'/',len(cells),flush=True)
    X=np.array(X);Y=np.array(Y);U=np.linalg.qr(V,mode='reduced')[0]
    # Rank-three sufficiency refers to the cover alone, not the old 15-mode panel.
    hi=upper(X,Y,U)+GUARD;Lnet=intrinsic(X,Y);unionX=np.vstack([X0,X]);unionY=np.vstack([Y0,Y]);unionhashes=list(oldhashes)+[h for m in out for h in m['state_hashes']]
    # Only compute union intrinsic if no repeated states (not needed for lower bound).
    Lu=intrinsic(unionX,unionY) if len(set(unionhashes))==len(unionhashes) else None
    bounds=lower_bounds(out,n,L0,op)
    if hi+1e-7<Lnet:raise RuntimeError('rank3 upper below intrinsic')
    rec.update(status='ok',fraction=frac,distance=n,radius=n/2,verified_cells=len(out),panel=out,rank2_error_bounds=bounds,rank3_cover_upper=float(hi) if np.isfinite(hi) else None,cover_intrinsic=Lnet,union_intrinsic=Lu,historical_endpoint_overlap=len(oldhashes&seen),max_rounding_sum=max(m['endpoint_rounding_sum'] for m in out))
    return rec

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
    for d,protocol in [(old,'v50-crossmodel-finite-width'),(prev,'v51-relative-width')]:
        s=d['settings']
        if s.get('protocol')!=protocol or s.get('family')!=a.family or s.get('source_sha256')!=sha(a.source) or s.get('qwen_source_sha256')!=sha(a.qwen_source) or s.get('q')!=cfg['q'] or s.get('code_tol')!=cfg['code_tol']:raise ValueError('prior protocol mismatch '+protocol)
        if len(d['anchors'])!=24 or {r['index'] for r in d['anchors']}!=set(range(24)):raise ValueError('incomplete history')
    if prev['settings']['previous_sha256']!=sha(a.previous) or prev['settings']['relative_factor']!=4.:raise ValueError('v51 linkage mismatch')
    cells=sphere_cells();settings=dict(protocol='v52-finite-cover-width',seed=67,family=a.family,source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),previous_sha256=sha(a.previous),relative_sha256=sha(a.relative),model=a.model,sae=a.sae,device=a.device,threads=a.threads,indices=list(INDICES),bands=BANDS,chord=CHORD,cells=len(cells),factors=list(FACTORS),q=cfg['q'],code_tol=cfg['code_tol'],torch=str(torch.__version__))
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
    maps=[{r['index']:r for r in d['anchors']} for d in (src,old,prev)];done={r['index'] for r in data['anchors']}
    for idx in (INDICES[:a.anchors] if a.anchors else INDICES):
        if idx in done:continue
        before=lm.calls,lm.grads;rec=analyze_anchor(lm,enc,*(m[idx] for m in maps),cfg,wmax,bmax,cells);rec.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(rec);atomic(out,data);print('anchor',idx,rec['status'],'rank2 bound at 4L0',rec.get('rank2_error_bounds',{}).get('4.0'),flush=True)
    data.update(complete=len(data['anchors'])==len(INDICES),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['llama','qwen'],required=True)
    for k in ('source','qwen-source','previous','relative','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=len(INDICES) or a.threads<1:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
