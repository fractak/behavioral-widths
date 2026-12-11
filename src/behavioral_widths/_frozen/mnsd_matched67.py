#!/usr/bin/env python3
"""v67: fixed-mesh matched direction controls, seed 67, retrospective v63 contexts.
No new prompt selection, Jacobians, or outcome-dependent radius/mesh selection.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
import argparse, gc, fcntl, time, ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_batch63 as batch
import mnsd_review64 as ar
import mnsd_physical65 as phys
import mnsd_fullmetric66 as metric
from mnsd_prospective_width import preflight, CFG
from mnsd_crossmodel_width import encode_state, compare_code
from mnsd_matched_controls import reachable
from mnsd_finite_modes import ball_geometry, fixed_logits
from mnsd_sparse_highdim_width import plan, compact_plan
from mnsd_metric_certificate import quad_bounds, helmert
from mnsd_replication import state_hash

PROTOCOL='v67-matched-direction-controls'
INDICES=(0,4,8,12,16,20,24,28)
ARMS=('guided','random','donor_pca')
BUDGET=512
BETAS=(0.,500.,1000.)
EPS=(0.,1e-5,5e-5,1e-4,1e-3,1e-2)
DOSES=tuple(2.**-i for i in range(9))

def require(x,msg):
    if not x:raise ValueError(msg)

def fixed_mesh(budget=BUDGET):
    # Isotropic synthetic geometry, identical for all models, tasks, and arms.
    # Unreachable stop threshold forces exactly the precommitted budget.
    p=plan(np.ones(5),budget,margin=1e6)
    require(len(p['vertices'])==2*budget,'mesh budget');return p

def directions(D,B,S,c,guided,index):
    P=reachable(D,B[S],c);Q=D.T@P
    require(Q.shape[1]>=5 and np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0),'reachable geometry')
    rng=np.random.default_rng(np.random.SeedSequence([67,6701,index]))
    R=np.linalg.qr(rng.normal(size=(Q.shape[1],5)),mode='reduced')[0]
    # Project actual donor deviations onto the reachable fiber, then PCA; this
    # does not use the logits or downstream gradient for choosing directions.
    dc=D-D.mean(0);_,sv,vt=np.linalg.svd(dc@Q,full_matrices=False)
    require(len(sv)>=5 and sv[4]>1e-12,'donor PCA rank')
    arms=dict(guided=guided,random=P@R,donor_pca=P@vt[:5].T)
    for name,M in arms.items():
        V=D.T@M
        require(M.shape==(len(D),5) and np.allclose(V.T@V,np.eye(5),atol=1e-8,rtol=0) and np.max(abs(B[S]@M))<=1e-8,'invalid '+name+' directions')
    return arms

def matched_preflight(enc,h,D,c,ref,arms,mesh,cfg,wmax,bmax):
    cost=np.linalg.norm(D,axis=1);cap=cfg['cap'];z,B=enc.affine(h,D);S=ref[2]
    balls={k:ball_geometry(c,M,z,B,S,cost,cfg['rho'],cap) for k,M in arms.items()}
    radii=[v['radius'] for v in balls.values() if v['radius'] is not None]
    require(len(radii)>0,'unbounded common dose');n0=1.8*min(radii)
    attempts=[]
    for frac in DOSES:
        n=n0*frac
        if n<=1e-5:break
        pairs={};at={}
        # Each arm must pass exactly the same geometry/code dose before any new output.
        for k in ARMS:
            pairs[k],dist,info=preflight(enc,h,D,c,arms[k],mesh['vertices'],n,ref,cfg,cost,cap,wmax,bmax,(1.,))
            at[k]=info
        attempts.append(dict(distance=n,arms=at))
        if all(pairs[k] is not None for k in ARMS):return pairs,n,balls,attempts
    return None,None,balls,attempts

def certificate(X,Y,Z,rad,L0,cells,z,e,DE,rank_upper=True):
    """Integer lower witnesses on physical envelopes. Finite FP32 output targets."""
    Hlo,Hhi=phys.squared_interval(X);B=phys.B_upper(Hhi,cells,rad)
    Araw=metric.behavior_lower(Y);Rraw=metric.reconstruction_upper(z,e,DE)
    a,d,u,scale=metric.normalized(Araw,Rraw,Hhi,rad,L0)
    cells=np.asarray(cells,int);i,j=cells[:,:,None],(cells^1)[:,None,:]
    A,D=a[i,j],d[i,j]
    # A high bound for cross-output norms, used only to convert q to a raw lower bound.
    _,ahi=ar.posdiv(ar.behavior(Y,i,j),(ar.down(rad*L0),ar.up(rad*L0)))
    den=ar.up(4*ahi.max());projection=phys.projection_check(Hlo,Y,Z,rad,L0) if rank_upper else None
    gains={};weights={}
    for beta in BETAS:
        C=ar.matrix_int(A,D,B,2.,beta,0.)
        _,_,w,_,_=quad_bounds(C.astype(float)/ar.S)
        q=ar.lower(C,w);qmin=int(q.min())
        raw=max(0.,float(ar.down(ar.down(ar.down(qmin/ar.S)/den)*scale))) if den>0 else 0.
        direct={}
        for eps in EPS:
            Ce=ar.matrix_int(A,D,B,2.,beta,float(ar.up(eps/scale)))
            qe=np.maximum(ar.lower(Ce,w),q-np.max(C-Ce,axis=(1,2)))
            direct[str(eps)]=bool(qe.min()>0)
        # k=0 requires ||y_i-y_j||<=K d_S +2 eps. Lower bound, not necessarily tight.
        k0=max(0.,float(ar.down(ar.down(Araw-ar.up(ar.up(beta*L0)*Rraw)).max()/2)))
        gains[str(beta)]=dict(q_int=qmin,raw_lower=raw,rank4_excluded=bool(qmin>0),exact5=bool(qmin>0 and projection and projection['pass_all']),direct=direct,k0_pair_lower=k0)
        weights[str(beta)]=w.tolist()
    ambient=ar.up(np.sqrt(Hhi));ratio=np.divide(Araw,ar.up(ambient*L0),out=np.zeros_like(Araw),where=ambient>0)
    return dict(gains=gains,projection=projection,diameter_lower=float(Araw.max()),intrinsic_ratio_lower=float(np.maximum(0,ar.down(ratio)).max()),B_max=float(B.max()),max_reconstruction_distance_upper=float(Rraw.max())),weights,B

def measure_arm(lm,r,enc,pairs,M,h,D,center,mesh,n,wmax,bmax,cfg,family):
    X=[];Y=[];rows=[];before=lm.calls
    for i,p in enumerate(pairs):
        xs=p['states'];ys=np.array([fixed_logits(lm,r['text'],r['tokens'],x) for x in xs]);ys2=np.array([fixed_logits(lm,r['text'],r['tokens'],x) for x in xs[::-1]])[::-1]
        require(np.array_equal(ys,ys2),'endpoint logit replay mismatch')
        X.extend(xs);Y.extend(ys);rows.append(dict({k:v for k,v in p.items() if k!='states'},state_hashes=[state_hash(x) for x in xs],logits=ys.tolist(),repeat_error=0.))
        if (i+1)%128==0:print('  measured',i+1,'/',len(pairs),flush=True)
    X=np.asarray(X);Y=np.asarray(Y);rad=n/2;Z=((X-center)/rad)@(D.T@M)
    S=np.sort(r['center_support']);ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy()
    DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy()
    z,e=phys.affine_enclosure(X,center,W)
    out,weights,B_upper=certificate(X,Y,Z,rad,r['L0'],mesh['cells'],z,e,DE)
    ab=[r['tokens'].index(a) for a in r['candidate_tokens']];m=Y[:,ab[0]]-Y[:,ab[1]]
    paired=m.reshape(-1,2);reversal=(paired.min(1)<=-.1)&(paired.max(1)>=.1)
    out.update(status='ok',pairs=len(pairs),radius=rad,forwards=lm.calls-before,max_margin_gap=float(np.ptp(m)),max_antipodal_margin_gap=float(np.max(abs(paired[:,0]-paired[:,1]))),robust_pair_reversals=int(reversal.sum()),max_code_upper=max(p['code_upper'] for p in pairs),actual_dose_min=min(p['distance'] for p in pairs),actual_dose_max=max(p['distance'] for p in pairs))
    raw=dict(panel=rows,weights=weights,active_delta=z.tolist(),active_error=e.tolist(),decoder_columns=DE.tolist(),projected_coordinates=Z.tolist(),B_upper=B_upper.tolist(),summary=out)
    return out,raw

def analyze(lm,enc,r,h,D,cfg,wmax,bmax,family,mesh,save_plan,save_arm):
    c=np.asarray(r['center_coefficients']);center=(h+c@D).astype(np.float32).astype(float);require(state_hash(center)==r['center_hash'],'center mismatch')
    cfg=dict(cfg,cap=r['cap']);ref=encode_state(enc,center,wmax,bmax);require(set(ref[2])==set(r['center_support']) and compare_code(ref,ref,cfg) is not None,'center code mismatch')
    z,B=enc.affine(h,D);M=np.asarray(r['mode_coefficient_directions']).T[:,:5];arms=directions(D,B,ref[2],c,M,r['index'])
    pairs,n,balls,attempts=matched_preflight(enc,h,D,c,ref,arms,mesh,cfg,wmax,bmax)
    result=dict(status='no_common_dose' if pairs is None else 'ok',index=r['index'],task=r['task'],L0=r['L0'],historical_radius=r['panels']['5']['radius'],common_radius=None if n is None else n/2,balls=balls,attempts=attempts)
    save_plan(dict(**result,center_hash=r['center_hash'],coefficient_directions={k:v.tolist() for k,v in arms.items()},mesh_sha256=batch.digest(compact_plan(mesh))))
    if pairs is None:return result
    result['arms']={}
    for k in ARMS:
        print(' arm',k,'common radius',n/2,flush=True);t=time.time();out,raw=measure_arm(lm,r,enc,pairs[k],arms[k],h,D,center,mesh,n,wmax,bmax,cfg,family);out['seconds']=time.time()-t;save_arm(k,raw);result['arms'][k]=out
        print(' ',k,'primary',out['gains']['500.0'],'margin gap',out['max_margin_gap'],flush=True)
    return result

def counts(rows):
    out={}
    for fam in ('llama','qwen','all'):
        for task in ('ioi','subtraction','all'):
            a=[v for k,v in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or task==v['task'])];b=[v for v in a if v['status']=='ok']
            out[f'{fam}/{task}']=dict(observed=len(a),matched=len(b),arms={k:dict(primary_excludes4=sum(v['arms'][k]['gains']['500.0']['rank4_excluded'] for v in b),primary_exact5=sum(v['arms'][k]['gains']['500.0']['exact5'] for v in b),primary_eps001=sum(v['arms'][k]['gains']['500.0']['direct']['0.001'] for v in b),median_diameter=None if not b else float(np.median([v['arms'][k]['diameter_lower'] for v in b])),median_k0_lower=None if not b else float(np.median([v['arms'][k]['gains']['500.0']['k0_pair_lower'] for v in b])),robust_reversal_contexts=sum(v['arms'][k]['robust_pair_reversals']>0 for v in b)) for k in ARMS})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--physical',default='runs/v65_logits_67');p.add_argument('--output-dir',default='runs/v67_controls_67');p.add_argument('--limit',type=int,default=0);p.add_argument('--family',choices=batch.FAMILIES);a=p.parse_args();require(a.limit>=0,'invalid limit')
    root=Path(a.root);physdir=Path(a.physical);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    m=batch.load(root/'manifest.json');batch.validate_manifest(m);v=batch.load(physdir/'summary.json');require(v['settings']['manifest_sha256']==m['manifest_sha256'] and v['settings']['replay_logits'] and len(v['rows'])==64,'need complete v65 replay');require(batch.code_hashes()==m['code_hashes'],'original source mismatch')
    mesh=fixed_mesh();cfg=dict(protocol=PROTOCOL,manifest_sha256=m['manifest_sha256'],physical_sha256=metric.sha(physdir/'summary.json'),script_sha256=metric.sha(__file__),helper_hashes={Path(x.__file__).name:metric.sha(x.__file__) for x in (ar,phys,metric)},indices=list(INDICES),arms=list(ARMS),budget=BUDGET,mesh_sha256=batch.digest(compact_plan(mesh)),alpha=2.,beta=list(BETAS),eps=list(EPS),seed=67,scope='retrospective matched direction controls on v63-eligible contexts; donor PCA projected into reachable fiber; fixed common geometry/code dose')
    dest=out/'summary.json';n=0
    with (out/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);data=batch.load(dest) if dest.exists() else dict(settings=cfg,rows={});require(data['settings']==cfg,'resume settings changed')
        batch.atomic(out/'mesh.json',compact_plan(mesh))
        for key,row in data['rows'].items():
            for name,sha in row['files'].items():require(metric.sha(out/key/name)==sha,'checkpoint file mismatch')
        for fam in batch.FAMILIES:
            if a.family and fam!=a.family:continue
            todo=[s for s in m['specs'] if s['index'] in INDICES and f'{fam}/{s["index"]:03d}' not in data['rows']]
            if not todo:continue
            ident=m['identities'][fam];mo,sa=ident['model'],ident['sae'];require(batch.identity(mo,sa,fam)==ident,'model/SAE fingerprint mismatch')
            import scipy,transformers
            require(m['versions']==dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__),'software mismatch')
            torch.manual_seed(67);torch.set_num_threads(m['threads']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            la=SimpleNamespace(model=mo,device=m['device'],dtype='fp32',layer=23)
            if fam=='llama':enc=phys.EleutherEncoder(sa,m['threads']);wmax,bmax=enc.error_parameters();lm=phys.LlamaLM(la)
            else:enc=phys.Encoder(sa,23,m['device']);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max());lm=phys.LM(la)
            try:
                for s in todo:
                    key=f'{fam}/{s["index"]:03d}';r=batch.read_record(batch.record_path(root,fam,s['index']),m,fam,s);old=v['rows'][key];require(old['record_sha256']==batch.digest(r) and old['status']==r['status'],'source record mismatch');files={};print(key,r['status'],flush=True)
                    def save(name,obj):
                        path=out/key/name;batch.atomic(path,obj);files[name]=metric.sha(path)
                    if r['status']=='ok':
                        require(old['arithmetic_inputs_verified'] and old['endpoint_logit_replay'] and old['max_logit_replay_error']==0,'unverified context');h,D,err=phys.replay_donors(lm,r,m['cfg']['replay_tol']);require(err==0,'donor replay mismatch')
                        row=analyze(lm,enc,r,h,D,m['cfg'],wmax,bmax,fam,mesh,lambda obj:save('plan.json',obj),lambda k,obj:save(k+'.json',obj))
                    else:row=dict(status='source_'+r['status'],index=s['index'],task=s['task'])
                    row.update(record_sha256=old['record_sha256']);save('result.json',row);row['files']=files;data['rows'][key]=row;data['complete']=len(data['rows'])==2*len(INDICES);data['counts']=counts(data['rows']);batch.atomic(dest,data);n+=1;print('progress',len(data['rows']),'/',2*len(INDICES),flush=True)
                    if a.limit and n>=a.limit:return
            finally:del lm,enc;gc.collect();torch.cuda.empty_cache()
        print(data['counts'],flush=True)
if __name__=='__main__':main()
