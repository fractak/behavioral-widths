"""v61: reconstruction-metric audit of nested v56/v59 finite domains.
No new endpoint outputs or gradients; donor replay and center SAE check.
Reuse the existing quadratic witnesses, with a conservative perturbation bound.
"""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_completion_v34_core import source,resolved_settings,sha,load_anchor
from mnsd_models_v251 import LM,Encoder,atomic
from mnsd_llama import LlamaLM,EleutherEncoder,HOOK
from mnsd_crossmodel_width import encode_state,compare_code
from mnsd_replication import state_hash,is_budget
from mnsd_sparse_highdim_width import panel_rows,merge,INDICES,SEED
from mnsd_adaptive_width import cross_all,allpair_upper
from mnsd_reconstruction_width import active_delta,cross_leak,stream_sha,reconstruct as reconstruct_old
from mnsd_metric_certificate import direct_matrix,check_lower,GUARD
from summarize_sparse_highdim_width import verify as verify59

PROTOCOL='v61-nested-reconstruction-width'
ALPHAS=(1.25,1.5,1.75,2.)
BETAS=(0.,1.,10.,100.,250.,500.,1000.,2000.,10000.)

def finite(a):
    a=np.asarray(a,float)
    if not np.isfinite(a).all():raise ValueError('nonfinite input')
    return a

def geometry(r,old=False):
    if old:
        b=r['base'];a=r['arms']['surrogate'];rows=b['panel']+a['records'];cells=a['cells'];B=a['B'];bounds=a['bounds'];upper=a['rank4_upper_ratio'];rad=b['radius'];L0=b['intrinsic']
    else:
        rows=r['panel'];cells=r['plan']['cells'];B=r['B'];bounds=r['bounds'];upper=r['rank5_upper_ratio'];rad=r['radius'];L0=r['intrinsic']
    Y,hh=panel_rows(rows);s=np.asarray(cells,int);B=finite(B);Y=(Y-Y.mean(0))/(rad*L0)
    if not(rad>0 and L0>0) or B.shape!=(len(s),s.shape[1],s.shape[1]) or s.min()<0 or s.max()>=len(Y):raise ValueError('bad geometry')
    cross=np.linalg.norm(Y[s[:,:,None]]-Y[(s^1)[:,None,:]],axis=-1)
    return rows,s,B,bounds,upper,rad,L0,cross

def physical_arrays(X,center,W,D,ref,S,rows):
    z,e=active_delta(X,center,W)
    refs=finite([b for p in rows for b in p['ref_bounds']])
    if len(refs)!=len(X) or np.any(np.linalg.norm(z,axis=1)-np.linalg.norm(e,axis=1)>refs+1e-12):raise ValueError('active difference contradicts prior envelope')
    if np.any(ref[0][S]+z-e-ref[1]<=0):raise ValueError('active positivity')
    return dict(active_delta=z.tolist(),active_error=e.tolist())

def sweep(r,physical,D,old=False):
    rows,s,B,bounds,upper,rad,L0,cross=geometry(r,old)
    z,e=finite(physical['active_delta']),finite(physical['active_error']);D=finite(D)
    if len(z)!=2*len(rows):raise ValueError('wrong endpoint count')
    leak,nom,pad=cross_leak(z,e,D,s,rad)
    scale=2.**np.linspace(-8,8,z.shape[1]).round()
    rs,_,_=cross_leak(z*scale,e*scale,D/scale,s,rad)
    err=float(np.max(abs(rs-leak)))
    if err>1e-10:raise ValueError('rescaling mismatch')
    # Fixed-code saved witnesses are feasible for every corrected matrix.
    # Also retain q0 - max entrywise reduction: a conservative monotone bound.
    # No global minimizer or critical threshold is asserted.
    out={};den=4*float(cross.max())+GUARD
    for alpha in ((2.,) if old else ALPHAS):
        prior=bounds[str(alpha)];w=finite(prior['weights']);C0=direct_matrix(cross,B,alpha,0.);q0=check_lower(C0,w)
        old_lower=max(0.,float(q0.min())/den)
        if abs(old_lower-prior['relative_lower'])>1e-8:raise ValueError('zero gain historical mismatch')
        records={}
        for beta in BETAS:
            C=direct_matrix(np.maximum(cross-beta*leak,0.),B,alpha,0.)
            q1=check_lower(C,w)
            # Extra guard on the entrywise subtraction.
            loss=np.max(C0-C,axis=(1,2));q2=q0-loss-GUARD*np.maximum(1.,np.max(abs(C0),axis=(1,2)))
            q=np.maximum(q1,q2);lo=max(0.,float(q.min())/den)
            records[str(beta)]=dict(relative_lower=lo,raw_lower=lo*rad*L0,min_lower=float(q.min()),nonpositive_cells=int(np.sum(q<=0)),exact=bool(lo>0 and upper is not None and upper<=alpha))
        out[str(alpha)]=records
    return dict(factors=out,max_leak_over_radius=float(leak.max()),median_leak_over_radius=float(np.median(leak)),max_arithmetic_pad=pad,rescaling_error=err)

def reconstruct_new(h,D,r,cfg):
    c=finite(r['center_coefficients']);M=finite(r['mode_coefficient_directions']).T;center=(h+c@D).astype(np.float32).astype(float);rad=r['radius'];L0=r['intrinsic']
    if state_hash(center)!=r['center_hash']:raise ValueError('center hash')
    rows,s,B,*_=geometry(r);cost=np.linalg.norm(D,axis=1);X=[]
    for p in rows:
        coef=finite(p['coefficients']);w=finite(p['vector']);ex=np.array([c+rad*(M@w),c-rad*(M@w)])
        if not np.allclose(coef,ex,rtol=0,atol=1e-12):raise ValueError('coefficient mismatch')
        st=np.array([(h+a@D).astype(np.float32).astype(float) for a in coef]);hh=[state_hash(a) for a in st]
        if hh!=p['state_hashes'] or not is_budget(*coef,*st,h,cost,cfg['rho'],cfg['cap']):raise ValueError('endpoint hash/budget')
        X.extend(st)
    X=np.asarray(X);Y,hh=panel_rows(rows);V=D.T@M
    if not np.allclose(V.T@V,np.eye(5),rtol=0,atol=1e-8):raise ValueError('lift orthogonality')
    Xn=(X-center)/rad;Yn=(Y-Y.mean(0))/(rad*L0);_,Bnew=cross_all(Xn,Yn,s)
    err=float(np.max(abs(B-Bnew)))
    if err>1e-8:raise ValueError('ambient B mismatch')
    full,hi,Z=allpair_upper(Xn,Yn,V)
    if not np.allclose(Z,r['projected_coordinates'],rtol=0,atol=1e-8) or abs(full-r['intrinsic_ratio'])>1e-7 or hi is None or abs(hi-r['rank5_upper_ratio'])>1e-7:raise ValueError('projection replay mismatch')
    return X,Y,hh,center,V,err

def audit(lm,enc,src,v50,r,old,cfg,wmax,bmax,family):
    h,D=load_anchor(lm,src,cfg['replay_tol']);cfg=dict(cfg,cap=src['panel']['cap']);X,Y,hh,center,V,err=reconstruct_new(h,D,r,cfg)
    if r['center_hash']!=v50['center_hash'] or r['tokens']!=v50['tokens']:raise ValueError('v50 linkage')
    ref=encode_state(enc,center,wmax,bmax);S=np.sort(ref[2])
    if not np.array_equal(S,np.sort(v50['center_support'])) or compare_code(ref,ref,cfg) is None:raise ValueError('center support')
    ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy();dec=(enc.Wd[ii].T if family=='llama' else enc.Wd[:,ii]).detach().cpu().double().numpy()
    p=physical_arrays(X,center,W,dec,ref,S,r['panel']);rec=dict(center_hash=r['center_hash'],support=S.tolist(),decoder_columns=dec.tolist(),new=p,ambient_B_error=err,old=None,union_upper=None)
    if old['status']=='ok':
        b=old['base'];a=old['arms']['surrogate'];XO,co,eo=reconstruct_old(h,D,b,a,cfg);YO,HO=panel_rows(b['panel']+a['records'])
        if not np.array_equal(co,center) or b['tokens']!=r['tokens'] or abs(b['intrinsic']-r['intrinsic'])>1e-8:raise ValueError('old/new center mismatch')
        XX,YY,HH=merge(X,Y,hh,XO,YO,HO);rad,L0=r['radius'],r['intrinsic'];fu,hu,Z=allpair_upper((XX-center)/rad,(YY-YY.mean(0))/(rad*L0),V);u=r['union']
        if HH!=u['hashes'] or not np.allclose(Z,u['projected_coordinates'],atol=1e-8,rtol=0) or hu is None or abs(hu-u['rank5_upper_ratio'])>1e-7 or abs(fu-u['intrinsic_ratio'])>1e-7:raise ValueError('union replay mismatch')
        rec.update(old=physical_arrays(XO,center,W,dec,ref,S,b['panel']+a['records']),old_ambient_B_error=eo,union_upper=hu)
    return rec

def calculate(r,old,p):
    D=p['decoder_columns'];S=p['support']
    if p['center_hash']!=r['center_hash'] or len(S)!=len(set(S)) or len(S)!=np.asarray(D).shape[1] or any(i<0 for i in S):raise ValueError('physical metadata')
    new=sweep(r,p['new'],D);prior=sweep(old,p['old'],D,True) if p['old'] is not None else None
    if (prior is not None)!=(old['status']=='ok'):raise ValueError('old status mismatch')
    nested={}
    for beta in BETAS:
        b=str(beta);v=new['factors']['2.0'][b];q=prior['factors']['2.0'][b] if prior is not None else None;u=p['union_upper']
        if prior is not None and (u is None or abs(u-r['union']['rank5_upper_ratio'])>1e-7):raise ValueError('union upper mismatch')
        nested[b]=dict(old_exact4=bool(q and q['exact']),union_exact5=bool(v['relative_lower']>0 and u is not None and u<=2.),strict_increase=bool(q and q['exact'] and v['relative_lower']>0 and u is not None and u<=2.))
    return dict(new=new,old=prior,nested=nested)

def load_inputs(mesh,refinement):
    d=source(mesh);o=source(refinement)
    if not d['complete'] or not o['complete'] or d['settings']['refinement_sha256']!=sha(refinement):raise ValueError('historical linkage')
    verify59(d,o);return d,o

def run(a):
    d,o=load_inputs(a.mesh,a.refinement);s=d['settings'];family=s['family'];src=source(a.source);q=source(a.qwen_source);cfg=resolved_settings(q,a.qwen_source,a.discovery);v50=source(a.previous)
    for key,path in [('source_sha256',a.source),('qwen_source_sha256',a.qwen_source),('previous_sha256',a.previous)]:
        if s[key]!=sha(path) or o['settings'][key]!=sha(path):raise ValueError('source linkage '+key)
    scfg=cfg if family=='qwen' else src['settings'];saecfg=Path(a.sae)/('config.json' if family=='qwen' else HOOK+'/cfg.json')
    for k in ('seed','layer','rho','q','code_tol','replay_tol','donors','cap_factor'):
        if scfg.get(k)!=cfg.get(k):raise ValueError('protocol mismatch '+k)
    if sha(Path(a.model)/'config.json')!=scfg['model_config_sha256'] or sha(saecfg)!=scfg['sae_config_sha256']:raise ValueError('checkpoint config mismatch')
    wp=Path(a.sae)/(f"layer{cfg['layer']}.sae.pt" if family=='qwen' else HOOK+'/sae.safetensors');ws=stream_sha(wp)
    if ws!=s['sae_weight_sha256'] or family=='llama' and ws!=scfg['sae_sha256']:raise ValueError('SAE weight mismatch')
    settings=dict(protocol=PROTOCOL,seed=SEED,family=family,mesh_sha256=sha(a.mesh),refinement_sha256=sha(a.refinement),source_sha256=sha(a.source),qwen_source_sha256=sha(a.qwen_source),previous_sha256=sha(a.previous),sae_weight_sha256=ws,model=a.model,sae=a.sae,device=a.device,threads=a.threads,torch=str(torch.__version__),alphas=list(ALPHAS),betas=list(BETAS))
    out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        ids=[r['index'] for r in data['anchors']]
        if ids!=[r['index'] for r in d['anchors'][:len(ids)]] or bool(data['complete'])!=(len(ids)==len(d['anchors'])):raise ValueError('resume checkpoint mismatch')
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data['complete']:print('already complete');return
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer'])
    if family=='llama':enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(la)
    else:lm=LM(la);enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max())
    maps=[{r['index']:r for r in t['anchors']} for t in (src,v50,o)];done={r['index'] for r in data['anchors']}
    for r in d['anchors'][:a.anchors] if a.anchors else d['anchors']:
        i=r['index']
        if i in done:continue
        before=lm.calls,lm.grads;row=dict(index=i,status=r['status'])
        if r['status']=='ok':
            sr,v,old=[m[i] for m in maps];p=audit(lm,enc,sr,v,r,old,cfg,wmax,bmax,family);row.update(physical=p,**calculate(r,old,p))
        row['donor_forwards']=lm.calls-before[0];row['gradients']=lm.grads-before[1]
        if row['gradients']!=0:raise ValueError('unexpected gradients')
        data['anchors'].append(row);data['complete']=len(data['anchors'])==len(d['anchors']);atomic(out,data);print('anchor',i,row['status'],row.get('nested'),flush=True)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','qwen-source','previous','mesh','refinement','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=len(INDICES) or a.threads<1:p.error('bad settings')
    run(a)
if __name__=='__main__':main()
