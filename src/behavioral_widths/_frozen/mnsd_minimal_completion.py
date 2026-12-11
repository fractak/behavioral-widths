"""V43: local multi-output dimension limits, not a global sufficiency certificate."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM,Encoder,atomic
from mnsd_completion_v34_core import source,resolved_settings,sha,CONFIG_KEYS
from mnsd_completion_v34_core import load_anchor
from mnsd_completion_prospective import frozen
from mnsd_replication import state_hash
from mnsd_topk import support
from mnsd_matched_controls import reachable,METHODS,cert

ABS=(.025,.05,.1,.2)
REL=(.1,.25,.5)
PANELS=(2,8,16)

def helmert(n):
    """Orthonormal logit contrasts, first row = (logit_a-logit_b)/sqrt(2)."""
    H=np.zeros((n-1,n))
    for i in range(1,n):
        H[i-1,:i]=1/np.sqrt(i*(i+1));H[i-1,i]=-i/np.sqrt(i*(i+1))
    return H

def select_tokens(logits,ab,n):
    if len(set(ab))!=2 or n>len(logits) or n<2:raise ValueError('bad output panel')
    order=np.argsort(-np.asarray(logits),kind='stable');return list(map(int,ab))+[int(i) for i in order if i not in ab][:n-2]

def remaining(M,E,Q):
    if E is None or not len(E):return np.linalg.svd(M,compute_uv=False)
    A=np.asarray(E)@Q;_,s,V=np.linalg.svd(A,full_matrices=True)
    rank=int(np.sum(s>max(1e-12,1e-10*s[0]))) if len(s) else 0
    return np.linalg.svd(M@V[rank:].T,compute_uv=False)

def analyze(J,Q,extras):
    if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-8,rtol=0):raise ValueError('lift not orthonormal')
    M=J@Q;_,s,V=np.linalg.svd(M,full_matrices=False)
    peak=float(s[0]) if len(s) else 0.;tol=max(1e-12,1e-10*peak)
    rows={}
    for k,E in extras.items():
        v=remaining(M,E,Q);r=len(E) if E is not None else 0
        rows[k]=dict(rank=r,worst=float(v[0]) if len(v) else 0.,oracle=float(s[r]) if r<len(s) else 0.,frobenius=float(np.linalg.norm(v)))
    return dict(singular_values=s.tolist(),numerical_rank=int(sum(s>tol)),rank_tolerance=tol,absolute_min_rank={str(x):int(sum(s>x)) for x in ABS},relative_min_rank={str(x):int(sum(s>x*peak)) for x in REL},augmentations=rows),V

def vector_jacobian(lm,text,ab,center):
    """One hooked forward, 15 sequential VJPs; no parameter grads."""
    ids=torch.tensor([lm.ids(text)],device=lm.device);leaf=torch.tensor(center,device=lm.device,dtype=torch.float32,requires_grad=True);capture={}
    def hook(mod,inp,out):
        h=out[0] if isinstance(out,tuple) else out
        if h.ndim!=3 or h.dtype!=torch.float32:raise RuntimeError('expected FP32 decoder output')
        new=torch.cat([h[:,:-1,:],leaf[None,None,:]],dim=1);capture['h']=new[0,-1].detach().cpu().numpy().copy()
        return (new,)+out[1:] if isinstance(out,tuple) else new
    handle=lm.blocks[lm.layer].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            lm.calls+=1;out=lm.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False);logits=out.logits[0,-1].float();all_logits=logits.detach().cpu().numpy();tokens=select_tokens(all_logits,ab,16)
            vals=logits[tokens];H=torch.tensor(helmert(16),device=lm.device,dtype=vals.dtype);y=H@vals;J=[]
            for i in range(15):
                g=torch.autograd.grad(y[i],leaf,retain_graph=i<14)[0];lm.grads+=1;J.append(g.detach().cpu().numpy().astype(float))
            margin=float((vals[0]-vals[1]).detach());selected=vals.detach().cpu().numpy().astype(float)
    finally:handle.remove()
    J=np.asarray(J)
    if not np.isfinite(J).all() or not np.isfinite(selected).all():raise RuntimeError('nonfinite output/Jacobian')
    return capture['h'],margin,tokens,selected,J

def run(a):
    keys=('source','fitted','prospective','factorial','sensitivity','iterative'); hashes={k+'_sha256':sha(getattr(a,k)) for k in keys};src=source(a.source);cfg=resolved_settings(src,a.source,a.discovery);_,U=frozen(a.fitted,a.source,cfg);prev=source(a.prospective);old=source(a.factorial);sens=source(a.sensitivity);it=source(a.iterative)
    for k in ('source','fitted','prospective','factorial'):
        if sens['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('sensitivity provenance mismatch '+k)
    for k in ('source','fitted','prospective'):
        if it['settings'].get(k+'_sha256')!=hashes[k+'_sha256'] or old['settings'].get(k+'_sha256')!=hashes[k+'_sha256']:raise ValueError('provenance mismatch '+k)
    if sens['settings'].get('protocol')!='v40-frozen-center-projected-gradient' or sens['settings'].get('anchors')!=0 or old['settings'].get('protocol')!='v382-common-center-matched-dose' or it['settings'].get('protocol')!='v41-adaptive-frozen-prefix':raise ValueError('expected full previous protocols')
    for k,p in zip(CONFIG_KEYS,(a.model,a.sae)):
        if sha(Path(p)/'config.json')!=cfg[k]:raise ValueError('checkpoint config mismatch '+k)
    extras=dict(base=None,gradient2=U['gradient'],conditional2=U['conditional'],union4=np.vstack([U[k] for k in METHODS]),gradient6=np.asarray(it['checkpoints']['6']['gradient'],float),iterative6=np.asarray(it['checkpoints']['6']['iterative'],float))
    settings=dict(seed=67,protocol='v43-local-multioutput-svd',**hashes,model=a.model,sae=a.sae,device=a.device,panels=list(PANELS),absolute_thresholds=list(ABS),relative_thresholds=list(REL));out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device);wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    by={r['index']:r for r in prev['anchors']};ss={r['index']:r for r in sens['anchors']};selected=[r for r in old['anchors'] if r['status']=='ok']
    if set(ss)!={r['index'] for r in selected}:raise ValueError('panel mismatch')
    for r in (selected[:a.anchors] if a.anchors else selected):
        idx=r['index']
        if any(x['index']==idx for x in data['anchors']):continue
        start=lm.calls,lm.grads;s=by[idx];h,D=load_anchor(lm,s,cfg['replay_tol']);z,B=enc.affine(h,D);t,ab=s['text'],s['tokens'];co={k:np.asarray(r['methods'][k]['coefficients'],float) for k in METHODS};c=co['gradient'].mean(0)
        if not np.allclose(c,co['conditional'].mean(0),atol=1e-10,rtol=0):raise RuntimeError('saved centers differ')
        for k in METHODS:
            if [state_hash(h+x@D) for x in co[k]]!=r['methods'][k]['state_hashes']:raise RuntimeError('factorial hash mismatch')
        ref=(h+co['gradient'][0]@D).astype(np.float32).astype(float);center=(h+c@D).astype(np.float32).astype(float);S=support(enc.encode(ref),enc.k)
        if state_hash(center)!=ss[idx]['center_hash'] or cert(enc,center,ref,cfg,wmax,bmax) is None:raise RuntimeError('center verification mismatch')
        L=reachable(D,B[S],c);Q=D.T@L
        if Q.shape[1]!=ss[idx]['spectrum']['base']['remaining_rank']:raise RuntimeError('rank mismatch')
        hh,m,tokens,vals,J=vector_jacobian(lm,t,ab,center);hh2,m2,g,_=lm.run(t,ab,center,True)
        if not np.array_equal(hh,center) or not np.array_equal(hh2,center) or max(abs(m-m2),abs(m-ss[idx]['center_margin']))>cfg['replay_tol']:raise RuntimeError('center replay mismatch')
        scalar_error=float(np.linalg.norm((np.sqrt(2)*J[0]-g)@Q));old_norm=ss[idx]['spectrum']['base']['norm'];new_norm=float(np.linalg.norm(g@Q))
        if scalar_error>1e-4 or abs(old_norm-new_norm)>1e-4:raise RuntimeError('scalar gradient cross-check failed')
        rec=dict(index=idx,status='ok',text=t,center_hash=state_hash(center),center_coefficients=c.tolist(),tokens=tokens,token_strings=[lm.tok.decode([i]) for i in tokens],center_logits=vals.tolist(),reachable_rank=Q.shape[1],scalar_crosscheck_error=scalar_error,old_scalar_norm=old_norm,new_scalar_norm=new_norm,active_null_residual=float(np.max(np.abs(B[S]@L),initial=0)),orthogonality_error=float(np.max(np.abs(Q.T@Q-np.eye(Q.shape[1])),initial=0)),panels={})
        for n in PANELS:
            rec['panels'][str(n)],V=analyze(J[:n-1],Q,extras)
            if n==16:rec['mode_coefficient_directions']=(L@V.T).T.tolist()
        rec.update(forwards=lm.calls-start[0],gradients=lm.grads-start[1]);data['anchors'].append(rec);atomic(out,data);print('anchor',idx,'spectrum',np.round(rec['panels']['16']['singular_values'],5),'min ranks',rec['panels']['16']['absolute_min_rank'],flush=True)
    data.update(complete=len(data['anchors'])==len(selected),peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for k in ('source','fitted','prospective','factorial','sensitivity','iterative','model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--discovery');p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.anchors<0:p.error('invalid anchors')
    run(a)
if __name__=='__main__':main()
