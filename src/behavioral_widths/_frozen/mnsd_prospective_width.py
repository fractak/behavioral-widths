"""v62: frozen prospective nested-width confirmation, seed 67.
No historical endpoint selection; fixed prompt manifest and no replacement.
"""
import argparse,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
from mnsd_models_v251 import LM,Encoder,atomic,text
from mnsd_llama import LlamaLM,EleutherEncoder,HOOK
from mnsd_replication import donors_for,state_hash
from mnsd_arithmetic import prompt,digit_tokens
from mnsd_verify_fibers import robust_support
from mnsd_crossmodel_width import centroid,max_distance,encode_state,compare_code,prepare,measure,FRACTIONS
from mnsd_cover_width import intrinsic,DOSES,ball_geometry,reachable,vector_jacobian
from mnsd_sparse_highdim_width import plan,compact_plan,certificate,panel_rows,merge,topology
from mnsd_adaptive_width import cross_all,allpair_upper
from mnsd_highdim_reconstruction import physical_arrays
from mnsd_reconstruction_width import cross_leak,stream_sha
from mnsd_metric_certificate import direct_matrix,check_lower,GUARD
from mnsd_simplicial_width import squared_distances

PROTOCOL='v62-prospective-nested-width'
CFG=dict(seed=67,layer=23,rho=1.,q=1e-4,code_tol=1e-5,replay_tol=1e-4,donors=128,cap_factor=1.)
ALPHAS=(1.5,1.75,2.)
BETAS=(0.,100.,500.,1000.)
CAPS={4:256,5:768}
# Literal, ordered prompt manifest, selected before any v62 model measurement.
SPECS=[dict(index=0,task='ioi',entity=['Alec','Mabel',0,1],place='library',item='ticket'),dict(index=1,task='ioi',entity=['Hugo','Nina',2,0],place='hotel',item='letter'),dict(index=2,task='subtraction',num=1207,answer=3,competitor=4),dict(index=3,task='subtraction',num=1846,answer=7,competitor=6)]
for s in SPECS:
    s['text']=text(s['entity'],s['place'],s['item']) if s['task']=='ioi' else prompt(s['num'],s['answer'])

def historical_hits(root):
    """Audit prior run JSONs for exact prompt strings, including donor text.
    This does not establish absence from model training or unavailable runs.
    """
    paths=sorted(Path(root).glob('**/*.json')); hits=[]; scanned=0
    for p in paths:
        raw=p.read_text()
        # Skip v62 checkpoints, but do not silently skip invalid historical files.
        try:d=json.loads(raw)
        except ValueError:raise ValueError('invalid historical JSON: '+str(p))
        if not isinstance(d,dict):continue
        if d.get('settings',{}).get('protocol')==PROTOCOL:continue
        scanned+=1
        def visit(x):
            if isinstance(x,dict):
                for k,v in x.items():
                    if k=='text' and isinstance(v,str):
                        for s in SPECS:
                            if v==s['text']:hits.append([s['index'],str(p)])
                    elif isinstance(v,(list,dict)):visit(v)
            elif isinstance(x,list):
                for v in x:
                    if isinstance(v,(list,dict)):visit(v)
        # Fast skip for exact ASCII strings in normal JSON serialization.
        if any(s['text'] in raw for s in SPECS):visit(d)
    if not scanned:raise ValueError('no historical JSONs audited')
    return sorted({tuple(h) for h in hits}),scanned

def subtraction_donors(lm,s,ab,h):
    rng=np.random.default_rng(np.random.SeedSequence([67,6202,s['index']]))
    nums=rng.permutation(np.arange(2000,10000))[:512];groups=[[],[]];states=[[],[]];attempts=[0,0];skip=Counter();n=len(lm.ids(s['text']))
    for num in nums:
        for side,d in enumerate((s['answer'],s['competitor'])):
            if len(groups[side])==64:continue
            attempts[side]+=1;t=prompt(int(num),d);tok=digit_tokens(lm,t)
            if tok is None or len(lm.ids(t))!=n or [tok[s['answer']-1],tok[s['competitor']-1]]!=ab:skip['tokenization']+=1;continue
            hh,m,_,top=lm.run(t,ab)
            if top!=ab[side] or (m<=0 if side==0 else m>=0):skip['clean_wrong']+=1;continue
            groups[side].append(dict(text=t,margin=m,role_contrast=bool(side),top_token=top));states[side].append(hh.astype(float)-h)
        if all(len(g)==64 for g in groups):break
    return np.asarray(states[0]+states[1]),groups[0]+groups[1],[len(g) for g in groups],dict(attempts=attempts,skip=dict(skip))

def preflight(enc,h,D,c,M,W,n0,ref,cfg,cost,cap,wmax,bmax,fractions):
    attempts=[]
    for f in fractions:
        n=n0*f;good=[];seen=set();why='ok'
        if n<=1e-5:break
        for w in W[::2]:
            x,why=prepare(enc,h,D,c,M@w,n,ref,cfg,cost,cap,wmax,bmax)
            if x is None:break
            hs=[state_hash(t) for t in x['states']]
            if len(set(hs))!=2 or any(t in seen for t in hs):why='duplicate_endpoint';break
            seen.update(hs);good.append(x)
        attempts.append(dict(fraction=f,distance=n,accepted=len(good),reason=why))
        if len(good)==len(W)//2:return good,n,attempts
    return None,None,attempts

def measured(lm,t,tok,J,pairs,W,tol):
    X=[];rows=[]
    for i,x in enumerate(pairs):
        m,_=measure(lm,t,tok,x,J,tol)
        if m['repeat_error']!=0:raise ValueError('nonidentical endpoint replay')
        m.update(pair=i,vector=W[2*i].tolist());rows.append(m);X.extend(x['states'])
        if (i+1)%100==0:print(' measured',i+1,'/',len(pairs),flush=True)
    Y,hh=panel_rows(rows);return np.asarray(X),Y,hh,rows

def gain_sweep(cross,B,leak,bounds,r,L0,hi):
    out={};den=4*float(cross.max())+GUARD
    for a in ALPHAS:
        C0=direct_matrix(cross,B,a,0.);w=np.asarray(bounds[str(a)]['weights']);q0=check_lower(C0,w)
        if abs(max(0.,float(q0.min())/den)-bounds[str(a)]['relative_lower'])>1e-8:raise ValueError('zero gain mismatch')
        arm={}
        for b in BETAS:
            C=direct_matrix(np.maximum(cross-b*leak,0.),B,a,0.)
            q=np.maximum(check_lower(C,w),q0-np.max(C0-C,axis=(1,2))-GUARD*np.maximum(1.,np.max(abs(C0),axis=(1,2))))
            lo=max(0.,float(q.min())/den);arm[str(b)]=dict(relative_lower=lo,raw_lower=lo*r*L0,exact=bool(lo>0 and hi is not None and hi<=a))
        out[str(a)]=arm
    return out

def build_panel(lm,enc,h,D,c,center,ref,M,V,sv,L0,nref,cfg,wmax,bmax,t,tok,J,dim,family,caps=CAPS):
    net=plan(sv[:dim]/L0,caps[dim]);W=net['vertices'];cost=np.linalg.norm(D,axis=1);z,B=enc.affine(h,D);cap=cfg['cap'];ball=ball_geometry(c,M,z,B,ref[2],cost,cfg['rho'],cap)
    rad=ball['radius'];n0=min(nref,1.8*rad) if rad is not None else nref
    pairs,n,attempts=preflight(enc,h,D,c,M,W,n0,ref,cfg,cost,cap,wmax,bmax,DOSES)
    rec=dict(status='no_complete_mesh',plan=compact_plan(net),attempts=attempts,ball=ball,dimension=dim)
    if pairs is None:return rec,None
    X,Y,hh,rows=measured(lm,t,tok,J,pairs,W,cfg['replay_tol']);r=n/2;Xn=(X-center)/r;Yn=(Y-Y.mean(0))/(r*L0)
    cross,BB=cross_all(Xn,Yn,net['cells']);b=certificate(cross,BB,ALPHAS);full,hi,Z=allpair_upper(Xn,Yn,V)
    S=np.sort(ref[2]);ii=torch.as_tensor(S.copy(),device=enc.W.device);WE=enc.W[ii].detach().cpu().double().numpy();DE=(enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy())
    ph=physical_arrays(X,center,WE,DE,ref,S,rows);leak,_,_=cross_leak(np.asarray(ph['active_delta']),np.asarray(ph['active_error']),DE,net['cells'],r)
    rec.update(status='ok',radius=r,intrinsic=L0,panel=rows,B=BB.tolist(),bounds=b,rank_upper=hi,intrinsic_ratio=full,projected_coordinates=Z.tolist(),physical=ph,decoder_columns=DE.tolist(),max_leak=float(leak.max()),gain=gain_sweep(cross,BB,leak,b,r,L0,hi))
    return rec,(X,Y,hh)

def nested_result(old,new,upper):
    out={}
    for a in ALPHAS:
        out[str(a)]={}
        for b in BETAS:
            o=old['gain'][str(a)][str(b)]['exact'];v=new['gain'][str(a)][str(b)]['relative_lower']>0 and upper is not None and upper<=a
            out[str(a)][str(b)]=dict(old_exact4=o,union_exact5=v,strict_increase=bool(o and v))
    return out

def analyze_hull(lm,enc,s,ab,h,D,cfg,wmax,bmax,family,caps=CAPS):
    t=s['text'];cost=np.linalg.norm(D,axis=1);cap=cfg['rho']*cfg['cap_factor']*float(np.median(cost));cfg=dict(cfg,cap=cap);c=centroid(cost,cfg['rho'],cap);center=(h+c@D).astype(np.float32).astype(float);ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    rec=dict(status='center_code_uncertain',cap=cap,center_coefficients=c.tolist(),center_hash=state_hash(center),center_support=S.tolist())
    if compare_code(ref,ref,cfg) is None:return rec
    z,B=enc.affine(h,D);P=reachable(D,B[S],c);Q=D.T@P;rec['reachable_rank']=Q.shape[1]
    if Q.shape[1]<15 or not np.array_equal(np.sort(S),np.sort(robust_support(z+B@c,enc.k,0.)[0])):rec['status']='insufficient_fiber_or_support';return rec
    if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),rtol=0,atol=1e-8) or np.max(abs(B[S]@P),initial=0)>1e-8:raise ValueError('fiber geometry')
    hh,_,tok,vals,J=vector_jacobian(lm,t,ab,center)
    if not np.array_equal(hh,center):raise ValueError('center replay')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if sv[4]<=max(1e-12,1e-10*sv[0]):rec.update(status='insufficient_behavioral_rank',spectrum=sv.tolist());return rec
    M=P@Vt.T;V=D.T@M
    if not np.allclose(V.T@V,np.eye(15),rtol=0,atol=1e-8):raise ValueError('mode geometry')
    rec.update(tokens=tok,center_logits=vals.tolist(),spectrum=sv.tolist(),mode_coefficient_directions=M.T.tolist())
    # v50 reference protocol: first geometry/code-valid common axis dose.
    pairs,n,att=preflight(enc,h,D,c,M,np.array([v for i in range(15) for v in (np.eye(15)[i],-np.eye(15)[i])]),max_distance(c,M,cost,cfg['rho'],cap),ref,cfg,cost,cap,wmax,bmax,FRACTIONS)
    rec['reference_attempts']=att
    if pairs is None:rec['status']='no_reference_panel';return rec
    W=np.array([v for i in range(15) for v in (np.eye(15)[i],-np.eye(15)[i])]);X,Y,_,rows=measured(lm,t,tok,J,pairs,W,cfg['replay_tol']);L0=intrinsic(X,Y)
    rec.update(reference=rows,reference_distance=n,L0=L0,reference_X=X.tolist())
    if not L0>0:rec['status']='zero_reference_sensitivity';return rec
    arms={};panels={}
    for dim in (4,5):
        a,x=build_panel(lm,enc,h,D,c,center,ref,M[:,:dim],V[:,:dim],sv,L0,n,cfg,wmax,bmax,t,tok,J,dim,family,caps);arms[str(dim)]=a;panels[dim]=x
    rec['panels']=arms
    if any(x is None for x in panels.values()):rec['status']='incomplete_nested_mesh';return rec
    X4,Y4,H4=panels[4];X5,Y5,H5=panels[5];XX,YY,HH=merge(X5,Y5,H5,X4,Y4,H4);r=arms['5']['radius'];full,hi,Z=allpair_upper((XX-center)/r,(YY-YY.mean(0))/(r*L0),V[:,:5]);rec.update(status='ok',union=dict(endpoints=len(HH),overlap=len(H4)+len(H5)-len(HH),hashes=HH,projected_coordinates=Z.tolist(),upper=hi,intrinsic_ratio=full),nested=nested_result(arms['4'],arms['5'],hi));return rec

def analyze(lm,enc,s,wmax,bmax,family):
    r=dict(s,status='tokenization');t=s['text']
    if s['task']=='ioi':
        e=s['entity'];ab=[lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]
    else:
        tok=digit_tokens(lm,t);ab=[tok[s['answer']-1],tok[s['competitor']-1]] if tok is not None else [None,None]
    if None in ab or ab[0]==ab[1]:return r
    h,f,_,top=lm.run(t,ab);h=h.astype(float);r.update(candidate_tokens=ab,clean_margin=f,clean_top=top,status='clean_wrong')
    if f<=0 or (s['task']=='subtraction' and top!=ab[0]):return r
    hh,ff,_,_=lm.run(t,ab,h)
    if not np.array_equal(hh,h) or abs(ff-f)>CFG['replay_tol']:raise ValueError('clean no-op mismatch')
    if s['task']=='ioi':
        D,ds,counts=donors_for(lm,s['entity'],s['place'],s['item'],t,ab,h,SimpleNamespace(**CFG),np.random.default_rng(np.random.SeedSequence([67,6201,s['index']])));extra={}
    else:D,ds,counts,extra=subtraction_donors(lm,s,ab,h)
    r.update(status='insufficient_donors',donors=ds,donor_counts=counts,donor_diagnostics=extra)
    if counts!=[64,64]:return r
    r.update(analyze_hull(lm,enc,s,ab,h,D,CFG,wmax,bmax,family));return r

def run(a):
    hits,scanned=historical_hits(a.history_dir);print('historical JSONs audited',scanned,'exact prompt collisions',hits,flush=True)
    if hits:raise ValueError('prospective manifest overlaps historical prompts; retain this failure, do not replace')
    sp=Path(a.sae)/'layer23.sae.pt'
    # Llama encoder records the actual file hash itself; do not guess checkpoint filename.
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=23)
    if a.family=='llama':enc=EleutherEncoder(a.sae,a.threads);wmax,bmax=enc.error_parameters();weight=enc.checkpoint_sha;lm=LlamaLM(la)
    else:enc=Encoder(a.sae,23,a.device);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max());weight=stream_sha(sp);lm=LM(la)
    settings=dict(protocol=PROTOCOL,**CFG,family=a.family,manifest=SPECS,alphas=list(ALPHAS),betas=list(BETAS),caps={str(k):v for k,v in CAPS.items()},primary=[2.,500.],harder=[2.,1000.],model=a.model,sae=a.sae,device=a.device,threads=a.threads,torch=str(torch.__version__),sae_weight_sha256=weight,model_config_sha256=stream_sha(Path(a.model)/'config.json'),runner_sha256=stream_sha(Path(__file__)))
    out=Path(a.output);data=dict(settings=settings,anchors=[],complete=False,historical_jsons_audited=scanned)
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());n=len(data['anchors'])
        if data['settings']!=settings or [r['index'] for r in data['anchors']]!=list(range(n)) or bool(data['complete'])!=(n==len(SPECS)):raise ValueError('resume checkpoint mismatch')
    for s in SPECS[:a.anchors] if a.anchors else SPECS:
        if s['index']<len(data['anchors']):continue
        before=lm.calls,lm.grads;r=analyze(lm,enc,s,wmax,bmax,a.family);r.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(r);data['complete']=len(data['anchors'])==len(SPECS);atomic(out,data);print('anchor',s['index'],s['task'],r['status'],r.get('nested',{}).get('2.0'),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['llama','qwen'],required=True)
    for k in ('model','sae','output'):p.add_argument('--'+k,required=True)
    p.add_argument('--history-dir',default='runs');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<=a.anchors<=len(SPECS) or a.threads<1:p.error('invalid settings')
    run(a)
if __name__=='__main__':main()
