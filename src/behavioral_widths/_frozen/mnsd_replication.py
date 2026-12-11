"""Held-out name-disjoint Qwen SAE replication; matched-cell decision LP audit.
Uses only local checkpoints and previous discovery JSON for name exclusion.
"""
import argparse, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import linprog
from mnsd_models_v251 import LM, Encoder, atomic, text, NAMES, PLACES, ITEMS, TEMPLATES
from mnsd_topk import solve, support
from mnsd_cell_search import cells, random_centers
from mnsd_verify_fibers import identify, code_check, clearance

METHODS=('anchor_gap','local_gap','local_decision')

def decision_lp(z,B,S,g,b,rho,cost,cap,clear=1e-5,max_rounds=128):
    """max t s.t. b+g*x>=t, b+g*y<=-t, shared code, common support.
    Linearized model only. H bounds t at some optimum; numerical dual bound.
    """
    z=np.asarray(z,float);B=np.asarray(B,float);S=np.asarray(S,int);g=np.asarray(g,float);cost=np.asarray(cost,float); n=len(g)
    A=B[S]; _,s,v=np.linalg.svd(A,full_matrices=False); A=v[s>max(1e-12,1e-11*s[0])] if len(s) else np.empty((0,n))
    E=np.c_[A,-A,np.zeros(len(A))]; outside=np.setdiff1d(np.arange(len(z)),S)
    H=abs(b)+rho*np.max(np.abs(g))+1.; O=np.zeros(n); I=np.ones(n)
    M=[np.r_[I,O,0],np.r_[O,I,0],np.r_[cost,O,0],np.r_[O,cost,0],np.r_[-g,O,1],np.r_[O,g,1]]; rhs=[rho,rho,cap,cap,b,-b]
    c=np.r_[O,O,1.]; cuts=set(); calls=0
    for it in range(max_rounds+1):
        R=np.asarray(M); u=np.asarray(rhs); scale=np.maximum(1,np.maximum(np.abs(R).max(1),np.abs(u))); r=None
        for meth,pre in [('highs',True),('highs-ds',False),('highs-ipm',False)]:
            calls+=1
            try:r=linprog(-c,A_ub=R/scale[:,None],b_ub=u/scale,A_eq=E if len(E) else None,b_eq=np.zeros(len(E)) if len(E) else None,bounds=[(0,None)]*(2*n)+[(-H,H)],method=meth,options={'presolve':pre})
            except (ValueError,RuntimeError):continue
            if r.success:break
        if r is None or not r.success:return dict(status='solver_unresolved',calls=calls,cuts=len(cuts),message=str(getattr(r,'message','exception')))
        x,y=r.x[:n],r.x[n:2*n]; t=float(r.x[-1]); mult=np.maximum(0.,-r.ineqlin.marginals/scale); lam=-r.eqlin.marginals if len(E) else np.empty(0); res=c-R.T@mult-E.T@lam
        upper=float(u@mult+rho*(max(0.,res[:n].max())+max(0.,res[n:2*n].max()))+H*abs(res[-1]))
        bad=[]
        for side,q in enumerate((x,y)):
            if not len(outside):continue
            zz=z+B@q; i=int(S[np.argmin(zz[S])]);j=int(outside[np.argmax(zz[outside])]);
            if zz[j]-zz[i]+clear>1e-8*max(1.,abs(zz[i]),abs(zz[j])):bad.append((side,i,j))
        err=float(np.max(np.abs(B[S]@(x-y)),initial=0))
        if not bad and np.max(R@r.x-u)<=1e-6 and min(x.min(),y.min())>=-1e-8 and err<=1e-6*max(1.,np.max(np.abs(z[S]),initial=0)):
            return dict(status='optimal_numerical',x=x.tolist(),y=y.tolist(),linear_primal=t,linear_upper=upper,linear_duality_gap=upper-t,cuts=len(cuts),calls=calls,score_error=err)
        new=[p for p in bad if p not in cuts]
        if not new or it==max_rounds:break
        for side,i,j in new:
            cuts.add((side,i,j));row=B[j]-B[i];M.append(np.r_[row,O,0] if side==0 else np.r_[O,row,0]);rhs.append(z[i]-z[j]-clear)
    return dict(status='cut_limit_or_residual',calls=calls,cuts=len(cuts))

def heldout_names(src):
    used=set()
    for r in src['anchors']:
        e=identify(r['text']); used.update(e[:2])
        for p in r.get('panels',{}).values():
            for d in p.get('donors',[]):used.update(identify(d['text'])[:2])
    return sorted(set(NAMES)-used),sorted(used)

def specs_for(lm,names,a):
    # No name used in discovery is reused. Same template families by design.
    rng=np.random.default_rng(np.random.SeedSequence([a.seed,2801])); out=[]
    pairs=[(x,y) for i,x in enumerate(names) for y in names[i+1:]];rng.shuffle(pairs)
    for aa,bb in pairs:
        if rng.integers(2):aa,bb=bb,aa
        e=(aa,bb,int(rng.integers(len(TEMPLATES))),int(rng.integers(2)));p=str(rng.choice(PLACES));i=str(rng.choice(ITEMS));t=text(e,p,i); ab=[lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]
        if None in ab or ab[0]==ab[1]:continue
        out.append((e,p,i,t,ab))
        if len(out)==a.anchors:return out
    raise ValueError('not enough unique held-out single-token name pairs')

def donors_for(lm,e,p,i,t,ab,h,a,rng):
    candidates=[(pp,ii) for pp in PLACES for ii in ITEMS if (pp,ii)!=(p,i)];rng.shuffle(candidates); groups=[[],[]]; D=[[],[]]; base_len=len(lm.ids(t))
    for pp,ii in candidates:
        for c in (0,1):
            if len(D[c])>=a.donors//2:continue
            ee=(e[0],e[1],e[2],e[3] if c==0 else 1-e[3]);q=text(ee,pp,ii)
            if len(lm.ids(q))!=base_len or [lm.continuation(q,e[e[3]]),lm.continuation(q,e[1-e[3]])]!=ab:continue
            hh,m,_,_=lm.run(q,ab)
            if (m>0 if c==0 else m<0):D[c].append(hh.astype(float)-h);groups[c].append({'text':q,'margin':m,'role_contrast':bool(c)})
        if all(len(v)>=a.donors//2 for v in D):break
    return np.asarray(D[0]+D[1]),groups[0]+groups[1],[len(v) for v in D]

def is_budget(x,y,h1,h2,h,cost,rho,cap):
    return bool(min(x.min(),y.min())>=-1e-7 and max(x.sum(),y.sum())<=rho+1e-7 and max(cost@x,cost@y)<=cap+1e-6*max(1.,cap) and max(np.linalg.norm(h1-h),np.linalg.norm(h2-h))<=cap+1e-5*max(1.,cap))

def replay(lm,enc,t,ab,h,D,cost,rho,cap,sol,center,S,a,wmax,bmax):
    if 'x' not in sol:return []
    out=[]
    for scale in a.scales:
        x=center+scale*(np.asarray(sol['x'])-center);y=center+scale*(np.asarray(sol['y'])-center)
        h1,m1,_,_=lm.run(t,ab,h+x@D);h2,m2,_,_=lm.run(t,ab,h+y@D);h1=h1.astype(float);h2=h2.astype(float)
        info,_=code_check(enc,h1,h2,[a.q],wmax,bmax);dist=float(np.linalg.norm(h1-h2));eps=info['code_l2_upper'];bud=is_budget(x,y,h1,h2,h,cost,rho,cap)
        same=bool(set(support(enc.encode(h1),enc.k))==set(S) and set(support(enc.encode(h2),enc.k))==set(S)); valid=bool(bud and dist>1e-5 and same and info['robust_support'] and eps is not None and eps<=a.code_tol and info['quantized_equal'][str(a.q)])
        out.append(dict(x=x.tolist(),y=y.tolist(),scale=scale,margins=[m1,m2],gap=abs(m1-m2),clearance=clearance([m1,m2]),valid=valid,activation_distance=dist,budget_ok=bud,same_cell=same,state_hashes=[state_hash(h1),state_hash(h2)],**info))
    return out

def state_hash(h):
    return hashlib.sha256(np.ascontiguousarray(h,dtype=np.float32).tobytes()).hexdigest()

def select(rows):
    good=[r for r in rows if r['valid']];return max(good,key=lambda r:(r['clearance'],r['gap'])) if good else None

def confirm(lm,enc,t,ab,h,D,w,a,wmax,bmax):
    if w is None:return None
    x,y=np.asarray(w['x']),np.asarray(w['y']);h1,m1,_,_=lm.run(t,ab,h+x@D);h2,m2,_,_=lm.run(t,ab,h+y@D);h1=h1.astype(float);h2=h2.astype(float)
    info,dec=code_check(enc,h1,h2,[a.q],wmax,bmax); err=max(abs(m1-w['margins'][0]),abs(m2-w['margins'][1]));eps=info['code_l2_upper'];same_states=w['state_hashes']==[state_hash(h1),state_hash(h2)];valid=bool(w['valid'] and same_states and err<=a.replay_tol and info['robust_support'] and eps is not None and eps<=a.code_tol and info['quantized_equal'][str(a.q)])
    mid=(h1+h2)/2; residual=h1-h2-dec; splits={}
    for name,d in [('decoded',dec),('residual',residual)]:
        _,ma,_,_=lm.run(t,ab,mid+d/2);_,mb,_,_=lm.run(t,ab,mid-d/2);splits[name]={'gap':abs(ma-mb),'clearance':clearance([ma,mb])}
    return dict(w,confirmed=valid,same_replayed_states=same_states,repeat_error=err,confirmed_margins=[m1,m2],confirmed_gap=abs(m1-m2),confirmed_clearance=clearance([m1,m2]),confirmed_code_upper=eps,splits=splits,decoder_error_lower=abs(m1-m2)/2 if valid else None)

def panel(lm,enc,t,ab,h,f,g,D,a,rng,wmax,bmax):
    z,B=enc.affine(h,D);cost=np.linalg.norm(D,axis=1);rho=a.rho;cap=rho*a.cap_factor*float(np.median(cost));obj=D@g.astype(float);S0=support(z,enc.k)
    free=solve(z,B,S0,[],obj,rho,cost,cap,lock=False,max_rounds=a.max_rounds)
    free_m=None
    if 'x' in free:free_m=[lm.run(t,ab,h+np.asarray(free[k])@D)[1] for k in ('x','y')]
    # Shared sampled centers, fixed deterministic ranking by anchor residual upper.
    pool=cells(z,B,random_centers(cost,rho,cap,a.centers,rng),enc.k,obj,rho)
    results={m:[] for m in METHODS}; counts={m:0 for m in METHODS}; records=[]
    for cell in pool[:a.cells]:
        v=cell['center'];S=np.asarray(cell['S']); hh,fc,grad,_=lm.run(t,ab,h+v@D,True); grad=grad.astype(float);gc=D@grad; actual=hh.astype(float)
        # Expansion about the actual FP32 replayed center.
        b=float(fc+grad@(h-actual));clear=min(1e-5,.1*cell['center_gap'])
        if not np.isfinite(gc).all():continue
        sols={'anchor_gap':solve(z,B,S,S,obj,rho,cost,cap,max_rounds=a.max_rounds,clearance=clear),'local_gap':solve(z,B,S,S,gc,rho,cost,cap,max_rounds=a.max_rounds,clearance=clear),'local_decision':decision_lp(z,B,S,gc,b,rho,cost,cap,clear,a.max_rounds)}
        rec={'support':S.tolist(),'center':v.tolist(),'center_margin':fc,'center_rounding_l2':float(np.linalg.norm(actual-(h+v@D))),'screen_upper':cell['screen_upper'],'solvers':{}}
        for name,sol in sols.items():
            counts[name]+=sol['calls'];rr=replay(lm,enc,t,ab,h,D,cost,rho,cap,sol,v,S,a,wmax,bmax);results[name].extend(rr);rec['solvers'][name]=dict(sol,replays=rr)
        records.append(rec)
    best={m:confirm(lm,enc,t,ab,h,D,select(results[m]),a,wmax,bmax) for m in METHODS}
    return dict(cap=cap,donor_rank=int(np.linalg.matrix_rank(D)),free_margins=free_m,free_clearance=clearance(free_m) if free_m else None,unique_cells=len(pool),tested_cells=len(records),lp_calls=counts,cells=records,best=best)

def run(a):
    src=json.loads(Path(a.discovery).read_text());
    if not src.get('complete'):raise ValueError('incomplete discovery run')
    names,excluded=heldout_names(src); torch.manual_seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for path,k in [(a.model,'model_config_sha256'),(a.sae,'sae_config_sha256')]:
        if hashlib.sha256((Path(path)/'config.json').read_bytes()).hexdigest()!=src['settings'][k]:raise ValueError('discovery config mismatch')
    if a.layer!=src['settings']['layer']:raise ValueError('discovery layer mismatch')
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=a.layer));enc=Encoder(a.sae,a.layer,a.device)
    # Chunked max avoids a second full 2-GiB SAE encoder tensor.
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item());specs=specs_for(lm,names,a)
    settings={k:v for k,v in vars(a).items() if k not in ('output','resume')};settings.update(discovery_sha256=hashlib.sha256(Path(a.discovery).read_bytes()).hexdigest(),torch=torch.__version__,excluded_names=excluded,heldout_names=names)
    output=Path(a.output);data={'settings':settings,'anchors':[]};start=time.time()
    if output.exists():
        if not a.resume:raise FileExistsError('output exists; use --resume')
        data=json.loads(output.read_text());
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
    for idx,(e,p,i,t,ab) in enumerate(specs):
        if idx<len(data['anchors']):continue
        before=(lm.calls,lm.grads);h,f,_,_=lm.run(t,ab);h=h.astype(float);r={'index':idx,'text':t,'names':list(e[:2]),'tokens':ab,'clean_margin':f,'status':'clean_wrong' if f<=0 else 'ok'}
        if f>0:
            hh,ff,g,_=lm.run(t,ab,h,True)
            if not np.array_equal(hh,h) or abs(ff-f)>a.replay_tol or not np.isfinite(g).all():raise RuntimeError('no-op check failed')
            D,ds,counts=donors_for(lm,e,p,i,t,ab,h,a,np.random.default_rng(np.random.SeedSequence([a.seed,2802,idx])));r['donors']=ds;r['donor_counts']=counts
            if min(counts)<a.donors//2:r['status']='insufficient_donors'
            else:r['panel']=panel(lm,enc,t,ab,h,f,g,D,a,np.random.default_rng(np.random.SeedSequence([a.seed,2803,idx])),wmax,bmax)
        r['forwards']=lm.calls-before[0];r['gradients']=lm.grads-before[1];data['anchors'].append(r);atomic(output,data);print('anchor',idx+1,'/',a.anchors,r['status'],flush=True)
    data['complete']=True;data['session_seconds']=time.time()-start;data['peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None;atomic(output,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--discovery',required=True);p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--layer',type=int,default=23);p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=67);p.add_argument('--anchors',type=int,default=24);p.add_argument('--donors',type=int,default=128);p.add_argument('--centers',type=int,default=17);p.add_argument('--cells',type=int,default=4);p.add_argument('--rho',type=float,default=1.);p.add_argument('--cap-factor',type=float,default=1.);p.add_argument('--scales',type=float,nargs='+',default=[1.,.5]);p.add_argument('--q',type=float,default=1e-4);p.add_argument('--code-tol',type=float,default=1e-5);p.add_argument('--tau',type=float,default=.1);p.add_argument('--replay-tol',type=float,default=1e-4);p.add_argument('--max-rounds',type=int,default=128);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.donors<4 or a.donors%2 or min(a.centers,a.cells,a.anchors)<1 or not 0<a.rho<=1 or min(a.q,a.code_tol,a.tau,a.cap_factor)<=0 or any(not 0<s<=1 for s in a.scales):p.error('invalid budget')
    run(a)
if __name__=='__main__':main()
