"""Search common (not necessarily anchor) TopK supports inside a donor hull.
Uses frozen FP32 execution of the stored checkpoint and FP64 SAE/LP arithmetic.
No global nonlinear or global support-space certificate is claimed.
"""
import argparse, time, json, hashlib
from pathlib import Path
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic, text, NAMES, PLACES, ITEMS, TEMPLATES
from mnsd_topk import solve, support


def key(z,k):
    return tuple(sorted(support(z,k).tolist()))


def bound(B,S,g,rho):
    """Dual feasible residual bound: any lambda yields valid support-cell upper."""
    A=B[np.asarray(S,dtype=int)]
    if len(A):
        lam=np.linalg.lstsq(A.T,g,rcond=1e-11)[0]; r=g-A.T@lam
    else:r=g
    return float(rho*(max(0.,r.max())+max(0.,-r.min())))


def cells(z,B,centers,k,g,rho,exclude=()):
    """Deduplicate sampled support cells; retain largest-clearance feasible center."""
    seen={}; excluded=set(exclude)
    for v in centers:
        zz=z+B@v; S=key(zz,k)
        if S in excluded:continue
        ix=np.asarray(S); outside=np.ones(len(z),bool);outside[ix]=False
        gap=float(zz[ix].min()-zz[outside].max()) if outside.any() else 1.
        if gap<0:continue
        if S not in seen or gap>seen[S]['center_gap']:
            seen[S]={'S':S,'center':np.asarray(v),'center_gap':gap}
    for c in seen.values():c['screen_upper']=bound(B,c['S'],g,rho)
    return sorted(seen.values(),key=lambda c:-c['screen_upper'])


def random_centers(cost,rho,cap,n,rng):
    """Mixtures of feasible vertices: respects conservative weighted L2 cap."""
    m=len(cost); V=np.eye(m)*np.minimum(rho,cap/np.maximum(cost,1e-30))[:,None]
    out=[]
    for j in range(n):
        count=int(rng.choice([1,2,3,4,8]));ix=rng.choice(m,min(count,m),replace=False);w=rng.dirichlet(np.ones(len(ix)))
        out.append(w@V[ix])
    return out


def solve_cell(z,B,g,rho,cost,cap,cell,max_rounds):
    S=np.array(cell['S']); clear=min(1e-5,.1*cell['center_gap'])
    r=solve(z,B,S,S,g,rho,cost,cap,max_rounds=max_rounds,clearance=clear)
    # Keep any relaxation upper separate; do not interpret solver failure as zero.
    return dict(r,support=S.tolist(),screen_upper=cell['screen_upper'],center=cell['center'].tolist(),clearance=clear)


def run_panel(lm,enc,t,ab,h,f,g,D,donors,a,rng):
    z,B=enc.affine(h,D); n=len(D); obj=D@g.astype(float); cost=np.linalg.norm(D,axis=1); rho=a.rho; cap=rho*a.cap_factor*float(np.median(cost)); S0=key(z,enc.k); empty=np.array([],int)
    zero=np.zeros(n); base=cells(z,B,[zero],enc.k,obj,rho)[0]
    free=solve(z,B,np.array(S0),empty,obj,rho,cost,cap,lock=False,max_rounds=a.max_rounds)
    if 'x' not in free:return {'status':'free_unresolved','free':free,'donors':donors}
    x,y=np.asarray(free['x']),np.asarray(free['y'])
    # Same number of proposed centers for task-guided and random pools.
    # Path sampling is NOT exhaustive cell enumeration.
    path=[(1-s)*x+s*y for s in np.linspace(0,1,a.centers)]
    rnd=random_centers(cost,rho,cap,a.centers,rng)
    pools={'path':cells(z,B,path,enc.k,obj,rho,[S0]),'random':cells(z,B,rnd,enc.k,obj,rho,[S0])}
    def replay(r,locked):
        if 'x' not in r:return r
        S=np.array(r.get('support',S0)); center=np.asarray(r.get('center',zero)); attempts=[]
        for fac in a.scales:
            xx=center+fac*(np.asarray(r['x'])-center); yy=center+fac*(np.asarray(r['y'])-center)
            hs=[];fs=[];zs=[]
            for v in (xx,yy):
                actual,m,_,_=lm.run(t,ab,h+v@D);hs.append(actual.astype(float));fs.append(m);zs.append(enc.encode(actual))
            s1,s2=[support(v,enc.k) for v in zs]; _,_,err=enc.decoded_diff(zs[0],zs[1],s1,s2)
            rel=float(np.max(np.abs(zs[0][S]-zs[1][S])/np.maximum(1.,np.abs(zs[0][S])),initial=0))
            same=set(s1)==set(s2)==set(S); disp=[float(np.linalg.norm(v-h)) for v in hs]; mass=[float(xx.sum()),float(yy.sum())]
            ok=bool(max(disp)<=cap+1e-5*max(1.,cap) and max(mass)<=rho+1e-7 and min(xx.min(),yy.min())>=-1e-7 and max(cost@xx,cost@yy)<=cap+1e-6*max(1.,cap))
            dist=float(np.linalg.norm(hs[0]-hs[1])); gap=abs(fs[0]-fs[1]); decision=max(min(fs[0],-fs[1]),min(fs[1],-fs[0]))
            valid=ok and (not locked or (same and err<=a.code_tol and rel<=a.coord_tol))
            attempts.append({'scale':fac,'x':xx.tolist(),'y':yy.tolist(),'margins':fs,'gap':gap,'clearance':decision,'valid':valid,'same_support':same,'code_l2':err,'max_coord_rel':rel,'distinct':dist>1e-5,'distance':dist,'displacement':disp,'mass':mass,'ratio':gap/err if err>0 else None,'supports':[s1.tolist(),s2.tolist()]})
        good=[p for p in attempts if p['valid']]; best=max(good,key=lambda p:(p['gap'],p['distance'],p['clearance'])) if good else None
        best_decision=max(good,key=lambda p:p['clearance']) if good else None
        return dict(r,best=best,best_decision=best_decision,replays=attempts)
    res={'free':replay(free,False),'anchor':replay(solve_cell(z,B,obj,rho,cost,cap,base,a.max_rounds),True)}
    # Compare at the SAME number of non-anchor LP calls whenever both pools permit it.
    matched=min(a.cells,len(pools['path']),len(pools['random']))
    for name,pool in pools.items():
        use=pool[:matched]; out=[]
        for c in use:out.append(replay(solve_cell(z,B,obj,rho,cost,cap,c,a.max_rounds),True))
        # Numerical linear upper for union of sampled cells, NOT nonlinear bound.
        # Unsolved cells retain their valid residual upper; even evaluated cells
        # use this bound to avoid trusting ambiguous solver statuses.
        res[name]={'unique_cells':len(pool),'tested':len(use),'sampled_cells':[{'support':list(c['S']),'center':c['center'].tolist(),'screen_upper':c['screen_upper'],'center_gap':c['center_gap']} for c in pool], 'sampled_union_linear_upper':max([base['screen_upper']]+[c['screen_upper'] for c in pool]),'cells':out}
    return {'status':'ok','donors':donors,'rank':int(np.linalg.matrix_rank(D)),'anchor_score_rank':int(np.linalg.matrix_rank(B[np.asarray(S0)])),'median_donor_l2':float(np.median(cost)),'cap':cap,'matched_cells':matched,'results':res}


def run(a):
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    lm=LM(a); enc=Encoder(a.sae,a.layer,a.device); rng=np.random.default_rng(a.seed); specs=[]
    for _ in range(a.anchors*50):
        aa,bb=rng.choice(NAMES,2,replace=False);e=(str(aa),str(bb),int(rng.integers(len(TEMPLATES))),int(rng.integers(2)));p=str(rng.choice(PLACES));i=str(rng.choice(ITEMS));t=text(e,p,i);ab=[lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]
        if None not in ab and ab[0]!=ab[1] and t not in [s[3] for s in specs]:specs.append((e,p,i,t,ab))
        if len(specs)==a.anchors:break
    if len(specs)!=a.anchors:raise RuntimeError('not enough prompt pairs')
    cfg={k:v for k,v in vars(a).items() if k not in ('output','resume')};cfg.update(torch=torch.__version__,hook=lm.path)
    # Record actual local checkpoint identity; hashing entire 9B checkpoint is optional outside this run.
    cfg['sae_config_sha256']=hashlib.sha256((Path(a.sae)/'config.json').read_bytes()).hexdigest();cfg['model_config_sha256']=hashlib.sha256((Path(a.model)/'config.json').read_bytes()).hexdigest()
    output=Path(a.output); data={'settings':cfg,'anchors':[]}
    if output.exists():
        if not a.resume:raise FileExistsError('output exists, use --resume or new name')
        data=json.loads(output.read_text());
        if data['settings']!=cfg:raise ValueError('resume settings mismatch')
    start=time.time()
    for idx,(e,p,i,t,ab) in enumerate(specs):
        if idx<len(data['anchors']):continue
        h,f,_,top=lm.run(t,ab);h=h.astype(float); rec={'index':idx,'text':t,'tokens':ab,'clean_margin':f,'clean_top1':top==ab[0],'status':'ok' if f>0 else 'clean_wrong','panels':{}}
        if f>0:
            actual,fp,g,_=lm.run(t,ab,h,True)
            if not np.array_equal(actual,h) or abs(fp-f)>1e-4 or not np.isfinite(g).all():raise RuntimeError('no-op/gradient failed')
            rec['noop_margin_error']=abs(fp-f); rec['reconstruction_relative_l2']=enc.reconstruction(h)
            # Same candidate order and matched semantics, plus explicit role contrast condition.
            arng=np.random.default_rng(np.random.SeedSequence([a.seed,idx])); candidates=[(pp,ii) for pp in PLACES for ii in ITEMS if (pp,ii)!=(p,i)];arng.shuffle(candidates)
            ds=[]; donors=[]; opposite=[]; od=[]; base_len=len(lm.ids(t))
            for pp,ii in candidates:
                if len(ds)>=a.donors and (a.domain=='same' or len(opposite)>=a.donors//2):break
                for contrast in (False,True):
                    if (not contrast and len(ds)>=a.donors) or (contrast and (a.domain=='same' or len(opposite)>=a.donors//2)):continue
                    ee=(e[0],e[1],e[2],1-e[3]) if contrast else e; q=text(ee,pp,ii)
                    if len(lm.ids(q))!=base_len or [lm.continuation(q,e[e[3]]),lm.continuation(q,e[1-e[3]])]!=ab:continue
                    hd,fd,_,_=lm.run(q,ab)
                    if (fd<0 if contrast else fd>0):
                        (opposite if contrast else ds).append(hd.astype(float)-h);(od if contrast else donors).append({'text':q,'margin':fd,'role_contrast':contrast})
            if len(ds)>=3:
                rec['panels']['same']=run_panel(lm,enc,t,ab,h,f,g,np.asarray(ds),donors,a,np.random.default_rng(np.random.SeedSequence([a.seed,idx,1])))
                if a.domain=='both' and len(opposite)>=3:
                    # Equal requested size, using same-role prefix + role-swapped donors.
                    half=min(len(ds)//2,len(opposite)); mix=ds[:len(ds)-half]+opposite[:half]; md=donors[:len(ds)-half]+od[:half]
                    rec['panels']['contrast']=run_panel(lm,enc,t,ab,h,f,g,np.asarray(mix),md,a,np.random.default_rng(np.random.SeedSequence([a.seed,idx,2])))
            else:rec['status']='insufficient_donors'
        rec['calls_total']=lm.calls;rec['gradients_total']=lm.grads;data['anchors'].append(rec);atomic(output,data);print('anchor',idx+1,'margin',f,'panels',list(rec['panels']),flush=True)
    data['complete']=True;data['peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None;data['session_seconds']=time.time()-start;atomic(output,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--family',default='qwen',choices=['qwen']);p.add_argument('--layer',type=int,default=23);p.add_argument('--device',default='cuda');p.add_argument('--dtype',default='fp32',choices=['fp32']);p.add_argument('--seed',type=int,default=67);p.add_argument('--anchors',type=int,default=4);p.add_argument('--donors',type=int,default=128);p.add_argument('--rho',type=float,default=1.);p.add_argument('--cap-factor',type=float,default=1.);p.add_argument('--domain',choices=['same','both'],default='both');p.add_argument('--centers',type=int,default=17);p.add_argument('--cells',type=int,default=4);p.add_argument('--scales',type=float,nargs='+',default=[1.,.5]);p.add_argument('--code-tol',type=float,default=1e-5);p.add_argument('--coord-tol',type=float,default=1e-6);p.add_argument('--max-rounds',type=int,default=128);p.add_argument('--output',default='runs/qwen26_67.json');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 0<a.rho<=1 or a.cap_factor<=0 or min(a.centers,a.cells,a.anchors,a.donors)<1 or any(not 0<s<=1 for s in a.scales):p.error('invalid budget')
    run(a)
if __name__=='__main__':main()
