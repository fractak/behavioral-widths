#!/usr/bin/env python3
"""v66: full physical-distance packing and spectral baseline audit.
Uses v65 cache, v64 interval helpers; no GPU or model imports.
Numerical baseline witnesses (not exact integer or global rank solver).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse, fcntl, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import mnsd_review64 as ar

BETA=(0.,500.,1000.)
EPS=(0.,1e-5,5e-5,1e-4,1e-3)
RANKS=(1,2,3,4)
SIZES=(2,3,4,5,6,8,10,12,16,24,32,48,64,96,128,192,256,384,512,768,1024)
GRAM=(5,6,8,10,12,16,24,32,48,64,96,128)
GUARD=1e-9
PROTOCOL='v66-full-physical-metric-baselines'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def load(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def atomic(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(p)
def finite(x):return ar.finite(x)
def behavior_lower(Y):
    n=len(Y);A=np.zeros((n,n))
    for i in range(0,n,32):
        a,b=np.broadcast_arrays(np.arange(i,min(i+32,n))[:,None],np.arange(n)[None,:])
        lo,_=ar.behavior(Y,a,b);A[i:i+len(a)]=lo
    A=np.maximum(0,np.minimum(A,A.T));np.fill_diagonal(A,0)
    return A
def reconstruction_upper(z,e,D):
    lo,hi=ar.decode_interval(z,e,D)
    mid=lo+(hi-lo)*.5
    # Enclose each decoded point relative to the chosen floating midpoint.
    err=ar.up(np.maximum(ar.up(mid-lo),ar.up(hi-mid)))
    _,rad=ar.norm((-err,err))
    # Direct physical distances between decoded midpoints, with conservative
    # IEEE binary64 reduction bounds. Triangle inequality adds point errors.
    g=8*(mid.shape[1]+4)*ar.EPS;require(g<.01,'wide reduction')
    d=cdist(mid,mid,'sqeuclidean');require(np.isfinite(d).all(),'decoded distance overflow')
    hi2=ar.up(ar.up(d+16*(mid.shape[1]+4)*ar.TINY)/ar.down(1-g))
    R=ar.up(ar.up(np.sqrt(hi2))+ar.up(rad[:,None]+rad[None,:]))
    R=np.maximum(R,R.T);np.fill_diagonal(R,0.)
    return R
def normalized(A,R,H,rad,L0):
    require(rad>0 and L0>0,'invalid scale')
    scale=(ar.down(rad*L0),ar.up(rad*L0))
    a=np.maximum(0,ar.down(A/scale[1]))
    d=ar.up(R/rad);u=ar.up(H/ar.down(rad*rad))
    for q in (a,d,u):np.fill_diagonal(q,0.)
    return a,d,u,scale[0]
def demand(A,R,beta,eps,scale):
    # Raw epsilon is converted outward; beta=K/L0; alpha=L/L0=2.
    D=np.maximum(0,ar.down(ar.down(A-ar.up(beta*R))-ar.up(2*ar.up(eps/scale))))
    np.fill_diagonal(D,0)
    return D
def orders(D):
    n=len(D);starts=[0,int(np.argmax(D.sum(1))),int(np.argmin(D.sum(1))),int(np.random.default_rng(67).integers(n))]
    for start in dict.fromkeys(starts):
        ix=[start];nearest=D[start].copy();nearest[start]=-1.
        while len(ix)<n:
            j=int(np.argmax(nearest));ix.append(j);nearest=np.minimum(nearest,D[j]);nearest[ix]=-1.
        yield ix
def subsets(D,sizes):
    n=len(D);return [np.array(s,int) for s in sorted({tuple(sorted(o[:m])) for o in orders(D) for m in (*sizes,n) if 2<=m<=n},key=lambda s:(len(s),s))]
def pack(U,D,ids,r,k):
    # All r_i+r_j <= D_ij; shrink radii numerically before checking.
    a=D[np.ix_(ids,ids)];u=U[np.ix_(ids,ids)];i,j=np.triu_indices(len(ids),1)
    if np.any(r[i]+r[j]>a[i,j]) or r.min()<=0:return 0.
    q=r/r.max();vol=q**k;w=vol/vol.sum()
    var=float(w@u@w/2)+GUARD
    num=r.max()**2*k/(k+2)*(vol.sum()**(2/k)-w@(q*q))
    moment=math.sqrt(max(0.,num)/var)
    volume=2*(np.sum(r**k)**(1/k)-r.max())/(np.sqrt(u.max())+GUARD)
    return float(max(0.,max(moment,volume)-GUARD))
def spectral(U,D,ids,ranks):
    u=U[np.ix_(ids,ids)];l=np.maximum(0,ar.down(ar.down(D[np.ix_(ids,ids)]/2)**2))
    require(not np.any(l>u),'rank-free pair contradiction handled separately')
    M=(u+l)*.5;H=(u-l)*.5;G=-.5*(M-M.mean(0)-M.mean(1)[:,None]+M.mean())
    vals=np.linalg.eigvalsh((G+G.T)*.5);p=np.maximum(vals,0.)
    neg=np.sum(np.minimum(vals,0.)**2);radius=.5*np.linalg.norm(H,'fro')
    # Conservative numerical guard, NOT an interval-verified eigenvalue proof.
    return {k:float((np.sqrt(neg+np.sum(p[:-k]**2))-radius-GUARD*max(1.,np.linalg.norm(G,'fro'),radius))/len(ids)) for k in ranks}
def evaluate(U,D,ranks,gramsets):
    l=np.maximum(0,ar.down(ar.down(D/2)**2))
    pairgap=float(np.max(l-U))
    result=dict(pair_incompatible=bool(pairgap>0),pair_gap=pairgap,ranks={str(k):dict(packing_alpha=0.,packing_indices=None,packing_radii=None,spectral_gap=None,spectral_indices=None) for k in ranks})
    if pairgap>0:return result
    ps=subsets(D,SIZES)
    for ids in ps:
        d=D[np.ix_(ids,ids)].copy();np.fill_diagonal(d,np.inf);nn=d.min(1)
        if nn.min()<=0:continue
        for rad in (np.full(len(ids),nn.min()/2),nn/2):
            rad=ar.down(rad*(1-1e-12))
            for k in ranks:
                val=pack(U,D,ids,rad,k);b=result['ranks'][str(k)]
                if val>b['packing_alpha']:
                    b.update(packing_alpha=val,packing_indices=ids.tolist(),packing_radii=rad.tolist())
    for ids in gramsets:
        vals=spectral(U,D,ids,ranks)
        for k,gap in vals.items():
            b=result['ranks'][str(k)]
            if b['spectral_gap'] is None or gap>b['spectral_gap']:
                b.update(spectral_gap=gap,spectral_indices=ids.tolist())
    return result
def analyze_domain(A,R,H,rad,L0):
    a,d,u,scale=normalized(A,R,H,rad,L0);gs=subsets(a,GRAM);out={}
    for beta in BETA:
        for eps in EPS:
            ranks=RANKS if eps==0 else (4,)
            D=demand(a,d,beta,eps,scale)
            out[f'{beta}/{eps}']=evaluate(u,D,ranks,gs)
    return out
def analyze(cache,r,v):
    with np.load(cache,allow_pickle=False) as c:
        hh=c['hashes'].tolist();Y=finite(c['logits']);H=finite(c['H_upper']);X=c['X']
        require(hh==r['union']['hashes'] and len(set(hh))==len(hh),'cache union membership')
        n=len(hh);require(Y.shape==(n,16) and H.shape==(n,n) and X.shape[0]==n and np.array_equal(H,H.T) and H.min()>=0 and np.all(np.diag(H)==0),'cache shape')
        lookup={h:i for i,h in enumerate(hh)}
        for d in ('4','5'):
            for pair in r['panels'][d]['panel']:
                for h,y in zip(pair['state_hashes'],pair['logits']):
                    require(np.array_equal(Y[lookup[h]],y),'cache logit mismatch')
        A=behavior_lower(Y)
        R=reconstruction_upper(finite(c['active_delta']),finite(c['active_error']),finite(c['decoder_columns']))
    rad=float(r['panels']['5']['radius']);L0=float(r['L0'])
    ix=np.array([lookup[h] for pair in r['panels']['5']['panel'] for h in pair['state_hashes']],int)
    domains={}
    for name,ids in [('mesh5',ix),('union',np.arange(n))]:
        q=np.ix_(ids,ids)
        domains[name]=analyze_domain(A[q],R[q],H[q],rad,L0)
    return dict(status='ok',task=r['task'],index=r['index'],record_sha256=v['record_sha256'],geometry_sha256=v['geometry_sha256'],endpoints=n,mesh5_endpoints=len(ix),domains=domains,topology=v['gains'],mesh_upper=v['panels']['5']['projection']['pass_all'],union_upper=v['union_projection']['pass_all'])
def counts(rows):
    out={}
    for domain in ('mesh5','union'):
        group={}
        for beta in BETA:
            for eps in EPS:
                key=f'{beta}/{eps}';ok=[v for v in rows.values() if v['status']=='ok'];t=[]
                for v in ok:
                    g=v['topology'][str(beta)];flag=g['rank4_excluded'] if eps==0 else g['direct'][str(eps)]['rank4_excluded']
                    b=v['domains'][domain][key];rank=b['ranks']['4']
                    pack=rank['packing_alpha']>2;spec=rank['spectral_gap'] is not None and rank['spectral_gap']>0
                    upper=v['mesh_upper' if domain=='mesh5' else 'union_upper']
                    pair=b['pair_incompatible'];require(not(pair and upper),'rank-free contradiction against verified upper')
                    t.append((flag,pack,spec,pair,upper))
                group[key]=dict(completed=len(t),topology_excludes4=sum(x[0] for x in t),packing_excludes4=sum(x[1] for x in t),spectral_excludes4=sum(x[2] for x in t),pair_incompatible=sum(x[3] for x in t),metric_excludes4=sum(x[1] or x[2] or x[3] for x in t),topology_exact5=sum(x[0] and x[4] for x in t),metric_exact5=sum((x[1] or x[2] or x[3]) and x[4] for x in t))
        out[domain]=group
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/v63_batch_67');p.add_argument('--physical',default='runs/v65_logits_67');p.add_argument('--output-dir',default='runs/v66_metric_67');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    require(a.limit>=0,'negative limit');root=Path(a.root);phys=Path(a.physical);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    m=load(root/'manifest.json');mh=m.pop('manifest_sha256');require(ar.digest(m)==mh and m['seed']==67 and m['primary']==[2.,500.] and m['harder']==[2.,1000.],'manifest mismatch')
    v=load(phys/'summary.json');require(v['settings']['manifest_sha256']==mh and v['settings']['cache'] and v['settings']['replay_logits'] and len(v['rows'])==64,'need full exhaustive audit and cache')
    cfg=dict(protocol=PROTOCOL,manifest_sha256=mh,physical_sha256=sha(phys/'summary.json'),script_sha256=sha(__file__),arithmetic_helper_sha256=sha(ar.__file__),beta=list(BETA),eps=list(EPS),alpha=2.,guard=GUARD,scope='outward input distances; numerical packing and spectral witnesses, not global rank solver or interval eigenvalue certification')
    dest=out/'summary.json'
    with (out/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=load(dest) if dest.exists() else dict(settings=cfg,rows={})
        require(data['settings']==cfg,'resume settings changed')
        n=0
        for key,row in sorted(v['rows'].items()):
            if key in data['rows']:
                f=out/(key+'.json');require(f.exists() and sha(f)==data['rows'][key]['result_sha256'],'baseline checkpoint mismatch')
                require(ar.digest(load(root/(key+'.json'))['record'])==row['record_sha256'],'changed source record')
                if row['status']=='ok':require(sha(phys/(key+'.npz'))==row['geometry_sha256'],'changed geometry cache')
                continue
            f=root/(key+'.json');r=load(f)['record'];require(ar.digest(r)==row['record_sha256'] and r['status']==row['status'],'record mismatch '+key)
            if row['status']=='ok':
                require(row['arithmetic_inputs_verified'] and row['endpoint_logit_replay'] and row['max_logit_replay_error']==0,'unverified geometry '+key)
                cache=phys/(key+'.npz');require(sha(cache)==row['geometry_sha256'],'geometry cache hash mismatch '+key)
                res=analyze(cache,r,row)
            else:res=dict(status=row['status'],task=row['task'],index=row['index'],record_sha256=row['record_sha256'])
            fp=out/(key+'.json');fp.parent.mkdir(parents=True,exist_ok=True);atomic(fp,res)
            # Strip large candidate witnesses from summary; retain full local receipts.
            for domain in res.get('domains',{}).values():
                for b in domain.values():
                    for w in b['ranks'].values():
                        for k in ('packing_indices','packing_radii','spectral_indices'):w.pop(k,None)
            res['result_sha256']=sha(fp);data['rows'][key]=res;data['complete']=len(data['rows'])==64;data['counts']=counts(data['rows']);atomic(dest,data);n+=1
            print(key,row['status'],'progress',len(data['rows']),'/64',flush=True)
            if a.limit and n>=a.limit:break
        print(json.dumps(data['counts'],indent=2),flush=True)
if __name__=='__main__':main()
