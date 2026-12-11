"""v47: finite-panel packing-moment lower bounds and explicit projection upper bounds.
CPU only. All conclusions conditional on v46 endpoint reconstruction and code verification.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

RANKS=(1,2,3,4,5,6,9,13,15)
ERRORS=(0.,.0001,.0005)
LIMITS=(.4,.6,1.)
GUARD=1e-9

def distances(X):
    return np.linalg.norm(X[:,None,:]-X[None,:,:],axis=-1)

def moment_bound(X,r,k):
    """r_i+r_j <= max(0, ||y_i-y_j||-2eps) on positive-radius subset.
    Integrate squared radius over disjoint k-balls in projected space.
    Returns necessary L (for orthonormal linear projection), with numerical guard.
    """
    X=np.asarray(X,float);r=np.asarray(r,float);keep=r>0;X=X[keep];r=r[keep]
    if len(r)<2:return 0.
    # Rescale radii to avoid small-power underflow. Normalize volume weights.
    scale=r.max();q=r/scale;vol=q**k;w=vol/vol.sum()
    C=X-w@X; C=C*np.sqrt(w[:,None]);sv=np.linalg.svd(C,compute_uv=False)
    den=np.sum(sv[:k]**2)
    num=scale**2*k/(k+2)*(vol.sum()**(2/k)-w@(q*q))
    if den<=0:return float('inf') if num>0 else 0.
    return max(0.,float(np.sqrt(max(0.,num/den)))-GUARD)

def packing_search(X,Y,eps,k):
    gap=np.maximum(0.,distances(Y)-2*eps);n=len(X)
    off=gap.copy();np.fill_diagonal(off,np.inf)
    best=0.;witness=None
    def consider(ids,r):
        nonlocal best,witness
        ids=np.asarray(ids,int);r=np.asarray(r,float);g=gap[np.ix_(ids,ids)];i,j=np.triu_indices(len(ids),1)
        if np.any(r[i]+r[j]>g[i,j]+1e-13):raise ValueError('invalid packing')
        v=moment_bound(X[ids],r,k)
        if v>best:best=v;witness=dict(indices=ids.tolist(),radii=r.tolist())
    # Full set of nearest-neighbor balls; discard zero radius points first.
    r=off.min(1)/2;ids=np.flatnonzero(r>0);consider(ids,r[ids])
    # Greedy separated subsets at all observed distances; different fixed orderings.
    thresholds=np.unique(gap[np.triu_indices(n,1)]);thresholds=thresholds[thresholds>0]
    # Quantile subsampling is only a search heuristic, not part of the bound.
    if len(thresholds)>48:thresholds=thresholds[np.unique(np.linspace(0,len(thresholds)-1,48).astype(int))]
    for t in thresholds:
        adj=gap>=t;np.fill_diagonal(adj,False)
        for order in (np.argsort(-adj.sum(1),kind='stable'),np.argsort(adj.sum(1),kind='stable'),np.arange(n)):
            chosen=[]
            for i in order:
                if all(adj[i,j] for j in chosen):chosen.append(int(i))
            if len(chosen)<2:continue
            g=gap[np.ix_(chosen,chosen)].copy();np.fill_diagonal(g,np.inf)
            consider(chosen,g.min(1)/2)
            consider(chosen,np.full(len(chosen),t/2))
    return best,witness

def orth(A,k):
    Q,_=np.linalg.qr(A,mode='reduced');return Q[:,:k]

def upper(X,Y,U):
    d=distances(X@U);g=distances(Y);i,j=np.triu_indices(len(X),1);d=d[i,j];g=g[i,j]
    if np.any((d==0)&(g>0)):return np.inf
    return float(np.max(np.divide(g,d,out=np.zeros_like(g),where=d>0),initial=0))

def optimize(X,Y,k,starts,steps=120):
    """Smooth min projected squared distance / output squared distance.
    Heuristic Stiefel gradient ascent, retaining only directly evaluated upper bounds.
    """
    i,j=np.triu_indices(len(X),1);D=X[i]-X[j];g=np.linalg.norm(Y[i]-Y[j],axis=1);D=D[g>0]/g[g>0,None]
    if len(D)==0:return starts[0],0.
    bestU=None;best=np.inf
    def score(U):
        return np.sum((D@U)**2,axis=1)
    def remember(U):
        nonlocal best,bestU
        s=score(U).min();v=1/np.sqrt(s) if s>0 else np.inf
        if v<best:best=v;bestU=U.copy()
    for U0 in starts:
        U=orth(U0,k);remember(U)
        for it in range(steps):
            s=score(U);tau=max(1e-9,float(np.median(s))*(.1 if it<steps//2 else .025));w=np.exp(-(s-s.min())/tau);w/=w.sum()
            G=2*D.T@(w[:,None]*(D@U));G-=U@((U.T@G+G.T@U)/2)
            norm=np.linalg.norm(G)
            if norm<1e-12:break
            G/=norm
            obj=s.min()-tau*np.log(np.exp(-(s-s.min())/tau).sum())
            for a in (.2,.1,.05,.025,.0125,.00625,.003125,.0015625,.00078125):
                V=orth(U+a*G,k);v=score(V);obj2=v.min()-tau*np.log(np.exp(-(v-v.min())/tau).sum())
                if obj2>obj+1e-13:U=V;remember(U);break
            else:break
    if bestU is None:return starts[0],np.inf
    return bestU,upper(X,Y,bestU)

def analyze(panel,idx,steps=120):
    X=np.array(panel['coordinates'],float);Y=np.array(panel['outputs'],float)
    if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)!=panel['endpoints'] or not np.isfinite(X).all() or not np.isfinite(Y).all():raise ValueError('bad geometry')
    if abs(distances(X).max()-panel['diameter'])>1e-10:raise ValueError('diameter mismatch')
    X=X-X.mean(0);d=X.shape[1];rng=np.random.default_rng(67+idx)
    V=np.linalg.svd(X,full_matrices=True)[2].T
    B=np.linalg.pinv(X,rcond=1e-8)@(Y-Y.mean(0));W=np.linalg.svd(B,full_matrices=True)[0]
    res={};prev_basis={}
    for eps in ERRORS:
        old=panel['stable'][str(eps)];center=Y.mean(0);shrink=old['shrink'];Yhat=center+shrink*(Y-center)
        if np.max(np.linalg.norm(Yhat-Y,axis=1))>eps+1e-12:raise ValueError('invalid approximate outputs')
        by={};last=None
        for k in RANKS:
            if str(k) not in old['rank_bounds'] or k>d:continue
            b=old['rank_bounds'][str(k)];pack,witness=packing_search(X,Y,eps,k)
            starts=[V[:,:k],W[:,:k]]+[orth(rng.normal(size=(d,k)),k) for _ in range(4)]
            z=b.get('upper_coordinates')
            if z is not None:
                # Old projected coordinates may include components perpendicular to
                # the true affine span. Recover projected row-space component, then
                # complete orthonormally; the historical checked upper also survives.
                A=np.linalg.pinv(X,rcond=1e-12)@np.asarray(z);starts.append(orth(A,k))
            if last is not None:starts.append(orth(np.column_stack((last,rng.normal(size=(d,k-last.shape[1])))),k))
            if k in prev_basis:starts.append(prev_basis[k])
            U,v=optimize(X,Yhat,k,starts,steps);prev_basis[k]=U;last=U
            err=float(np.linalg.norm(U.T@U-np.eye(k),ord=2));v=upper(X,Yhat,U)
            if err>1e-10:raise RuntimeError('orthogonality')
            lo=max(pack,b['lower']);hi=min(v+GUARD,b.get('upper_monotone',np.inf))
            if lo>hi+1e-7:raise RuntimeError('lower exceeds upper')
            by[str(k)]=dict(old_lower=b['lower'],packing_lower=pack,packing_witness=witness,lower=lo,old_upper=b.get('upper_monotone'),new_candidate_upper=v+GUARD,upper=hi,projection=U.tolist(),orthogonality_error=err)
        running=0.
        for k in reversed(list(by)):running=max(running,by[k]['lower']);by[k]['lower']=running
        running=np.inf
        for k in by:running=min(running,by[k]['upper']);by[k]['upper']=running
        ranks={}
        for L in LIMITS:
            if old['full_space_pair_lower']>L+GUARD:ranks[str(L)]=[None,None];continue
            excluded=[int(k) for k,b in by.items() if b['lower']>L+GUARD]
            lo=max(excluded)+1 if excluded else (1 if old['full_space_pair_lower']>GUARD else 0)
            hi=0 if old['zero_rank_feasible'] else next((int(k) for k,b in by.items() if b['upper']<=L),None)
            ranks[str(L)]=[lo,hi]
        res[str(eps)]=dict(rank_bounds=by,rank_intervals=ranks)
    return res

def run(a):
    raw=Path(a.geometry).read_bytes();d=json.loads(raw)
    if not d.get('complete') or d['settings'].get('protocol')!='v46-all-endpoint-stability' or d['settings'].get('seed')!=67:raise ValueError('expected complete v46 seed67')
    settings=dict(protocol='v47-packing-completion',seed=67,geometry_sha256=hashlib.sha256(raw).hexdigest(),steps=a.steps)
    out=Path(a.output);result=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError(out)
        result=json.loads(out.read_text());
        if result['settings']!=settings:raise ValueError('resume mismatch')
    for row in (d['anchors'][:a.anchors] if a.anchors else d['anchors']):
        if any(r['index']==row['index'] for r in result['anchors']):continue
        panels=[]
        for p in row['panels']:
            panels.append(dict(label=p['label'],analysis=analyze(p,row['index'],a.steps)))
        result['anchors'].append(dict(index=row['index'],panels=panels));result['complete']=len(result['anchors'])==len(d['anchors']);tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(json.dumps(result));tmp.replace(out)
        print('anchor',row['index'],[(p['label'],p['analysis']['0.0']['rank_intervals']) for p in panels],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--geometry',required=True);p.add_argument('--output',required=True);p.add_argument('--anchors',type=int,default=0);p.add_argument('--steps',type=int,default=120);p.add_argument('--resume',action='store_true');a=p.parse_args();
    if a.anchors<0 or a.steps<0:p.error('nonnegative anchors and steps required')
    run(a)
if __name__=='__main__':main()
