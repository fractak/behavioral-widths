"""Recompute frozen plans and verify stored finite certificate arithmetic.
Does not independently establish ambient coordinates or rerun model/SAE.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from mnsd_sparse_highdim_width import (PROTOCOL,SEED,DIM,INDICES,CAP,TARGET,MARGIN,FACTORS,GUARD,plan,compact_plan,topology,panel_rows,sha,verify_v56,squared_distances,direct_matrix,check_lower)


def projection_upper(Z,Y,rad,L0):
    Z=np.asarray(Z,float);Y=(Y-Y.mean(0))/(rad*L0)
    if Z.shape!=(len(Y),DIM) or not np.isfinite(Z).all():raise ValueError('projected shape')
    G=squared_distances(Y);D=squared_distances(Z);i,j=np.triu_indices(len(Z),1);g=G[i,j];z=D[i,j]
    return None if np.any((z<=0)&(g>0)) else float(np.max(np.sqrt(np.divide(g,z,out=np.zeros_like(g),where=z>0)))+GUARD)


def equal_num(x,y,tol=1e-7):return x is None and y is None or x is not None and y is not None and abs(x-y)<=tol


def verify_anchor(r,old,cfg):
    if 'plan' not in r:
        if r['status']!='historical_panel_unavailable':raise ValueError('missing plan')
        return
    sv=np.asarray(r['spectrum'][:DIM])/r['intrinsic']
    if not np.array_equal(sv,r['frozen_ratios']):raise ValueError('bad spectrum ratios')
    p=compact_plan(plan(sv,cfg['budget']));saved=r['plan']
    for k in ('vertices','cells','edges','stop'):
        if p[k]!=saved[k]:raise ValueError('frozen plan mismatch '+k)
    if not np.allclose(p['trace'],saved['trace'],atol=1e-9,rtol=0) or not equal_num(p['predicted_min'],saved['predicted_min'],1e-9):raise ValueError('plan trace mismatch')
    W=np.asarray(p['vertices']);cells=np.asarray(p['cells'],int);topology(p['cells'],len(W),DIM)
    if r['status']!='ok':
        if r['status'] not in ('no_complete_mesh','insufficient_radius'):raise ValueError('unknown status')
        if any(a['accepted']==len(W)//2 for a in r['attempts']):raise ValueError('successful preflight marked failed')
        return
    rad,L0=r['radius'],r['intrinsic'];rows=r['panel'];tol=cfg['code_tol']
    if len(rows)!=len(W)//2 or r['verified_pairs']!=len(rows) or not (rad>0 and L0>0) or r['distance']!=2*rad or len(r['tokens'])!=16 or r['attempts'][-1]['accepted']!=len(rows):raise ValueError('bad completed panel')
    c=np.asarray(r['center_coefficients']);M=np.asarray(r['mode_coefficient_directions']).T
    for i,a in enumerate(rows):
        w=W[2*i];co=np.array([c+rad*(M@w),c-rad*(M@w)])
        if a['pair']!=i or not np.array_equal(w,a['vector']) or not np.allclose(co,a['coefficients'],atol=1e-12,rtol=0) or not 0<=a['code_upper']<=tol or len(a['ref_bounds'])!=2 or not all(0<=x<=tol/2 for x in a['ref_bounds']):raise ValueError('invalid pair')
    Y,hh=panel_rows(rows);Yn=(Y-Y.mean(0))/(rad*L0);DY=squared_distances(Yn);cross=np.sqrt(DY[cells[:,:,None],(cells^1)[:,None,:]])
    B=np.asarray(r['B']);
    if B.shape!=cross.shape or not np.isfinite(B).all() or B.min()<0 or np.max(abs(B-B.transpose(0,2,1)))>1e-10 or np.max(abs(np.diagonal(B,axis1=1,axis2=2)))>1e-10:raise ValueError('bad stored ambient distances')
    hi=projection_upper(r['projected_coordinates'],Y,rad,L0)
    if not equal_num(hi,r['rank5_upper_ratio']):raise ValueError('rank5 upper mismatch')
    Z=np.asarray(r['projected_coordinates']);DZ=squared_distances(Z);Bp=(DZ[cells[:,:,None],cells[:,None,:]]+DZ[(cells^1)[:,:,None],(cells^1)[:,None,:]])/2
    if np.any(Bp>B+1e-7):raise ValueError('projection exceeds ambient distances')
    u=r['union'];hu=None
    if old['status']=='ok':
        if u['status']!='ok' or old['base']['center_hash']!=r['center_hash'] or old['base']['tokens']!=r['tokens']:raise ValueError('union linkage')
        arm=old['arms']['surrogate'];YO,HO=panel_rows(old['base']['panel']+arm['records']);ix={h:i for i,h in enumerate(HO)};keep=[]
        for i,h in enumerate(hh):
            if h in ix:
                if not np.allclose(Y[i],YO[ix[h]],atol=1e-12,rtol=0):raise ValueError('duplicate outputs differ')
            else:keep.append(i)
        HH=HO+[hh[i] for i in keep];YY=np.vstack([YO,Y[keep]]);hu=projection_upper(u['projected_coordinates'],YY,rad,L0)
        zz=np.asarray(u['projected_coordinates']);ii={h:i for i,h in enumerate(HH)}
        if not np.allclose(zz[[ii[h] for h in hh]],Z,atol=1e-8,rtol=0):raise ValueError('union projection inconsistency')
        exact=bool(arm['bounds']['2.0']['relative_lower']>0 and arm['rank4_upper_ratio'] is not None and arm['rank4_upper_ratio']<=2.)
        if HH!=u['hashes'] or len(HH)!=u['endpoints'] or u['overlap']!=len(hh)-len(keep) or not equal_num(hu,u['rank5_upper_ratio']) or u['old_rank4_upper_ratio']!=arm['rank4_upper_ratio'] or u['old_exact4_at_2']!=exact:raise ValueError('union upper mismatch')
    elif u['status']!='old_mesh_unavailable':raise ValueError('unexpected union')
    if set(r['bounds'])!={str(f) for f in FACTORS}:raise ValueError('factor mismatch')
    for f,b in r['bounds'].items():
        a=float(f);C=direct_matrix(cross,B,a,0.);lo=check_lower(C,b['weights']);q=float(lo.min());rel=max(0.,q/(4*float(cross.max())+GUARD));j=b['upper_cell'];w=np.asarray(b['upper_weights'])
        if not 0<=j<len(C) or not np.isfinite(w).all() or w.shape!=(DIM,) or w.min()<0 or abs(w.sum()-1)>1e-12:raise ValueError('invalid upper witness')
        scale=max(1.,float(np.max(abs(C[j]))));upper=float(w@C[j]@w+GUARD*scale)
        if not all(equal_num(x,y,1e-8) for x,y in [(q,b['min_lower']),(upper,b['min_upper']),(rel,b['relative_lower']),(rel*rad*L0,b['raw_lower'])]) or int(sum(lo<=0))!=b['nonpositive_cells'] or b['exact5_mesh']!=bool(rel>0 and hi is not None and hi<=a) or b['exact5_union']!=bool(rel>0 and hu is not None and hu<=a):raise ValueError('bound mismatch')


def verify(d,old):
    verify_v56(old);s=d['settings'];ids=[r['index'] for r in d['anchors']]
    if s['protocol']!=PROTOCOL or s['seed']!=SEED or s['dim']!=DIM or s['indices']!=list(INDICES) or s['family']!=old['settings']['family'] or s['target']!=TARGET or s['margin']!=MARGIN or s['budget']!=CAP or s['factors']!=list(FACTORS) or s['q']!=1e-4 or s['code_tol']!=1e-5 or ids!=list(INDICES[:len(ids)]) or bool(d['complete'])!=(len(ids)==len(INDICES)):raise ValueError('protocol mismatch')
    oldby={r['index']:r for r in old['anchors']}
    for r in d['anchors']:verify_anchor(r,oldby[r['index']],s)


def summarize(d):
    s=d['settings'];rows=d['anchors'];ok=[r for r in rows if r['status']=='ok'];print('family',s['family'],'complete',d['complete'],'statuses',dict(Counter(r['status'] for r in rows)),'forwards',sum(r['forwards'] for r in rows),'gradients',sum(r['gradients'] for r in rows),'pairs',sum(r['verified_pairs'] for r in ok))
    for r in rows:
        print('anchor',r['index'],r['status'],'attempts',r['attempts'])
        if 'plan' in r:print(' plan pairs/cells/stop/predicted min',len(r['plan']['vertices'])//2,len(r['plan']['cells']),r['plan']['stop'],r['plan']['predicted_min'],'frozen ratios',r['frozen_ratios'],'full center Jacobian ratio',r['full_center_jacobian_ratio'])
        if r['status']!='ok':continue
        u=r['union'];print(' radius',r['radius'],'L0',r['intrinsic'],'intrinsic ratio',r['intrinsic_ratio'],'rank5 mesh upper',r['rank5_upper_ratio'],'union', {k:v for k,v in u.items() if k not in ('projected_coordinates','hashes')},'v50 overlap',r['historical_v50_overlap'])
        print(' max code upper',max(p['code_upper'] for p in r['panel']),'max ref upper',max(max(p['ref_bounds']) for p in r['panel']),'max replay',max(p['repeat_error'] for p in r['panel']))
        print(' factor, relative lower, raw lower, nonpositive cells, exact5 mesh, exact5 union',[(f,b['relative_lower'],b['raw_lower'],b['nonpositive_cells'],b['exact5_mesh'],b['exact5_union']) for f,b in r['bounds'].items()])
    for a in FACTORS:
        b=[r['bounds'][str(a)] for r in ok];print('factor',a,'positive',sum(z['relative_lower']>0 for z in b),'/',len(ok),'exact5 mesh',sum(z['exact5_mesh'] for z in b),'exact5 union',sum(z['exact5_union'] for z in b),'median relative lower',float(np.median([z['relative_lower'] for z in b])) if b else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--verify',nargs='+');a=p.parse_args()
    if a.verify and len(a.verify)!=len(a.files):p.error('one v56 file per v59 file')
    for i,f in enumerate(a.files):
        d=json.loads(Path(f).read_text());print('\n',f)
        if a.verify:
            if sha(a.verify[i])!=d['settings']['refinement_sha256']:raise ValueError('v56 hash mismatch')
            verify(d,json.loads(Path(a.verify[i]).read_text()));print('frozen plan, topology and stored witness/upper arithmetic verified (not independent ambient/SAE/model replay)')
        summarize(d)
if __name__=='__main__':main()
