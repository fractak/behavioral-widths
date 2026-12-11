"""Verify stored topology and arithmetic, not independent model replay."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from mnsd_adaptive_width import (mesh,canon,topology,split,helmert,sha,FACTORS,GUARD,squared_distances,check_lower,direct_matrix)

def verify_arm(r,a,net,rad,L0):
    cells=set(map(tuple,net['simplices']));W=np.array(net['vertices']);H=helmert(16);Y=[];hashes=[]
    for p in r['panel']:
        Y.extend(np.asarray(p['logits'])@H.T);hashes.extend(p['state_hashes'])
    seen=set(hashes);j=0
    for h in a['history']:
        e=tuple(h['edge'])
        if e!=canon(e) or not any(set(e)<=set(s) or set(i^1 for i in e)<=set(s) for s in cells):raise ValueError('history references absent edge')
        if h['status']!='ok':continue
        p=a['records'][j];new=len(W);v=W[e[0]]+W[e[1]];v/=np.linalg.norm(v)
        if new!=h['new_vertex'] or not np.allclose(v,p['vector'],rtol=0,atol=1e-14):raise ValueError('refinement vector mismatch')
        rm,ad=split(cells,e,new)
        if len(rm)!=h['incident_cells']:raise ValueError('subdivision count mismatch')
        cells=(cells-rm)|ad;W=np.vstack([W,v,-v]);j+=1
        if len(set(p['state_hashes']))!=2 or seen&set(p['state_hashes']) or p['repeat_error']!=0 or not 0<=p['code_upper']<=1e-5 or len(p['ref_bounds'])!=2 or not all(0<=x<=5e-6 for x in p['ref_bounds']):raise ValueError('bad new verification record')
        seen.update(p['state_hashes']);Y.extend(np.asarray(p['logits'])@H.T)
    if j!=a['new_pairs'] or j!=len(a['records']) or a['attempts']!=len(a['history']) or sorted(cells)!=list(map(tuple,a['cells'])):raise ValueError('history mismatch')
    topology(cells,len(W));s=np.asarray(a['cells']);t=s^1;Y=np.asarray(Y);Y=(Y-Y.mean(0))/(rad*L0);DY=squared_distances(Y);cross=np.sqrt(DY[s[:,:,None],t[:,None,:]]);B=np.asarray(a['B']);Z=np.asarray(a['projected_coordinates'])
    if B.shape!=cross.shape or not np.isfinite(B).all() or B.min()<0 or not np.allclose(B,B.transpose(0,2,1),atol=1e-12,rtol=0) or np.max(abs(np.diagonal(B,axis1=1,axis2=2)))>1e-12 or Z.shape!=(len(W),4):raise ValueError('bad saved geometry')
    DZ=squared_distances(Z);Bz=(DZ[s[:,:,None],s[:,None,:]]+DZ[t[:,:,None],t[:,None,:]])/2
    if np.max(Bz-B)>1e-8:raise ValueError('projected variance exceeds actual')
    i,k=np.triu_indices(len(W),1);d=DZ[i,k];g=DY[i,k];hi=None if np.any((d<=0)&(g>0)) else float(np.max(np.sqrt(np.divide(g,d,out=np.zeros_like(g),where=d>0)))+GUARD)
    if (hi is None)!=(a['rank4_upper_ratio'] is None) or hi is not None and abs(hi-a['rank4_upper_ratio'])>1e-7:raise ValueError('upper bound mismatch')
    for f,b in a['bounds'].items():
        C=direct_matrix(cross,B,float(f),0.);q=float(check_lower(C,b['weights']).min());lo=max(0.,q/(4*float(cross.max())+GUARD));w=b['nonpositive_witness'];u=np.asarray(w['weights']);M=C[w['cell']];hi2=float(u@M@u+GUARD*max(1.,np.max(abs(M))))
        if u.min()<0 or abs(u.sum()-1)>1e-12 or abs(q-b['min_lower'])>1e-8 or abs(lo-b['relative_lower'])>1e-8 or abs(hi2-b['min_upper'])>1e-8:raise ValueError('quadratic witness mismatch')

def verify(d,m):
    net=mesh();by={r['index']:r for r in m['anchors']}
    for r in d['anchors']:
        if r['status']!=by[r['index']]['status']:raise ValueError('historical status mismatch')
        if r['status']!='ok':continue
        for a in r['arms'].values():verify_arm(by[r['index']],a,net,r['radius'],r['intrinsic'])

def summarize(d):
    rows=d['anchors'];ok=[r for r in rows if r['status']=='ok'];s=d['settings'];print('family',s['family'],'complete',d.get('complete'),'anchors',len(rows),'statuses',dict(Counter(r['status'] for r in rows)),'forwards',sum(r['forwards'] for r in rows),'budget',s['budget'])
    for r in rows:
        print('anchor',r['index'],r['status'])
        if r['status']!='ok':continue
        for name,a in r['arms'].items():
            print(name,'pairs',a['new_pairs'],'attempts',a['attempts'],'failures',dict(Counter(h['status'] for h in a['history'] if h['status']!='ok')),'intrinsic ratio',a['intrinsic_ratio'],'rank4 upper ratio',a['rank4_upper_ratio'])
            print('trace (new pairs, nonpositive cells, min quadratic)',[(x['new_pairs'],x['nonpositive_cells'],x['min_lower']) for x in a['trace']])
            print('factor, relative lower, raw lower, exact min 4',[(k,b['relative_lower'],b['relative_lower']*r['radius']*r['intrinsic'],bool(b['relative_lower']>0 and a['rank4_upper_ratio'] is not None and a['rank4_upper_ratio']<=float(k))) for k,b in a['bounds'].items()])
            if a['records']:print('max new code upper',max(x['code_upper'] for x in a['records']),'max ref upper',max(max(x['ref_bounds']) for x in a['records']))
    for f in FACTORS:
        print('factor',f)
        for name in ('adaptive','geometric'):
            b=[r['arms'][name] for r in ok];v=[a['bounds'][str(f)]['relative_lower'] for a in b];print(name,'positive',sum(x>0 for x in v),'/',len(v),'exact4',sum(x>0 and a['rank4_upper_ratio'] is not None and a['rank4_upper_ratio']<=f for x,a in zip(v,b)),'median relative lower',float(np.median(v)) if v else None)
    matched=[r for r in ok if all(a['new_pairs']==s['budget'] for a in r['arms'].values())];print('equal full budget contexts',len(matched),'/',len(ok),'adaptive wins at factor3',sum(r['arms']['adaptive']['bounds']['3.0']['relative_lower']>r['arms']['geometric']['bounds']['3.0']['relative_lower']+1e-9 for r in matched))

def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--verify',nargs='+');a=p.parse_args()
    if a.verify and len(a.verify)!=len(a.files):p.error('one v53 mesh per result')
    for i,f in enumerate(a.files):
        d=json.loads(Path(f).read_text());assert d['settings']['protocol']=='v55-adaptive-simplicial-width' and d['settings']['seed']==67
        if a.verify:
            m=a.verify[i]
            if sha(m)!=d['settings']['mesh_sha256']:raise ValueError('mesh SHA mismatch')
            verify(d,json.loads(Path(m).read_text()));print('stored topology and witness arithmetic verified (not model replay)')
        print('\n',f);summarize(d)
if __name__=='__main__':main()
