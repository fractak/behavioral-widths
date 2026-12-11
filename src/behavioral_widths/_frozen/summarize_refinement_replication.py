"""Verify embedded mesh topology and arithmetic; not independent model replay."""
import argparse,json,itertools
from pathlib import Path
from collections import Counter
import numpy as np
from mnsd_refinement_replication import (mesh,INDICES,POLICIES,FACTORS,TARGET,cell_scores,choose,split,topology,sha)
from summarize_adaptive_width import verify_arm
from mnsd_metric_certificate import output_cross


def verify_surrogate(a,net,sv):
    """Reproduce every selected edge using only the frozen spectrum and
    prior preflight accept/reject outcomes. No measured output is consulted."""
    W=np.array(net['vertices']);cells=set(map(tuple,net['simplices']));blocked=set();scores=cell_scores(W,W*sv,cells)
    for step in a['history']:
        e=choose(cells,scores,W,blocked,'adaptive')
        if e!=tuple(step['edge']):raise ValueError('surrogate policy decision mismatch')
        if step['status']!='ok':blocked.add(e);continue
        v=W[e[0]]+W[e[1]];v/=np.linalg.norm(v);rm,ad=split(cells,e,len(W));cells=(cells-rm)|ad;W=np.vstack([W,v,-v]);
        for s in rm:del scores[s]
        scores.update(cell_scores(W,W*sv,ad))
    topology(cells,len(W))
    if sorted(cells)!=list(map(tuple,a['cells'])):raise ValueError('surrogate topology mismatch')


def verify(d):
    net=mesh();s=d['settings'];ids=[r['index'] for r in d['anchors']]
    if s['protocol']!='v56-refinement-replication' or s['seed']!=67 or s['indices']!=list(INDICES) or s['target']!=TARGET or s['policies']!=list(POLICIES) or s['factors']!=list(FACTORS) or s['q']!=1e-4 or s['code_tol']!=1e-5 or ids!=list(INDICES[:len(ids)]) or bool(d.get('complete'))!=(len(ids)==len(INDICES)) or d['simplices']!=net['simplices'].tolist() or d['integer_vertices']!=[list(x) for x in net['integer_vertices']]:raise ValueError('protocol/mesh mismatch')
    for r in d['anchors']:
        if r['status']!='ok':continue
        b=r['base'];sv=np.array(r['surrogate_singular_values']);rad,L0=r['radius'],r['intrinsic']
        if b['index']!=r['index'] or b['status']!='ok' or b['radius']!=rad or b['intrinsic']!=L0 or not np.array_equal(sv,np.asarray(b['spectrum'][:4])/L0) or set(r['arms'])!=set(POLICIES):raise ValueError('base or surrogate mismatch')
        hashes=[]
        for i,p in enumerate(b['panel']):
            if i!=p['pair'] or not np.allclose(p['vector'],net['vertices'][2*i],atol=1e-14,rtol=0) or p['repeat_error']!=0 or not 0<=p['code_upper']<=s['code_tol'] or len(p['ref_bounds'])!=2 or not all(0<=x<=s['code_tol']/2 for x in p['ref_bounds']):raise ValueError('base pair invalid')
            hashes.extend(p['state_hashes'])
        if len(hashes)!=len(net['vertices']) or len(set(hashes))!=len(hashes):raise ValueError('base hashes invalid')
        cross=output_cross(b,net['simplices']);A=cross**2;A=(A+A.transpose(0,2,1))/2
        if not np.allclose(A,b['A'],atol=1e-8,rtol=0):raise ValueError('base output distances mismatch')
        for name,a in r['arms'].items():
            if not 0<=a['new_pairs']<=s['budget'] or not a['new_pairs']<=a['attempts']<=2*s['budget'] or set(a['bounds'])!={str(f) for f in FACTORS}:raise ValueError('budget/factors mismatch')
            verify_arm(b,a,net,rad,L0)
            trace=a['trace'];last=trace[-1];q=a['bounds'][str(TARGET)]['min_lower']
            if last['new_pairs']!=a['new_pairs'] or last['attempts']!=a['attempts'] or abs(last['min_lower']-q)>1e-7:raise ValueError('final trace mismatch')
            if name=='surrogate':verify_surrogate(a,net,sv)


def summarize(d):
    s=d['settings'];rows=d['anchors'];ok=[r for r in rows if r['status']=='ok'];matched=[r for r in ok if all(a['new_pairs']==s['budget'] for a in r['arms'].values())]
    print('family',s['family'],'complete',d.get('complete',False),'statuses',dict(Counter(r['status'] for r in rows)),'forwards',sum(r['forwards'] for r in rows),'gradients',sum(r['gradients'] for r in rows),'budget',s['budget'])
    for r in rows:
        print('anchor',r['index'],r['status'])
        if r['status']!='ok':print('attempts',r.get('attempts'));continue
        print('base radius',r['radius'],'L0',r['intrinsic'],'base rank4 ratio',None if r['base']['rank4_mesh_upper'] is None else r['base']['rank4_mesh_upper']/r['intrinsic'],'frozen singular ratios',r['surrogate_singular_values'])
        for name in POLICIES:
            a=r['arms'][name];p=next((t['new_pairs'] for t in a['trace'] if t['min_lower']>0),None)
            print(name,'accepted/attempts',a['new_pairs'],a['attempts'],'first positive checkpoint',p,'rank4 upper',a['rank4_upper_ratio'],'failures',dict(Counter(h['status'] for h in a['history'] if h['status']!='ok')))
            print(' trace',[(t['new_pairs'],t['nonpositive_cells'],t['min_lower']) for t in a['trace']])
            print(' bounds',[(f,b['relative_lower'],b['relative_lower']*r['radius']*r['intrinsic'],bool(b['relative_lower']>0 and a['rank4_upper_ratio'] is not None and a['rank4_upper_ratio']<=float(f))) for f,b in a['bounds'].items()])
        sets={name:{tuple(sorted(p['state_hashes'])) for p in r['arms'][name]['records']} for name in POLICIES}
        print('shared new pair counts',[(a,b,len(sets[a]&sets[b])) for a,b in itertools.combinations(POLICIES,2)])
    print('equal full-budget contexts',len(matched),'/',len(ok))
    for f in FACTORS:
        print('factor',f)
        for name in POLICIES:
            arms=[r['arms'][name] for r in matched];v=[a['bounds'][str(f)]['relative_lower'] for a in arms];print(name,'positive',sum(x>0 for x in v),'/',len(v),'exact4',sum(x>0 and a['rank4_upper_ratio'] is not None and a['rank4_upper_ratio']<=f for x,a in zip(v,arms)),'median relative lower',float(np.median(v)) if v else None)
    for a,b in itertools.combinations(POLICIES,2):
        diff=[r['arms'][a]['bounds']['3.0']['relative_lower']-r['arms'][b]['bounds']['3.0']['relative_lower'] for r in matched]
        print('factor3 paired difference',a,'minus',b,'wins/ties/losses',sum(x>1e-9 for x in diff),sum(abs(x)<=1e-9 for x in diff),sum(x< -1e-9 for x in diff),'median',float(np.median(diff)) if diff else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--verify',action='store_true');a=p.parse_args()
    for f in a.files:
        d=json.loads(Path(f).read_text());print('\n',f)
        if a.verify:verify(d);print('stored topology, witness arithmetic and frozen-surrogate decisions verified (not model replay)')
        summarize(d)
if __name__=='__main__':main()
