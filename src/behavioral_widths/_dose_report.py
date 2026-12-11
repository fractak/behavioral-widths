from collections import Counter
import numpy as np
from ._prospective_report import stability,EPS
BUDGETS={2:32,3:96,4:192,5:512}
DOSES=("half_v67","v67","near_boundary")

def counts(rows):
    good=[r for r in rows.values() if r['status']=='ok'];out=dict(observed=len(rows),eligible=len(good),statuses=dict(Counter(r['status'] for r in rows.values())),panels={},boundary={})
    for dim in BUDGETS:
        for dose in DOSES:
            p=[r['panels'][str(dim)]['doses'][dose] for r in good];q=[v for v in p if v['status']=='ok'];a=dict(completed=len(q),statuses=dict(Counter(v['status'] for v in p)),pairs=sum(v['pairs'] for v in q),forwards=sum(v['forwards'] for v in q),settings={})
            for name in stability(1.,1.):
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];a['settings'][name]=dict(excluded=sum(x['rank_excluded'] for x in g),exact=sum(x['exact_dimension']==dim for x in g),median_lower=float(np.median([x['raw_lower'] for x in g])) if g else None,max_lower=max((x['raw_lower'] for x in g),default=None),direct={str(e):sum(x['direct'][str(e)] for x in g) for e in EPS},all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in g),median_k0_lower=float(np.median([x['k0_pair_lower'] for x in g])) if g else None,max_k0_lower=max((x['k0_pair_lower'] for x in g),default=None),direct_exact={str(e):sum(x['direct'][str(e)] and x['upper_dimension']==dim for x in g) for e in EPS})
            out['panels'][f'{dim}/{dose}']=a
    for name in ('guided','random','all'):
        g=[r['boundary']['groups'][name] for r in good if r['boundary']['status']=='ok' and r['boundary']['groups'][name]['status']=='ok'];v=[x['gains']['fixed_500']['k0_pair_lower'] for x in g];out['boundary'][name]=dict(completed=len(g),median_k0_lower=float(np.median(v)) if v else None,max_k0_lower=max(v,default=None),above={str(e):sum(x>e for x in v) for e in (.001,.01,.03,.1,.3,1.)},robust_reversal_contexts=sum(x['robust_cross_pair_reversal'] for x in g),robust_full_switch_contexts=sum(x['robust_full_candidate_switch'] for x in g),max_margin_gap=max((x['max_margin_gap'] for x in g),default=None))
    out['boundary_pairs']=sum(r['boundary']['pairs'] for r in good);out['boundary_forwards']=sum(r['boundary'].get('forwards',0) for r in good)
    return out
