from collections import Counter
import numpy as np
from ._prospective_report import dose,EPS
BUDGETS={4:192,5:512}
ARMS=("sphere","recentered","ellipsoid","radial")

def counts(rows):
    good=[r for r in rows.values() if r['status']=='ok'];out=dict(observed=len(rows),eligible=len(good),statuses=dict(Counter(r['status'] for r in rows.values())),panels={})
    for dim in BUDGETS:
        for arm in ARMS:
            p=[r['panels'][str(dim)]['arms'][arm] for r in good if str(dim) in r['panels']];q=[v for v in p if v['status']=='ok'];a=dict(completed=len(q),statuses=dict(Counter(v['status'] for v in p)),pairs=sum(v['pairs'] for v in q),forwards=sum(v['forwards'] for v in q),robust_reversals=sum(v['robust_cross_pair_reversal'] for v in q),full_switches=sum(v['robust_full_candidate_switch'] for v in q),settings={})
            for name in dose.stability(1.,1.):
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];v=[x['raw_lower'] for x in g];paired=[(r['panels'][str(dim)]['arms']['sphere'],r['panels'][str(dim)]['arms'][arm]) for r in good if str(dim) in r['panels']];paired=[(s['gains'][name]['raw_lower'],t['gains'][name]['raw_lower']) for s,t in paired if s['status']==t['status']=='ok' and s['gains'][name]['status']==t['gains'][name]['status']=='ok'];a['settings'][name]=dict(excluded=sum(x['rank_excluded'] for x in g),exact=sum(x['exact_dimension']==dim for x in g),median_lower=float(np.median(v)) if v else None,max_lower=max(v,default=None),direct={str(e):sum(x['direct'][str(e)] for x in g) for e in EPS},direct_exact={str(e):sum(x['direct'][str(e)] and x['upper_dimension']==dim for x in g) for e in EPS},all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in g),paired_n=len(paired),paired_improved=sum(t>s for s,t in paired),median_paired_delta=float(np.median([t-s for s,t in paired])) if paired else None)
            a['median_dose']=float(np.median([x['actual_dose_median'] for x in q])) if q else None
            a['max_dose']=max((x['actual_dose_max'] for x in q),default=None)
            a['max_margin_gap']=max((x['max_margin_gap'] for x in q),default=None)
            for name in a['settings']:
                g=[v['gains'][name] for v in q if v['gains'][name]['status']=='ok'];a['settings'][name]['median_k0_lower']=float(np.median([x['k0_pair_lower'] for x in g])) if g else None
            out['panels'][f'{dim}/{arm}']=a
    out['matched_comparisons']={}
    for dim in BUDGETS:
        for a,b in [('sphere','recentered'),('sphere','ellipsoid'),('recentered','ellipsoid'),('ellipsoid','radial'),('sphere','radial')]:
            p=[(r['panels'][str(dim)]['arms'][a],r['panels'][str(dim)]['arms'][b]) for r in good if str(dim) in r['panels']];p=[(x,y) for x,y in p if x['status']==y['status']=='ok'];o={}
            for name in ('fixed_500','fixed_1000','absolute'):
                g=[(x['gains'][name],y['gains'][name]) for x,y in p];delta=[y['raw_lower']-x['raw_lower'] for x,y in g];o[name]=dict(n=len(g),improved=sum(t>0 for t in delta),worsened=sum(t<0 for t in delta),tied=sum(t==0 for t in delta),median_delta=float(np.median(delta)) if delta else None,new_at_001=sum(not x['direct']['0.001'] and y['direct']['0.001'] for x,y in g),lost_at_001=sum(x['direct']['0.001'] and not y['direct']['0.001'] for x,y in g))
            out['matched_comparisons'][f'{dim}/{a}_to_{b}']=o
    return out
