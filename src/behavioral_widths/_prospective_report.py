from collections import Counter
from types import SimpleNamespace
import numpy as np
ARMS=("sphere","recentered"); PRIMARY="fixed_500"; TARGET="0.001"; DIM=5
EPS=(0.,1e-5,5e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1)
BETAS=(0.,500.,1000.)
def stability(L0,relative):
    # All are exact chosen binary64 scales. Relative is diagnostic, post-measurement.
    return {**{f'fixed_{int(b)}':(L0,b) for b in BETAS},'absolute':(.5,1000.),'intrinsic':(relative,500.)}

dose=SimpleNamespace(stability=stability)
def exact(a,setting=PRIMARY,eps=TARGET):
    g=a.get('gains',{}).get(setting,{});return a.get('status')=='ok' and g.get('direct',{}).get(eps) is True and g.get('upper_dimension')==DIM

def counts(rows,planned):
    out=dict(planned=planned,observed=len(rows),reference_eligible=sum(r['status']=='reference_eligible' for r in rows),statuses=dict(Counter(r['status'] for r in rows)),arms={})
    for arm in ARMS:
        a=[r.get('arms',{}).get(arm,{}) for r in rows];q=[v for v in a if v.get('status')=='ok'];g=[v['gains'][PRIMARY] for v in q];v=[x['raw_lower'] for x in g];out['arms'][arm]=dict(completed=len(q),statuses=dict(Counter(x.get('status','not_reference_eligible') for x in a)),primary_exact=sum(exact(x) for x in a),primary_rank4_excluded=sum(x['direct'][TARGET] for x in g),verified=sum(x.get('arithmetic_verified',False) for x in q),median_lower=float(np.median(v)) if v else None,max_lower=max(v,default=None),pairs=sum(x['pairs'] for x in q),forwards=sum(x['forwards'] for x in q),settings={})
        for name in dose.stability(1.,1.):
            gg=[x['gains'][name] for x in q if x['gains'][name]['status']=='ok'];out['arms'][arm]['settings'][name]=dict(excluded=sum(x['rank_excluded'] for x in gg),exact=sum(x['exact_dimension']==DIM for x in gg),direct={str(e):sum(x['direct'][str(e)] for x in gg) for e in EPS},direct_exact={str(e):sum(exact(x,name,str(e)) for x in q) for e in EPS},all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in gg))
    ab=[(r.get('arms',{}).get('sphere',{}),r.get('arms',{}).get('recentered',{})) for r in rows];p=[(a,b) for a,b in ab if a.get('status')==b.get('status')=='ok'];d=[b['gains'][PRIMARY]['raw_lower']-a['gains'][PRIMARY]['raw_lower'] for a,b in p]
    out['paired']=dict(n=len(p),improved=sum(v>0 for v in d),worsened=sum(v<0 for v in d),tied=sum(v==0 for v in d),median_delta=float(np.median(d)) if d else None,both_exact=sum(exact(a) and exact(b) for a,b in p),recenter_only=sum(not exact(a) and exact(b) for a,b in p),sphere_only=sum(exact(a) and not exact(b) for a,b in p),neither=sum(not exact(a) and not exact(b) for a,b in p))
    out['setup_forwards']=sum(r.get('setup_forwards',0) for r in rows);out['gradients']=sum(r.get('gradients',0) for r in rows);return out
