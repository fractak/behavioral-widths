from collections import Counter
import numpy as np
BETA=(0.,500.,1000.)
EPS=(0.,1e-5,5e-5,1e-4,1e-3)
def require(ok,msg):
    if not ok:raise ValueError(msg)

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
