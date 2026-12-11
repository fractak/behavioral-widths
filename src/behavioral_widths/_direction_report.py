from collections import Counter
import numpy as np
ARMS=("guided","random","donor_pca")

def counts(rows):
    out={}
    for fam in ('llama','qwen','all'):
        for task in ('ioi','subtraction','all'):
            a=[v for k,v in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or task==v['task'])];b=[v for v in a if v['status']=='ok']
            out[f'{fam}/{task}']=dict(observed=len(a),matched=len(b),arms={k:dict(primary_excludes4=sum(v['arms'][k]['gains']['500.0']['rank4_excluded'] for v in b),primary_exact5=sum(v['arms'][k]['gains']['500.0']['exact5'] for v in b),primary_eps001=sum(v['arms'][k]['gains']['500.0']['direct']['0.001'] for v in b),median_diameter=None if not b else float(np.median([v['arms'][k]['diameter_lower'] for v in b])),median_k0_lower=None if not b else float(np.median([v['arms'][k]['gains']['500.0']['k0_pair_lower'] for v in b])),robust_reversal_contexts=sum(v['arms'][k]['robust_pair_reversals']>0 for v in b)) for k in ARMS})
    return out
