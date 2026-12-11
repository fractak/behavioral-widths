from collections import Counter
import numpy as np
DOMAINS=("fiber","neutral"); RANKS=(1,2,4,5,8,15); BETAS=(0.,.5,1.,2.,5.,20.,500.); TOPO_BETAS=(2.,500.); EPS=(0.,.001); PRIMARY_BETA=2.
def summary(rows):
    groups={}
    for domain in DOMAINS:
        for fam in ('llama','qwen','all'):
            for task in ('ioi','subtraction','all'):
                rr=[r[domain] for k,r in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or r['task']==task) and domain in r];good=[r for r in rr if r['status']=='ok'];n=64//(1 if fam=='all' else 2)//(1 if task=='all' else 2);g=dict(planned=n,observed=len(rr),completed=len(good),statuses=dict(Counter(r['status'] for r in rr)),new_forwards=sum(r.get('new_forwards',0) for r in rr),representations={},paired={})
                names=sorted({a for r in good for a in r['representations']})
                for name in names:
                    ss=[r['representations'][name] for r in good if name in r['representations']];ok=[s for s in ss if s['status']=='ok'];q=dict(completed=len(ok),statuses=dict(Counter(s['status'] for s in ss)),gains={},topology={},critical_gain_lower_infinite=sum(s['critical_relative_gain']['lower_infinite'] for s in ok),critical_gain_upper_unbounded=sum(s['critical_relative_gain']['upper_unbounded'] for s in ok))
                    for b in BETAS:
                        k=str(b);gains=[s['gains'][k] for s in ok];q['gains'][k]=dict(median_lower=float(np.median([x['lower'] for x in gains])) if gains else None,median_upper=float(np.median([x['upper'] for x in gains])) if gains else None,excluded_at_001=sum(x['lower']>.001 for x in gains),sufficient_at_001=sum(x['upper']<=.001 for x in gains),exact_zero=sum(x['exact_zero'] for x in gains),all_rank_incompatible=sum(x['all_rank_pair_lower']>0 for x in gains))
                    for b in TOPO_BETAS:
                        k=str(b);gg=[s['topology'][k] for s in ok if k in s['topology']];q['topology'][k]=dict(tested=len(gg),excluded={str(t):sum(a['direct'][str(t)] for a in gg) for t in EPS},exact5={str(t):sum(a['exact5'][str(t)] for a in gg) for t in EPS})
                    g['representations'][name]=q
                # Prespecified comparisons: equal linear rank and SAE versus native-count PCA/random.
                comparisons=[(f'{x}_{rank}',f'{y}_{rank}') for rank in RANKS for x,y in [('supervised','pca'),('supervised','random'),('pca','random')]]
                comparisons.extend(('sae',f'{x}_native') for x in ('pca','random'))
                for a,b in comparisons:
                    for beta in (PRIMARY_BETA,500.):
                        key=str(beta);pairs=[]
                        for r in good:
                            sa=r['representations'].get(a,{});bb=b.replace('native',str(sa.get('rank_budget'))) if b.endswith('_native') else b;sb=r['representations'].get(bb,{})
                            if sa.get('status')==sb.get('status')=='ok':pairs.append((sa['gains'][key],sb['gains'][key]))
                        if pairs:g['paired'][a+'/'+b+'/'+key]=dict(n=len(pairs),a_certified_better=sum(x['upper']<y['lower'] for x,y in pairs),b_certified_better=sum(y['upper']<x['lower'] for x,y in pairs),overlap=sum(not(x['upper']<y['lower'] or y['upper']<x['lower']) for x,y in pairs),median_lower_a_minus_b=float(np.median([x['lower']-y['lower'] for x,y in pairs])))
                groups[domain+'/'+fam+'/'+task]=g
    return groups
