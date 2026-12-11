from collections import Counter
import numpy as np
DOMAINS=("fiber","neutral","matched_guided","matched_random"); BETAS=(1.,2.,5.,500.); RANKS=(5,8,15)
THRESH={'panel_prob': (0.0001, 0.001, 0.01), 'panel_correct': (0.0001, 0.001, 0.01), 'pair_prob': (0.0001, 0.001, 0.01), 'margin': (0.001, 0.01, 0.1), 'correct_prob': (0.0001, 0.001, 0.01), 'entropy': (0.001, 0.01, 0.1)}
def aggregate(rows):
    groups={}
    for domain in DOMAINS:
        for fam,task,split in [('all','all','all'),('llama','all','all'),('qwen','all','all'),('all','ioi','all'),('all','subtraction','all'),('all','all','heldout'),('llama','all','heldout'),('qwen','all','heldout')]:
            keys=[k for k,r in rows.items() if (fam=='all' or k.startswith(fam+'/')) and (task=='all' or r['task']==task) and (split=='all' or r['split']==split)];rr=[rows[k][domain] for k in keys if domain in rows[k]];ok=[r for r in rr if r['status']=='ok'];g=dict(planned=len(keys),observed=len(rr),completed=len(ok),statuses=dict(Counter(r['status'] for r in rr)),new_forwards=sum(r.get('new_forwards',0)+r.get('reference_forwards',0) for r in rr),decisions={},representations={},paired={})
            for name in ('robust_pair_reversal','robust_candidate_switch','robust_any_top_switch'):
                g['decisions'][name]=dict(tested=sum(name in r['decisions'] for r in ok),positive=sum(r['decisions'].get(name,False) for r in ok))
            g['median_physical_diameter_upper']=float(np.median([r['physical_diameter_upper'] for r in ok])) if ok else None
            g['outputs']={}
            for target in THRESH:
                os=[r['output_stats'][target] for r in ok if target in r['output_stats']]
                if os:g['outputs'][target]=dict(n=len(os),median_range_lower=float(np.median([x['range_lower'] for x in os])),max_range_lower=max(x['range_lower'] for x in os))
            for name in sorted({n for r in ok for n in r['representations']}):
                rs=[r['representations'][name] for r in ok if name in r['representations']];q=dict(completed=len(rs),metrics={},topology={},robust_margin_conflict=sum(s['robust_margin_conflict'] for s in rs))
                for target in THRESH:
                    ms=[s['metrics'][target] for s in rs if target in s['metrics']]
                    if not ms:continue
                    q['metrics'][target]={}
                    for beta in BETAS:
                        gg=[s['gains'][str(beta)] for s in ms];q['metrics'][target][str(beta)]=dict(median_lower=float(np.median([x['lower'] for x in gg])),median_upper=float(np.median([x['upper'] for x in gg])),exact_zero=sum(x['exact_zero'] for x in gg),thresholds={str(e):dict(insufficient=sum(x['lower']>e for x in gg),sufficient=sum(x['upper']<=e for x in gg)) for e in THRESH[target]})
                for beta in (2.,500.):
                    t=[s['topology'][str(beta)] for s in rs if str(beta) in s['topology']]
                    if t:q['topology'][str(beta)]=dict(tested=len(t),excluded={e:sum(a['direct'][e] for a in t) for e in ('0.0','0.001')},exact5={e:sum(a['exact5'][e] for a in t) for e in ('0.0','0.001')},methods=dict(Counter(a['method'] for a in t)))
                g['representations'][name]=q
            # Only prespecified matched-rank comparisons. Unresolved != equal.
            for rank in RANKS:
                comparisons=[(f'{scope}_supervised_{rank}',f'{scope}_{x}_{rank}') for scope in ('local','shared') for x in ('pca','random')]+[(f'local_supervised_{rank}',f'shared_supervised_{rank}')]
                for a,c in comparisons:
                    for target in THRESH:
                        pp=[]
                        for r in ok:
                            s=r['representations'];x=s.get(a,{}).get('metrics',{}).get(target);y=s.get(c,{}).get('metrics',{}).get(target)
                            if x and y:pp.append((x['gains']['2.0'],y['gains']['2.0']))
                        if pp:
                            win=sum(x['upper']<y['lower'] for x,y in pp);loss=sum(y['upper']<x['lower'] for x,y in pp);g['paired'][a+'/'+c+'/'+target]=dict(n=len(pp),a_better=win,b_better=loss,unresolved=len(pp)-win-loss)
            groups['/'.join((domain,fam,task,split))]=g
    paired={}
    for target in THRESH:
        ps=[]
        for r in rows.values():
            a=r.get('matched_guided',{});c=r.get('matched_random',{})
            if a.get('status')==c.get('status')=='ok' and target in a['output_stats'] and target in c['output_stats']:
                ps.append((a['output_stats'][target],c['output_stats'][target],a.get('representations',{}).get('sae',{}),c.get('representations',{}).get('sae',{})))
        if ps:
            p=dict(n=len(ps),guided_larger_range=sum(a['range_lower']>c['range_upper'] for a,c,*_ in ps),random_larger_range=sum(c['range_lower']>a['range_upper'] for a,c,*_ in ps));pp=[(a['metrics'][target]['gains']['2.0'],c['metrics'][target]['gains']['2.0']) for _,_,a,c in ps if a and c];p['sae_paired']=dict(n=len(pp),guided_larger=sum(a['lower']>c['upper'] for a,c in pp),random_larger=sum(c['lower']>a['upper'] for a,c in pp));paired[target]=p
    return groups,paired
