"""Reaggregate recorded paper outputs without model-runtime imports."""
import json, csv, statistics, hashlib
from pathlib import Path
from collections import Counter
from itertools import permutations
from ._prospective_report import counts
from ._representation_report import summary as rep_summary
from ._behavior_report import aggregate as behavior_aggregate
from ._metric_report import counts as metric_counts
from ._direction_report import counts as direction_counts
from ._dose_report import counts as dose_counts
from ._boundary_report import counts as boundary_counts

RUNS={'nested':'v63_batch_67','physical':'v65_logits_67','metric':'v66_metric_67','direction':'v67_controls_67','dose':'v68_dose_67','boundary':'v69_boundary_67','prospective':'v70_prospective_67','gram':'v70_gram_audit_67','representation':'v71_repbenchmark_67','behavior':'v72_behavior_67','optimization':'v71_socp_pilot_67'}

def load(p): return json.loads(Path(p).read_text())
def require(v,msg):
    if not v: raise ValueError(msg)
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def summaries(root, workspace=None):
    root=Path(root); out={}
    for k,run in RUNS.items():out[k]=load(Path(workspace)/'runs'/run/'summary.json' if workspace else root/'data/reference'/f'{k}.json')
    out['arithmetic']=load(Path(workspace)/'runs/v64_arithmetic_audit.json' if workspace else root/'data/reference/arithmetic.json')
    return out

def reaggregate(d,manifest,allow_ineligible_pilot=False):
    n=d['nested']; require(n['complete'] and len(n['rows'])==64,'nested completeness'); ng=[]
    for f in ('llama','qwen','all'):
        for t in ('ioi','subtraction','all'):
            rr=[r for r in n['rows'] if (f=='all' or f==r['family']) and (t=='all' or t==r['task'])];ok=[r for r in rr if r['status']=='ok'];done=[r for r in rr if r['status']!='pending'];ng.append(dict(family=f,task=t,planned=len(rr),observed=len(done),completed=len(ok),primary=sum(r['primary_strict'] is True for r in rr),harder=sum(r['harder_strict'] is True for r in rr),statuses=dict(Counter(r['status'] for r in rr)),forwards=sum(r['forwards'] or 0 for r in rr),gradients=sum(r['gradients'] or 0 for r in rr),pairs4=sum(r['pairs4'] or 0 for r in rr),pairs5=sum(r['pairs5'] or 0 for r in rr)))
    require(ng==n['groups'],'nested groups differ')
    v=d['prospective'];require(v['complete'] and len(v['rows'])==64,'prospective completeness');pg={}
    for f in ('llama','qwen','all'):
        for t in ('ioi','subtraction','all'):
            rr=[r for k,r in v['rows'].items() if (f=='all' or k.startswith(f+'/')) and (t=='all' or r['task']==t)];planned=sum(1 for ff in ('llama','qwen') for s in manifest['specs'] if (f=='all' or ff==f) and (t=='all' or s['task']==t));pg[f+'/'+t]=counts(rr,planned)
    require(pg==v['groups'],'prospective groups differ')
    g=d['gram']; require(g['complete'] and len(g['rows'])==128,'gram completeness'); gram={}
    for ep in ('0.0','0.0001','0.001'):
        tab=Counter()
        for key,r in g['rows'].items():
            if r['status']!='ok':continue
            a=r['tolerances'][ep];ctx,arm=key.rsplit('/',1);require(a['topology_excluded']==v['rows'][ctx]['arms'][arm]['gains']['fixed_500']['direct'][ep],'gram topology linkage');t=a['topology_excluded'];b=a['local'] or a['global_compression'];tab.update(['completed','both' if t and b else 'topology_only' if t else 'gram_only' if b else 'neither']);tab['local']+=int(a['local']);tab['global_compression']+=int(a['global_compression']);tab['all_rank_pair_contradiction']+=int(a['status']=='all_rank_pair_contradiction')
        gram[ep]=dict(tab)
    require(gram==g['counts'],'gram counts differ')
    for key in ('representation','behavior'):
        require(d[key]['complete'] and len(d[key]['rows'])==64,key+' completeness')
    rep=rep_summary(d['representation']['rows']);beh,matched=behavior_aggregate(d['behavior']['rows']);require(rep==d['representation']['groups'],'representation aggregate differs');require(beh==d['behavior']['groups'] and matched==d['behavior']['matched_comparison'],'behavior aggregate differs')
    for key,fn in [('metric',metric_counts),('direction',direction_counts),('dose',dose_counts),('boundary',boundary_counts)]:
        require(d[key]['complete'] and fn(d[key]['rows'])==d[key]['counts'],key+' aggregate differs')
    ph=[v for v in d['physical']['rows'].values() if v['status']=='ok'];require(len(d['physical']['rows'])==64 and all(x['arithmetic_inputs_verified'] and x['endpoint_logit_replay'] for x in ph),'physical replay records')
    physical={'completed':len(ph),'distinct_SAE_checks':sum(x['distinct_SAE_checks'] for x in ph),'code_failures':sum(x['code_failures'] for x in ph),'strict_by_beta':{b:sum(x['gains'][b]['strict_increase'] for x in ph) for b in ('0.0','500.0','1000.0')}}
    pilot=d['optimization'];require(pilot['complete'] and len(pilot['rows'])==8,'pilot completeness');rr=[];old=new=0
    for k,r in pilot['rows'].items():
        if allow_ineligible_pilot and r['status']=='ineligible':continue
        a=r['representations'];require(r['status']=='ok' and r['states']==32 and len(a)==12,'pilot row')
        for b in a.values():require(0<=b['old_lower']<=b['lower']<=b['upper']<=b['old_upper'],'pilot nesting')
        x={(i,j) for i,j in permutations(a,2) if a[i]['old_upper']<a[j]['old_lower']};y={(i,j) for i,j in permutations(a,2) if a[i]['upper']<a[j]['lower']};require(x==set(map(tuple,r['old_order'])) and y==set(map(tuple,r['new_order'])) and x<=y,'pilot order');old+=len(x);new+=len(y);rr.extend(a.values())
    non=[r for r in rr if r['old_upper']>0];w=[sum(r[p+'upper']-r[p+'lower'] for r in non) for p in ('old_','')]
    pos=[k for k,r in v['rows'].items() if r.get('arms',{}).get('recentered',{}).get('gains',{}).get('fixed_500',{}).get('direct',{}).get('0.001') and r['arms']['recentered']['gains']['fixed_500']['upper_dimension']==5]
    return {'scope':'aggregation of recorded summary rows; not raw certificate replay or inference','nested':ng[-1],'prospective':pg['all/all'],'positive_contexts':pos,'gram':gram,'representation':{'fiber_sae':rep['fiber/all/all']['representations']['sae']['gains']['2.0'],'neutral_sae':rep['neutral/all/all']['representations']['sae']['gains']['2.0']},'behavior':{'matched':matched,'guided_correct_probability':beh['matched_guided/all/all/all']['representations']['sae']['metrics']['correct_prob']['2.0'],'decisions_guided':beh['matched_guided/all/all/all']['decisions'],'decisions_random':beh['matched_random/all/all/all']['decisions']},'optimization':{'eligible_contexts':sum(r['status']=='ok' for r in pilot['rows'].values()),'instances':len(rr),'nontrivial':len(non),'widths':w,'reduction_percent':100*(1-w[1]/w[0]) if w[0] else None,'orders':[old,new]},'physical':physical,'other_recorded_stages':{k:{'rows':len(d[k]['rows']),'counts':d[k].get('counts')} for k in ('arithmetic','physical','metric','direction','dose','boundary')}}

def generate(root,output,workspace=None):
    root=Path(root); output=Path(output);output.mkdir(parents=True,exist_ok=True)
    data=summaries(root,workspace);report=reaggregate(data,load(root/'configs/v70_manifest.json'),allow_ineligible_pilot=bool(workspace));report['input_kind']='workspace' if workspace else 'recorded reference'
    # Full per-stage group tables, including secondary reported ablations.
    groups={k:{a:v[a] for a in ('groups','counts','matched_comparison') if a in v} for k,v in data.items()}
    (output/'tables.json').write_text(json.dumps(groups,indent=2,allow_nan=False)+'\n')
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'headline.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['quantity','value','scope']);w.writerows([['nested_primary',report['nested']['primary'],'of 64 planned'],['prospective_positive',len(report['positive_contexts']),'of 64 planned'],['gram_topology_only_zero',report['gram']['0.0'].get('topology_only',0),'of 118 complete panels'],['guided_sae_correct_probability_wins',report['behavior']['matched']['correct_prob']['sae_paired']['guided_larger'],'of 60 matched pairs'],['guided_probability_lower_median_percentage_points',100*report['behavior']['guided_correct_probability']['median_lower'],'K=2 reference gain'],['optimization_width_reduction_percent',report['optimization']['reduction_percent'],'fixed 32-state subsets']])
    if workspace:
        ref=reaggregate(summaries(root),load(root/'configs/v70_manifest.json'))
        differences=[]
        def compare(a,b,path=''):
            if isinstance(a,dict) and isinstance(b,dict):
                for k in sorted(set(a)|set(b)):
                    if k not in a or k not in b:differences.append({'path':path+'/'+k,'reference':a.get(k),'workspace':b.get(k),'missing':True})
                    elif k!='seconds':compare(a[k],b[k],path+'/'+k)
            elif a!=b:differences.append({'path':path,'reference':a,'workspace':b})
        compare(ref,{k:v for k,v in report.items() if k!='input_kind'},'/headlines')
        ref_tables={k:{a:v[a] for a in ('groups','counts','matched_comparison') if a in v} for k,v in summaries(root).items()}
        compare(ref_tables,groups,'/tables')
        (output/'comparison.json').write_text(json.dumps({'scope':'exact comparison of headline and group-table aggregates; timing excluded; no tolerance acceptance implied','differences':differences},indent=2,allow_nan=False)+'\n')
    return report
