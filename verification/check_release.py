"""Reconcile the exported same-server fresh report, not the raw GPU workspace."""
import json
import math
from pathlib import Path
from behavioral_widths.report import load, summaries, reaggregate, require
from behavioral_widths.workflow import verify_sources
ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    p = root/'validation/fresh_reproduction'
    sources=verify_sources(root)
    recorded=summaries(root)
    ref=reaggregate(recorded,load(root/'configs/v70_manifest.json'))
    actual=load(p/'report.json')
    require(actual.pop('input_kind')=='workspace','not fresh report')
    require(load(p/'comparison.json')['differences']==[],'reported aggregate differences')
    tables={k:{a:v[a] for a in ('groups','counts','matched_comparison') if a in v} for k,v in recorded.items()}
    require(tables==load(p/'tables.json'),'fresh group tables differ')
    differences=[]
    def walk(a,b,key=''):
        if isinstance(a,dict) and isinstance(b,dict):
            require(a.keys()==b.keys(),'keys differ: '+key)
            for k in a: walk(a[k],b[k],key+'/'+k)
        elif isinstance(a,list) and isinstance(b,list):
            require(len(a)==len(b),'list length differs: '+key)
            for i,(x,y) in enumerate(zip(a,b)): walk(x,y,key+'/'+str(i))
        elif a!=b:
            # Pilot-only last-bit arithmetic across CPU environments; no tolerance for principal results.
            require(key.startswith('/optimization/') and type(a) is float and type(b) is float and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15),'difference: '+key)
            differences.append({'path':key,'reference':a,'fresh':b})
    walk(ref,actual)
    cert=load(p/'independent_certificates.json')
    prior=load(root/'validation/independent_certificates.json')
    require(set(cert['contexts'])==set(prior['contexts'])=={'000','001','005','006','007','013','015'},'selected contexts')
    positive=[];checks=uppers=0; arithmetic_differences=[]
    for key,c in cert['contexts'].items():
        require(set(c['arms'])=={'sphere','recentered'},'arms')
        for arm,v in c['arms'].items():
            o=prior['contexts'][key]['arms'][arm]
            for name in ('zero_excluded','eps001_excluded'):
                require(v[name]==o[name],'binary exclusion differs');checks+=1
            require(v['upper5'] is True and o['upper5'] is True,'upper check');uppers+=1
            for name in ('q_int','q_at_001_int','raw_lower'):
                if v[name]!=o[name]:
                    # Explicitly record the observed one-unit zero-tolerance witness difference.
                    require((key,arm)==('006','recentered') and ((name=='q_int' and v[name]-o[name]==1) or (name=='raw_lower' and abs(v[name]-o[name])<3e-15)), 'unexpected arithmetic margin difference '+key+'/'+arm+'/'+name)
                    arithmetic_differences.append({'context':key,'arm':arm,'field':name,'reference':o[name],'fresh':v[name]})
            if v['eps001_excluded']:positive.append('llama/'+key)
    require(sorted(positive)==sorted(actual['positive_contexts']),'positive identities')
    return {'scope':'exported report and selected arithmetic receipts; no raw inference',**sources,'group_tables_match':True,'pilot_only_roundoff':differences,'selected_exclusion_checks':checks,'upper_checks':uppers,'arithmetic_differences':arithmetic_differences,'positive_contexts':sorted(positive)}

if __name__=='__main__': print(json.dumps(check(),indent=2))
