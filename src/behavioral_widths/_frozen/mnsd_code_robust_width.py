"""v57: finite universal width with continuous SAE-code leakage. CPU only.
Uses historical certified distances, not new model measurements.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from mnsd_metric_certificate import (helmert, direct_matrix, metric_eval, check_lower,
    critical_bracket, GUARD)

SEED=67
FACTORS=(2.,3.)
BETAS=(0.,1.,10.,100.,1000.,10000.)
CAP=65536.
STEPS=18
PROTOCOL='v57-continuous-code-robust-width'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pair_arrays(base,arm,radius,L0,tol=1e-5):
    """Return actual cross-output distances and conservative code distances.
    Output normalized by r L0; code distances normalized by r. B normalized by r^2.
    Each endpoint was checked against the SAME frozen center in v53/55/56.
    """
    if not(np.isfinite(radius) and radius>0 and np.isfinite(L0) and L0>0):raise ValueError('invalid normalization')
    if base['radius']!=radius or base['intrinsic']!=L0 or len(base['tokens'])!=16:raise ValueError('base mismatch')
    rows=base['panel']+arm['records'];H=helmert(16);Y=[];ref=[];pair=[];hashes=[]
    for p in rows:
        v=np.asarray(p['logits'],float);b=np.asarray(p['ref_bounds'],float);c=float(p['code_upper']);hh=p['state_hashes']
        if v.shape!=(2,16) or not np.isfinite(v).all() or b.shape!=(2,) or not np.isfinite(b).all() or np.any(b<0) or np.any(b>tol/2) or not 0<=c<=tol or p['repeat_error']!=0 or len(hh)!=2 or len(set(hh))!=2:raise ValueError('invalid historical code or replay record')
        hashes.extend(hh);Y.extend(v@H.T);ref.extend(b);pair.append(c)
    if len(set(hashes))!=len(hashes):raise ValueError('duplicate endpoint')
    Y=np.asarray(Y);Y=(Y-Y.mean(0))/(radius*L0);ref=np.asarray(ref);pair=np.asarray(pair)
    s=np.asarray(arm['cells'],int);t=s^1;B=np.asarray(arm['B'],float)
    if s.ndim!=2 or s.shape[1]!=4 or s.min()<0 or s.max()>=len(Y) or B.shape!=(len(s),4,4) or not np.isfinite(B).all() or B.min()<0 or not np.allclose(B,B.transpose(0,2,1),atol=1e-12,rtol=0):raise ValueError('bad saved mesh geometry')
    i,j=s[:,:,None],t[:,None,:]
    cross=np.linalg.norm(Y[i]-Y[j],axis=-1)
    # Triangle inequality through the common original-code center. For actual
    # antipodal partners also use their directly certified pair distance.
    leak=ref[i]+ref[j];leak=np.where((i^1)==j,np.minimum(leak,pair[i//2]),leak)/radius
    if not np.isfinite(cross).all() or not np.isfinite(leak).all():raise ValueError('nonfinite normalized distance')
    return cross,B,leak,float(ref.max()),len(Y)

def corrected(cross,leak,beta):
    if not np.isfinite(beta) or beta<0:raise ValueError('bad code gain')
    return np.maximum(cross-beta*leak,0.)

def eval_gain(cross,B,leak,alpha,beta):return metric_eval(corrected(cross,leak,beta),B,alpha,0.)

def lower_eps(cross,B,leak,alpha,beta,e):
    d=corrected(cross,leak,beta)
    return max(0.,float(e['min_lower'])/(4*float(d.max())+GUARD))

def analyze(base,arm,radius,L0,steps=STEPS,factors=FACTORS,betas=BETAS,cap=CAP):
    cross,B,leak,maxref,n=pair_arrays(base,arm,radius,L0)
    hi=arm['rank4_upper_ratio'];out={}
    for alpha in factors:
        def ev(beta):return eval_gain(cross,B,leak,alpha,beta)
        crit=critical_bracket(ev,cap,steps)
        sweep={}
        for beta in betas:
            e=ev(beta);lo=lower_eps(cross,B,leak,alpha,beta,e)
            sweep[str(beta)]=dict(relative_lower=lo,raw_lower=lo*radius*L0,min_lower=e['min_lower'],min_upper=e['min_upper'],exact_rank4=bool(lo>0 and hi is not None and hi<=alpha))
        # beta=0 must recover v55/v56 numerical certificate within tolerance.
        old=arm['bounds'][str(alpha)]['relative_lower']
        if abs(sweep['0.0']['relative_lower']-old)>1e-8:raise ValueError('zero-gain historical bound mismatch')
        out[str(alpha)]=dict(sweep=sweep,critical_beta=crit,old_relative=old)
    return dict(radius=radius,intrinsic=L0,endpoints=n,max_ref_bound=maxref,max_cross_code_bound_over_radius=float(leak.max()),rank4_upper_ratio=hi,factors=out)

def verify_result(base,arm,radius,L0,result,steps=STEPS,cap=CAP):
    cross,B,leak,maxref,n=pair_arrays(base,arm,radius,L0)
    if result['radius']!=radius or result['intrinsic']!=L0 or result['endpoints']!=n or result['rank4_upper_ratio']!=arm['rank4_upper_ratio'] or abs(result['max_cross_code_bound_over_radius']-leak.max())>1e-12 or result['max_ref_bound']!=maxref:raise ValueError('metadata mismatch')
    if set(result['factors'])!={str(f) for f in FACTORS}:raise ValueError('factor mismatch')
    for f,rec in result['factors'].items():
        alpha=float(f);crit=rec['critical_beta'];lo=crit['certified_positive_through'];hi=crit['criterion_nonpositive_at']
        if not 0<=lo<=cap or hi is not None and not lo<=hi<=cap:raise ValueError('invalid critical bracket')
        p=crit.get('positive_witness');q=crit.get('nonpositive_witness')
        if lo>0 and p is None or hi is not None and q is None:raise ValueError('missing witness')
        if p is not None:
            C=direct_matrix(corrected(cross,leak,p['value']),B,alpha,0.)
            z=float(check_lower(C,p['weights']).min())
            if p['value']!=lo or z<=0 or abs(z-p['min_lower'])>1e-8:raise ValueError('invalid positive witness')
        if q is not None:
            C=direct_matrix(corrected(cross,leak,q['value']),B,alpha,0.);w=np.asarray(q['weights']);M=C[q['cell']]
            z=float(w@M@w+GUARD*max(1.,np.max(abs(M))))
            if q['value']!=hi or w.shape!=(4,) or not np.isfinite(w).all() or w.min()<0 or abs(w.sum()-1)>1e-12 or z>0 or abs(z-q['guarded_q'])>1e-8:raise ValueError('invalid nonpositive witness')
        if set(rec['sweep'])!={str(b) for b in BETAS}:raise ValueError('gain sweep mismatch')
        for b,row in rec['sweep'].items():
            beta=float(b);e=eval_gain(cross,B,leak,alpha,beta);ep=lower_eps(cross,B,leak,alpha,beta,e);upper=arm['rank4_upper_ratio'];exact=bool(ep>0 and upper is not None and upper<=alpha)
            if abs(ep-row['relative_lower'])>1e-8 or abs(ep*radius*L0-row['raw_lower'])>1e-10 or abs(e['min_lower']-row['min_lower'])>1e-8 or abs(e['min_upper']-row['min_upper'])>1e-8 or exact!=row['exact_rank4']:raise ValueError('gain sweep mismatch')
        if rec['old_relative']!=arm['bounds'][f]['relative_lower'] or abs(rec['sweep']['0.0']['relative_lower']-rec['old_relative'])>1e-8:raise ValueError('baseline mismatch')

def load_inputs(path,mesh_path=None):
    d=json.loads(Path(path).read_text());s=d['settings'];p=s['protocol']
    if not d.get('complete') or s['seed']!=SEED or s['budget']!=128 or len(d['anchors'])!=4:raise ValueError('expected complete full-budget v55/v56')
    if p=='v56-refinement-replication':
        if mesh_path is not None:raise ValueError('v56 embeds mesh')
        from summarize_refinement_replication import verify
        verify(d);base={r['index']:r.get('base') for r in d['anchors']};policy='surrogate'
    elif p=='v55-adaptive-simplicial-width':
        if mesh_path is None or sha(mesh_path)!=s['mesh_sha256']:raise ValueError('v55 needs exact v53 mesh')
        from summarize_adaptive_width import verify
        m=json.loads(Path(mesh_path).read_text());verify(d,m);base={r['index']:r for r in m['anchors']};policy='adaptive'
    else:raise ValueError('wrong historical protocol')
    for r in d['anchors']:
        if r['status']=='ok' and r['arms'][policy]['new_pairs']!=128:raise ValueError('incomplete refinement arm')
    return d,base,policy

def settings_for(d,path,mesh_path,policy,steps):
    return dict(protocol=PROTOCOL,seed=SEED,family=d['settings']['family'],source_protocol=d['settings']['protocol'],refinement_sha256=sha(path),mesh_sha256=sha(mesh_path) if mesh_path else None,policy=policy,steps=steps,cap=CAP,factors=list(FACTORS),betas=list(BETAS))

def run(a):
    d,base,policy=load_inputs(a.refinement,a.mesh);settings=settings_for(d,a.refinement,a.mesh,policy,a.steps);out=Path(a.output);data=dict(settings=settings,anchors=[])
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume mismatch')
    done={r['index'] for r in data['anchors']}
    for r in d['anchors'][:a.anchors] if a.anchors else d['anchors']:
        if r['index'] in done:continue
        x=dict(index=r['index'],status=r['status'])
        if r['status']=='ok':
            x.update(analyze(base[r['index']],r['arms'][policy],r['radius'],r['intrinsic'],a.steps))
        data['anchors'].append(x);data['complete']=len(data['anchors'])==4;tmp=out.with_suffix(out.suffix+'.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(out)
        print('anchor',r['index'],r['status'],[(f,b['critical_beta']['certified_positive_through'],b['critical_beta']['criterion_nonpositive_at']) for f,b in x.get('factors',{}).items()],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--refinement',required=True);p.add_argument('--mesh');p.add_argument('--output',required=True);p.add_argument('--anchors',type=int,default=0);p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=STEPS);a=p.parse_args()
    if not 0<=a.anchors<=4 or not 1<=a.steps<=30:p.error('bad budget')
    run(a)
if __name__=='__main__':main()
