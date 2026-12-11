#!/usr/bin/env python3
"""V70: prospective, paired, frozen V69 recentering confirmation (seed 67)."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse, fcntl, gc, json, time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
import mnsd_batch63 as batch
import mnsd_prospective_width as ref62
import mnsd_boundary69 as geo
import mnsd_dose68 as dose
import mnsd_physical65 as phys
import mnsd_review64 as ar
import mnsd_fullmetric66 as metric
import mnsd_matched67 as controls
from mnsd_sparse_highdim_width import plan, compact_plan
from mnsd_verify_fibers import robust_support
from mnsd_matched_controls import geom_ok
from mnsd_replication import state_hash
from mnsd_finite_modes import ball_geometry
from mnsd_crossmodel_width import encode_state, compare_code

PROTOCOL='v70-prospective-recentering'; TRAIN_SHA='bb07189295c9179af2aecac823358f1e278531360c46bef94ba1a0fca8a9d2a4'
OLD_MANIFEST='8d4c973802811db485d25134507d365d605935ebf843fecc1b522bf343d20c46'
CFG=dict(ref62.CFG); ARMS=('sphere','recentered'); DIM=5; BUDGET=512; EPS=dose.EPS
NIOI=16; NSUB=16; SEED=67; PRIMARY='fixed_500'; TARGET='0.001'; require=dose.require


def select(lms,history,old_pairs,nioi=NIOI,nsub=NSUB):
    """Token-only preflight, exact recorded-text novelty, no model outcomes."""
    specs=[];reject=[];rng=np.random.default_rng(np.random.SeedSequence([67,7001]))
    pairs=[(x,y) for j,x in enumerate(batch.NAMES) for y in batch.NAMES[j+1:]];rng.shuffle(pairs)
    for x,y in pairs:
        if len(specs)==nioi:break
        if rng.integers(2):x,y=y,x
        e=[x,y,int(rng.integers(len(batch.TEMPLATES))),int(rng.integers(2))];p=str(rng.choice(batch.PLACES));i=str(rng.choice(batch.ITEMS));t=batch.text(e,p,i)
        s=dict(index=len(specs),task='ioi',entity=e,place=p,item=i,text=t)
        why='prior_v62_v63_name_pair' if frozenset((x,y)) in old_pairs else 'historical_prompt' if t in history else None
        ab=None;counts=None
        if why is None:
            ab={f:batch.tokens(lms[f],s) for f in batch.FAMILIES}
            if any(v is None for v in ab.values()):why='tokenization'
            else:
                counts={f:batch.donor_token_counts(lms[f],s,ab[f]) for f in batch.FAMILIES}
                if any(min(v)<64 for v in counts.values()):why='donor_token_capacity'
        if why is not None:reject.append(dict(spec=s,reason=why,tokens=ab,counts=counts));continue
        s.update(preflight_tokens=ab,preflight_donor_token_counts=counts);specs.append(s)
    require(len(specs)==nioi,'not enough IOI prompts')
    rng=np.random.default_rng(np.random.SeedSequence([67,7002]));nums=iter(rng.permutation(np.arange(1300,2000)).tolist());order=[]
    while len(order)<nsub:order.extend(rng.permutation(np.arange(1,10)).tolist())
    for ans in order[:nsub]:
        alt=int(rng.choice([v for v in (ans-1,ans+1) if 1<=v<=9]))
        for num in nums:
            t=batch.prompt(num,ans);s=dict(index=len(specs),task='subtraction',num=num,answer=int(ans),competitor=alt,text=t)
            if t in history:reject.append(dict(spec=s,reason='historical_prompt'));continue
            ab={f:batch.tokens(lms[f],s) for f in batch.FAMILIES}
            if any(v is None for v in ab.values()):reject.append(dict(spec=s,reason='tokenization',tokens=ab));continue
            s['preflight_tokens']=ab;specs.append(s);break
        else:raise ValueError('not enough subtraction prompts')
    require(len({s['text'] for s in specs})==nioi+nsub,'cohort duplicate')
    return specs,reject


def versions():
    import scipy,transformers
    return dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,transformers=transformers.__version__)


def hashes():
    return {**batch.code_hashes(),**{Path(x.__file__).name:metric.sha(x.__file__) for x in (geo,dose,phys,ar,metric,controls)},Path(__file__).name:metric.sha(__file__)}


def freeze(a,root):
    from transformers import AutoTokenizer
    old=batch.load(Path(a.prior)/'manifest.json');batch.validate_manifest(old)
    require(old['manifest_sha256']==OLD_MANIFEST,'unexpected v63 cohort')
    require(batch.code_hashes()==old['code_hashes'],'v63 frozen code mismatch')
    tr=Path(a.training)/'summary.json';require(metric.sha(tr)==TRAIN_SHA,'unexpected v69 training summary')
    t=batch.load(tr);require(t['complete'] and t['settings']['script_sha256']==metric.sha(geo.__file__),'v69 script mismatch')
    for name,sha in t['settings']['helper_hashes'].items():require(hashes()[name]==sha,'v69 helper mismatch '+name)
    require(versions()==old['versions'],'use original library versions')
    hist,paths=batch.collect_history(a.history_dir,root);hist.update(s['text'] for s in old['specs']);hist.update(s['text'] for s in ref62.SPECS)
    prior_pairs={frozenset(s['entity'][:2]) for s in old['specs']+ref62.SPECS if s['task']=='ioi'}
    lms={f:batch.TokenizerOnly(AutoTokenizer.from_pretrained(old['identities'][f]['model'],local_files_only=True),f) for f in batch.FAMILIES}
    specs,reject=select(lms,hist,prior_pairs)
    m=dict(protocol=PROTOCOL,seed=SEED,prompt_streams=[7001,7002],training_sha256=TRAIN_SHA,prior_manifest_sha256=OLD_MANIFEST,code_hashes=hashes(),versions=versions(),identities=old['identities'],device=a.device,threads=a.threads,cfg=CFG,dimension=DIM,budget=BUDGET,arms=list(ARMS),eps=list(EPS),primary=dict(L_factor=2.,K_factor=500.,epsilon=.001),specs=specs,preflight_rejections=reject,history_files=paths,history_prompt_count=len(hist),history_prompt_digest=batch.digest(sorted(hist)),scope='new recorded anchor strings; token-only screening; fixed V69 recentering; finite measured domains, not training-data novelty')
    m['manifest_sha256']=batch.digest(m);batch.atomic(root/'manifest.json',m);return m


def validate(m):
    d=dict(m);h=d.pop('manifest_sha256');require(batch.digest(d)==h,'manifest digest')
    require(m['protocol']==PROTOCOL and m['seed']==SEED and m['budget']==BUDGET and m['dimension']==DIM and m['arms']==list(ARMS) and m['eps']==list(EPS) and m['cfg']==CFG and m['primary']==dict(L_factor=2.,K_factor=500.,epsilon=.001) and m['training_sha256']==TRAIN_SHA and m['prior_manifest_sha256']==OLD_MANIFEST,'protocol mismatch')
    s=m['specs'];require([x['index'] for x in s]==list(range(NIOI+NSUB)) and len({x['text'] for x in s})==len(s) and Counter(x['task'] for x in s)=={'ioi':NIOI,'subtraction':NSUB},'cohort mismatch')


def setup_hull(lm,enc,s,ab,h,D,wmax,bmax,family):
    """Unchanged V62 reference construction, without its old nested meshes."""
    cost=np.linalg.norm(D,axis=1);cap=CFG['rho']*CFG['cap_factor']*float(np.median(cost));cfg=dict(CFG,cap=cap)
    c=ref62.centroid(cost,cfg['rho'],cap);center=(h+c@D).astype(np.float32).astype(float);ref=encode_state(enc,center,wmax,bmax);S=ref[2]
    r=dict(status='center_code_uncertain',cap=cap,center_coefficients=c.tolist(),center_hash=state_hash(center),center_support=S.tolist())
    if compare_code(ref,ref,cfg) is None:return r,{}
    z,B=enc.affine(h,D);P=ref62.reachable(D,B[S],c);Q=D.T@P;r['reachable_rank']=Q.shape[1]
    if Q.shape[1]<15 or not np.array_equal(np.sort(S),np.sort(robust_support(z+B@c,enc.k,0.)[0])):r['status']='insufficient_fiber_or_support';return r,{}
    require(np.allclose(Q.T@Q,np.eye(Q.shape[1]),rtol=0,atol=1e-8) and np.max(abs(B[S]@P),initial=0)<=1e-8,'fiber geometry')
    hh,_,tok,vals,J=ref62.vector_jacobian(lm,s['text'],ab,center);require(np.array_equal(hh,center),'center replay')
    _,sv,Vt=np.linalg.svd(J@Q,full_matrices=False)
    if sv[4]<=max(1e-12,1e-10*sv[0]):r.update(status='insufficient_behavioral_rank',spectrum=sv.tolist());return r,{}
    M=P@Vt.T;V=D.T@M;require(np.allclose(V.T@V,np.eye(15),rtol=0,atol=1e-8),'mode geometry')
    r.update(tokens=tok,center_logits=vals.tolist(),spectrum=sv.tolist(),mode_coefficient_directions=M.T.tolist())
    axes=np.array([v for i in range(15) for v in (np.eye(15)[i],-np.eye(15)[i])]);pairs,n,att=ref62.preflight(enc,h,D,c,M,axes,ref62.max_distance(c,M,cost,cfg['rho'],cap),ref,cfg,cost,cap,wmax,bmax,ref62.FRACTIONS);r['reference_attempts']=att
    if pairs is None:r['status']='no_reference_panel';return r,{}
    X,Y,_,rows=ref62.measured(lm,s['text'],tok,J,pairs,axes,cfg['replay_tol']);L0=ref62.intrinsic(X,Y)
    r.update(reference_distance=n,L0=L0)
    if not L0>0:r['status']='zero_reference_sensitivity';return r,{}
    S=np.sort(S);ii=torch.as_tensor(S.copy(),device=enc.W.device);W=enc.W[ii].detach().cpu().double().numpy();DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy()
    r['status']='ok';return r,dict(h=h.tolist(),D=D.tolist(),W=W.tolist(),DE=DE.tolist(),reference=rows,anchor_hash=state_hash(h),donor_state_hashes=[state_hash(h+d) for d in D])


def setup(lm,enc,s,wmax,bmax,family):
    before=lm.calls,lm.grads;r=dict(s,status='tokenization');ab=batch.tokens(lm,s);require(ab==s['preflight_tokens'][family],'tokenizer drift')
    def done(raw):r.update(setup_forwards=lm.calls-before[0],gradients=lm.grads-before[1]);return r,raw
    h,f,_,top=lm.run(s['text'],ab);h=h.astype(float);r.update(candidate_tokens=ab,clean_margin=f,clean_top=top,status='clean_wrong')
    if f<=0 or (s['task']=='subtraction' and top!=ab[0]):return done({})
    hh,ff,_,_=lm.run(s['text'],ab,h);require(np.array_equal(hh,h) and abs(ff-f)<=CFG['replay_tol'],'clean no-op mismatch')
    if s['task']=='ioi':D,ds,counts=ref62.donors_for(lm,s['entity'],s['place'],s['item'],s['text'],ab,h,SimpleNamespace(**CFG),np.random.default_rng(np.random.SeedSequence([67,6201,s['index']])));extra={}
    else:D,ds,counts,extra=ref62.subtraction_donors(lm,s,ab,h)
    r.update(status='insufficient_donors',donors=ds,donor_counts=counts,donor_diagnostics=extra)
    if counts!=[64,64]:return done({})
    out,raw=setup_hull(lm,enc,s,ab,h,D,wmax,bmax,family);r.update(out);return done(raw)


def read_unit(path,link):
    e=batch.load(path);require(e['link']==link and e['sha256']==batch.digest(e['payload']),'unit receipt mismatch '+str(path));return e['payload']


def unit(path,link,fn,verify=None):
    if path.exists():print(' resumed',path.name,flush=True);return read_unit(path,link)
    pending=path.with_suffix('.unverified.json')
    if pending.exists():payload=read_unit(pending,link)
    else:
        s,r=fn();payload=dict(summary=s,raw=r)
        if verify is not None:batch.atomic(pending,dict(link=link,sha256=batch.digest(payload),payload=payload))
    if verify is not None:verify(payload['summary'],payload['raw'])
    batch.atomic(path,dict(link=link,sha256=batch.digest(payload),payload=payload))
    if pending.exists():pending.unlink()
    return payload


def geometry(r,raw):
    h,D,W,DE=map(np.asarray,(raw['h'],raw['D'],raw['W'],raw['DE']));c=np.asarray(r['center_coefficients']);ref=(h+c@D).astype(np.float32).astype(float);M=np.asarray(r['mode_coefficient_directions']).T;sv=np.asarray(r['spectrum']);cost=np.linalg.norm(D,axis=1)
    require(state_hash(h)==raw['anchor_hash'] and [state_hash(h+d) for d in D]==raw['donor_state_hashes'] and state_hash(ref)==r['center_hash'],'stored physical hashes')
    return h,D,W,DE,c,ref,M,sv,cost


def verify_reference(r,raw):
    h,D,W,DE,c,reference,M,sv,cost=geometry(r,raw);X,Y,_=phys.states(raw['reference'],h,D,cost,CFG,r['cap']);Y2,_=ref62.panel_rows(raw['reference']);require(len(X)==30 and ref62.intrinsic(X,Y2)==r['L0'],'reference scale mismatch');return True


def verify_panel(r,raw,s,pr,mesh,eps=EPS):
    """Mandatory second arithmetic pass, using saved integer witness weights.
    Reconstruct physical states from coefficient records; no optimization.
    """
    if s['status']!='ok':return False
    h,D,W,DE,c,reference,M,sv,cost=geometry(r,raw);X,Y,_=phys.states(pr['panel'],h,D,cost,CFG,r['cap']);rad=s['normalization_radius'];center=(h+np.asarray(pr['center'])@D).astype(np.float32).astype(float)
    require(len(X)==2*s['planned_pairs'] and pr['reference_hash']==r['center_hash'] and np.array_equal(np.asarray(pr['decoder_columns']),DE),'panel geometry metadata')
    require(all(0<=p['code_upper']<=CFG['code_tol'] and max(p['ref_bounds'])<=CFG['code_tol']/2 for p in pr['panel']),'code receipt')
    Z=((X-center)/rad)@(D.T@M[:,:mesh['vertices'].shape[1]]);z,e=phys.affine_enclosure(X,reference,W);Hlo,Hhi=phys.squared_interval(X);cells=np.asarray(mesh['cells'],int);i,j=cells[:,:,None],(cells^1)[:,None,:]
    B=phys.B_upper(Hhi,cells,rad);require(np.array_equal(B,pr['B_upper']) and np.array_equal(Z,pr['projected_coordinates']) and np.array_equal(z,pr['active_delta']) and np.array_equal(e,pr['active_error']),'geometry recomputation mismatch')
    Araw=metric.behavior_lower(Y);Rraw=metric.reconstruction_upper(z,e,DE);relative=dose.intrinsic_upper(Y,Hlo);require(relative==s['relative_scale_upper'],'intrinsic scale mismatch')
    _,cross_hi=ar.behavior(Y,i,j)
    for name,(scale0,beta) in dose.stability(r['L0'],relative).items():
        g=s['gains'][name]
        if scale0<=1e-12:require(g['status']=='zero_scale','zero scale');continue
        a,d,_,scale=metric.normalized(Araw,Rraw,Hhi,rad,scale0);A,Dleak=a[i,j],d[i,j];den=ar.up(4*ar.up(cross_hi/ar.down(rad*scale0)).max());w=np.asarray(pr['weights'][name]);C=ar.matrix_int(A,Dleak,B,2.,beta,0.);q=ar.lower(C,w);qmin=int(q.min());lower=max(0.,float(ar.down(ar.down(ar.down(qmin/ar.S)/den)*scale))) if den>0 else 0.
        require(qmin==g['q_int'] and lower==g['raw_lower'] and g['rank_excluded']==(qmin>0),'integer lower mismatch')
        projection=phys.projection_check(Hlo,Y,Z,rad,scale0);require(projection==g['projection'] and g['upper_dimension']==(len(cells[0]) if projection['pass_all'] else None) and g['exact_dimension']==(len(cells[0]) if qmin>0 and projection['pass_all'] else None),'upper mismatch')
        require(g['L']==2*scale0 and g['K']==beta*scale0,'gain mismatch')
        require(set(g['direct'])=={str(t) for t in eps},'epsilon grid mismatch')
        for t in eps:
            if qmin<=0:v=False
            elif t==0:v=True
            else:
                Ce=ar.matrix_int(A,Dleak,B,2.,beta,float(ar.up(t/scale)));qe=q-np.max(C-Ce,axis=(1,2));bad=qe<=0
                if np.any(bad):qe[bad]=np.maximum(qe[bad],ar.lower(Ce[bad],w[bad]))
                v=bool(qe.min()>0)
            require(v==g['direct'][str(t)],'epsilon mismatch')
        pair=dose.bound_pair(Araw,Rraw,Hhi,float(ar.up(2*scale0)),float(ar.up(beta*scale0)));require(all(g[k]==v for k,v in pair.items()),'pair bound mismatch')
    return True


def analyze(lm,enc,r,raw,wmax,bmax,family,folder,link,progress,budget=BUDGET,eps=EPS):
    verify_reference(r,raw);h,D,W,DE,c,reference,M,sv,cost=geometry(r,raw);cfg=dict(CFG,cap=r['cap']);ref=encode_state(enc,reference,wmax,bmax);require(set(ref[2])==set(r['center_support']) and compare_code(ref,ref,cfg) is not None,'reference support replay')
    lift=M[:,:DIM];z,B=enc.affine(h,D);S=np.sort(ref[2]);ii=torch.as_tensor(S.copy(),device=enc.W.device);current_W=enc.W[ii].detach().cpu().double().numpy();current_DE=enc.Wd[ii].detach().cpu().double().numpy().T if family=='llama' else enc.Wd[:,ii].detach().cpu().double().numpy();require(np.array_equal(W,current_W) and np.array_equal(DE,current_DE),'SAE active column drift');require(np.allclose((D.T@M).T@(D.T@M),np.eye(15),atol=1e-8,rtol=0) and np.max(abs(B[S]@M))<=1e-8,'frozen modes')
    ball=ball_geometry(c,lift,z,B,S,cost,cfg['rho'],cfg['cap']);rad=ball['radius'];mesh=plan(sv[:DIM]/r['L0'],budget,margin=1e6);require(len(mesh['vertices'])==2*budget,'mesh budget');mp=compact_plan(mesh);mh=batch.digest(mp);lk=dict(**link,mesh_sha256=mh,budget=budget,eps=list(eps))
    def design():
        designs={};meta={'sphere':dict(status='outside_ball',ball=ball)}
        if rad is not None and .99*rad>5e-6:
            designs['sphere']=[c.tolist(),(.99*rad*mesh['vertices']).tolist()];meta['sphere']=dict(status='ok',radius=.99*rad,ball=ball)
        result,info=geo.center_design(enc,h,D,c,lift,np.ones(DIM),z,B,S,ref,cfg,cost,wmax,bmax,mesh['vertices'],sv[:DIM],mesh['cells'],r['L0']);meta['recentered']=info
        if result is not None:designs['recentered']=[v.tolist() for v in result]
        return dict(metadata=meta,designs=designs),dict(mesh=mp)
    de=unit(folder/'design.json',dict(**lk,stage='design'),design);out=dict(status='reference_eligible',index=r['index'],task=r['task'],L0=r['L0'],clean_margin=r['clean_margin'],setup_forwards=r['setup_forwards'],gradients=r['gradients'],mesh_sha256=mh,design=de['summary']['metadata'],arms={},files={'reference.json':metric.sha(folder/'reference.json'),'design.json':metric.sha(folder/'design.json')})
    for arm in ARMS:
        print(' arm',arm,flush=True);path=folder/(arm+'.json')
        def run():
            if arm not in de['summary']['designs']:return dict(status='design_unavailable',planned_pairs=budget),{}
            cc,P=map(np.asarray,de['summary']['designs'][arm]);a,b=geo.panel_run(lm,enc,r,h,D,cc,lift,P,mesh,ref,reference,cfg,cost,W,DE,wmax,bmax,eps,(1.,) if arm=='sphere' else geo.SHRINK,.99*rad if arm=='sphere' else None)
            return a,b
        def check(a,b):
            if a['status']=='ok':require(verify_panel(r,raw,a,b,mesh,eps),'verification failure')
            a['arithmetic_verified']=a['status']=='ok'
        u=unit(path,dict(**lk,arm=arm,design_sha256=batch.digest(de)),run,check);a=u['summary'];require(a['status']!='ok' or a.get('arithmetic_verified') is True,'missing verification');out['arms'][arm]=a;out['files'][path.name]=metric.sha(path);progress(arm,a['status']);print(' result',a['status'],a.get('gains',{}).get(PRIMARY,{}).get('raw_lower'),flush=True)
    return out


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


def record_link(m,f,s):return dict(manifest_sha256=m['manifest_sha256'],family=f,index=s['index'],spec_sha256=batch.digest(s))


def load_rows(root,m,verify=False):
    rows={}
    for f in batch.FAMILIES:
        for s in m['specs']:
            key=f'{f}/{s["index"]:03d}';folder=root/key;path=folder/'result.json'
            if not path.exists():continue
            lk=record_link(m,f,s);row=read_unit(path,dict(**lk,stage='result'))['summary'];require(row['index']==s['index'] and row['task']==s['task'] and row['text']==s['text'],'record spec mismatch')
            for name,sha in row['files'].items():require(metric.sha(folder/name)==sha,'file digest mismatch '+str(folder/name))
            if verify and row['status']=='reference_eligible':
                rr=read_unit(folder/'reference.json',dict(**lk,stage='reference'));r,raw=rr['summary'],rr['raw'];verify_reference(r,raw);de=batch.load(folder/'design.json')['payload'];mp=de['raw']['mesh'];mesh=dict(vertices=np.asarray(mp['vertices']),cells=mp['cells']);require(batch.digest(mp)==row['mesh_sha256'],'mesh digest mismatch');expected=compact_plan(plan(np.asarray(r['spectrum'])[:DIM]/r['L0'],BUDGET,margin=1e6));require(expected==mp,'topology regeneration mismatch')
                for arm,a in row['arms'].items():
                    pr=batch.load(folder/(arm+'.json'))['payload'];require(pr['summary']==a,'arm summary mismatch')
                    if a['status']=='ok':require(verify_panel(r,raw,a,pr['raw'],mesh),'CPU verification failed')
                print(' verified',key,flush=True)
            rows[key]=row
    return rows


def report(root,m,rows):
    groups={}
    for f in (*batch.FAMILIES,'all'):
        for t in (*batch.TASKS,'all'):
            rr=[r for k,r in rows.items() if (f=='all' or k.startswith(f+'/')) and (t=='all' or r['task']==t)];n=sum(1 for ff in batch.FAMILIES for s in m['specs'] if (f=='all' or ff==f) and (t=='all' or s['task']==t));groups[f+'/'+t]=counts(rr,n)
    g=groups['all/all'];complete=len(rows)==2*len(m['specs']);batch.atomic(root/'summary.json',dict(protocol=PROTOCOL,manifest_sha256=m['manifest_sha256'],training_sha256=TRAIN_SHA,complete=complete,groups=groups,rows=rows));batch.atomic(root/'progress.json',dict(observed=len(rows),planned=2*len(m['specs']),reference_eligible=g['reference_eligible'],completed_panels=sum(v['completed'] for v in g['arms'].values()),primary={k:v['primary_exact'] for k,v in g['arms'].items()},complete=complete));print(' progress',len(rows),'/',2*len(m['specs']),'primary', {k:v['primary_exact'] for k,v in g['arms'].items()},'complete',complete,flush=True)


def run_family(a,root,m,f,rows,remaining):
    todo=[s for s in m['specs'] if f'{f}/{s["index"]:03d}' not in rows];todo=todo[:remaining] if remaining is not None else todo
    if not todo:return 0
    ident=m['identities'][f];model,sae=ident['model'],ident['sae'];require(batch.identity(model,sae,f)==ident,'model identity mismatch');torch.manual_seed(SEED);torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    la=SimpleNamespace(model=model,device=a.device,dtype='fp32',layer=23)
    if f=='llama':enc=batch.EleutherEncoder(sae,a.threads);wmax,bmax=enc.error_parameters();lm=batch.LlamaLM(la);weight=enc.checkpoint_sha
    else:enc=batch.Encoder(sae,23,a.device);wmax=max(float(w.abs().max()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max());lm=batch.LM(la);weight=batch.stream_sha(Path(sae)/'layer23.sae.pt')
    require(weight==ident['sae_weight_sha256'],'loaded SAE mismatch')
    try:
        for s in todo:
            key=f'{f}/{s["index"]:03d}';folder=root/key;folder.mkdir(parents=True,exist_ok=True);lk=record_link(m,f,s);print(' START',key,s['task'],s['text'],flush=True)
            u=unit(folder/'reference.json',dict(**lk,stage='reference'),lambda:setup(lm,enc,s,wmax,bmax,f));r,raw=u['summary'],u['raw']
            def progress(arm,status):batch.atomic(root/'progress.json',dict(observed=len(rows),planned=2*len(m['specs']),current=key,arm=arm,arm_status=status,complete=False));print(' unit',key,arm,status,flush=True)
            if r['status']=='ok':row=analyze(lm,enc,r,raw,wmax,bmax,f,folder,lk,progress)
            else:row=dict(status=r['status'],index=s['index'],task=s['task'],setup_forwards=r['setup_forwards'],gradients=r['gradients'],files={'reference.json':metric.sha(folder/'reference.json')})
            row['text']=s['text'];row['family']=f;unit(folder/'result.json',dict(**lk,stage='result'),lambda:(row,{}));rows[key]=row;report(root,m,rows);del u,r,raw,row;gc.collect()
    finally:
        del lm,enc;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return len(todo)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',default='runs/v70_prospective_67');p.add_argument('--prior',default='runs/v63_batch_67');p.add_argument('--training',default='runs/v69_boundary_67');p.add_argument('--history-dir',default='runs');p.add_argument('--device',default='cuda');p.add_argument('--threads',type=int,default=8);p.add_argument('--limit',type=int,default=0,help='max newly processed contexts in this invocation');p.add_argument('--freeze-only',action='store_true');p.add_argument('--summary-only',action='store_true');p.add_argument('--verify',action='store_true',help='CPU recheck all saved completed panels (requires --summary-only)');a=p.parse_args();require(a.limit>=0 and a.threads>0 and (not a.verify or a.summary_only),'invalid options');root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);mp=root/'manifest.json'
        if mp.exists():m=batch.load(mp)
        else:
            require(not a.summary_only and not any(root.glob('*/*/*.json')),'missing frozen manifest');m=freeze(a,root)
        validate(m);require(hashes()==m['code_hashes'],'frozen source mismatch')
        if not a.summary_only or a.verify:require(versions()==m['versions'] and a.device==m['device'] and a.threads==m['threads'],'frozen runtime mismatch')
        print(' FROZEN MANIFEST',m['manifest_sha256'],'preflight rejections',dict(Counter(x['reason'] for x in m['preflight_rejections'])),flush=True)
        rows=load_rows(root,m,a.verify);report(root,m,rows)
        if a.freeze_only or a.summary_only:return
        remaining=a.limit or None
        for f in batch.FAMILIES:
            n=run_family(a,root,m,f,rows,remaining)
            if remaining is not None:
                remaining-=n
                if remaining==0:break
        report(root,m,rows)

if __name__=='__main__':main()
