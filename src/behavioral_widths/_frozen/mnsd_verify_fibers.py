"""Independent replay of v26 witnesses; quantized-code and context transport audit.
No optimization, no new model/SAE. Quantized equality is not continuous equality.
"""
import argparse, hashlib, json, itertools
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic, text, NAMES, PLACES, ITEMS, TEMPLATES
from mnsd_topk import support


def choose(panel,method,criterion):
    r=panel['results'][method]; cells=r['cells'] if method in ('path','random') else [r]
    field='best_decision' if criterion=='decision' else 'best'
    good=[(j,c[field]) for j,c in enumerate(cells) if c.get(field) is not None and c[field]['valid'] and c[field]['distinct']]
    return max(good,key=lambda a:a[1]['clearance' if criterion=='decision' else 'gap']) if good else None


def clearance(m):return float(min(max(m),-min(m)))


def bound_dot(h,wmax,bmax):
    # Conservative scalar envelope for standard binary64 multiply/add dot products.
    # Uses max weight magnitude and the activation L1 norm, with a factor-two
    # guard for arithmetic in the envelope itself.
    d=len(h); u=2.**-53; gamma=(2*d+4)*u/(1-(2*d+4)*u)
    return float(2*gamma*(wmax*float(np.sum(np.abs(h),dtype=np.float64))+bmax+1.))


def robust_support(z,k,err):
    S=support(z,k); other=np.ones(len(z),bool);other[S]=False
    gap=float(z[S].min()-z[other].max()) if other.any() else float('inf')
    return S,bool((not other.any() or Fraction(float(z[S].min()))-Fraction(float(z[other].max()))>2*Fraction(err)) and z[S].min()>err),gap


def bins(z1,z2,S1,S2,e1,e2,steps):
    # Fixed mid-tread quantization (origin zero, round to nearest via floor).
    # Support is included in the representation. Require intervals to fit bins,
    # so ties/uncertain boundaries are never counted as a certificate.
    out={}
    for q in steps:
        if set(S1)!=set(S2):out[str(q)]=False;continue
        S=np.sort(S1); allbins=[]
        step=Fraction(str(q)); half=Fraction(1,2)
        for z,e in [(z1,e1),(z2,e2)]:
            # Exact rational bin arithmetic on the conditional FP64 enclosures.
            pad=Fraction(e)
            lo=[];hi=[]
            for v in z[S]:
                t=Fraction(float(v));lo.append(((t-pad)/step+half).__floor__());hi.append(((t+pad)/step+half).__floor__())
            allbins.append((lo,hi))
        (a,b),(c,d)=allbins
        out[str(q)]=bool(a==b and c==d and a==c)
    return out


def identify(prompt):
    # Recover original template, names and role from generated text only.
    # All words in the finite dictionary are single whitespace-delimited words.
    import re
    for ti,t in enumerate(TEMPLATES):
        pat=re.escape(t)
        for k in ('a','b','s','p','i'):pat=pat.replace(re.escape('{'+k+'}'),f'(?P<{k}>[^ ]+)')
        m=re.fullmatch(pat,prompt)
        if m:
            v=m.groupdict(); a,b=v['a'],v['b']
            if a in NAMES and b in NAMES and a!=b and v['s'] in (a,b):
                return (a,b,ti,1-(a,b).index(v['s']))
    raise ValueError('unrecognized v26 prompt: '+prompt)


def contexts(prompt,donors,lm,ab,n,seed):
    e=identify(prompt); excluded={prompt}|{d['text'] for d in donors};rng=np.random.default_rng(seed)
    pool=[text(e,p,i) for p in PLACES for i in ITEMS];rng.shuffle(pool);out=[]
    for t in pool:
        if t in excluded or len(lm.ids(t))!=len(lm.ids(prompt)):continue
        if [lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]!=ab:continue
        out.append(t)
        if len(out)>=n:break
    return out if n else []


def code_check(enc,h1,h2,steps,wmax,bmax):
    z1,z2=enc.encode(h1),enc.encode(h2); e1,e2=bound_dot(h1,wmax,bmax),bound_dot(h2,wmax,bmax)
    S1,r1,g1=robust_support(z1,enc.k,e1);S2,r2,g2=robust_support(z2,enc.k,e2)
    dec,mx,l2=enc.decoded_diff(z1,z2,S1,S2)
    same=set(S1)==set(S2); quant=bins(z1,z2,S1,S2,e1,e2,steps) if r1 and r2 else {str(q):False for q in steps}
    # Conservative norm bound conditional on ordinary FP64 dot arithmetic.
    eps=float(l2+np.sqrt(len(np.union1d(S1,S2)))*(e1+e2)) if r1 and r2 else None
    return dict(same_support=same,robust_support=bool(r1 and r2),support_gaps=[g1,g2],dot_error_envelope=[e1,e2],code_l2=l2,code_max=mx,code_l2_upper=eps,quantized_equal=quant,decoded_l2=float(np.linalg.norm(dec))),dec


def run(a):
    src=json.loads(Path(a.source).read_text()); cfg=src['settings'];
    if not src.get('complete'):raise ValueError('source run not complete')
    if cfg['dtype']!='fp32' or cfg['family']!='qwen':raise ValueError('expected FP32 Qwen v26 run')
    if not a.allow_config_mismatch:
        for path,key in [(a.model,'model_config_sha256'),(a.sae,'sae_config_sha256')]:
            if hashlib.sha256((Path(path)/'config.json').read_bytes()).hexdigest()!=cfg[key]:raise ValueError('config hash mismatch: '+path)
    torch.manual_seed(cfg['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=cfg['layer']));enc=Encoder(a.sae,cfg['layer'],a.device)
    wmax=float(enc.W.abs().max().item());bmax=float(enc.b.abs().max().item());output=Path(a.output)
    settings={k:v for k,v in vars(a).items() if k not in ('output','resume')};settings['source_sha256']=hashlib.sha256(Path(a.source).read_bytes()).hexdigest();settings['torch']=torch.__version__
    data={'settings':settings,'anchors':[]}
    if output.exists():
        if not a.resume:raise FileExistsError('use --resume or new name')
        data=json.loads(output.read_text())
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
    for r in src['anchors']:
        if r['index']<a.skip_first:continue
        if any(q['index']==r['index'] for q in data['anchors']):continue
        rec={'index':r['index'],'text':r['text'],'panels':{}};t=r['text'];ab=r['tokens'];h,f,_,_=lm.run(t,ab);h=h.astype(float)
        rec['clean_margin']=f;rec['clean_replay_error']=abs(f-r['clean_margin'])
        if rec['clean_replay_error']>a.replay_tol:raise RuntimeError('clean replay mismatch')
        for domain,p in r['panels'].items():
            if domain not in a.domains or p['status']!='ok':continue
            D=[];donor_err=[]
            for d in p['donors']:
                hd,fd,_,_=lm.run(d['text'],ab);D.append(hd.astype(float)-h);donor_err.append(abs(fd-d['margin']))
            D=np.asarray(D);cost=np.linalg.norm(D,axis=1);cap=p['cap'];rho=cfg['rho']
            if max(donor_err)>a.replay_tol:raise RuntimeError('donor replay mismatch')
            panel={'max_donor_margin_error':max(donor_err),'witnesses':[]};rec['panels'][domain]=panel
            for method,crit in itertools.product(a.methods,a.criteria):
                selected=choose(p,method,crit)
                if selected is None:continue
                j,w=selected;x,y=np.asarray(w['x']),np.asarray(w['y']);targets=[h+x@D,h+y@D]
                # Replay twice in both orders to measure numerical repeatability.
                h1,m1,_,_=lm.run(t,ab,targets[0]);h2,m2,_,_=lm.run(t,ab,targets[1]);r2,m2b,_,_=lm.run(t,ab,targets[1]);r1,m1b,_,_=lm.run(t,ab,targets[0]);h1,h2=h1.astype(float),h2.astype(float)
                info,dec=code_check(enc,h1,h2,a.steps,wmax,bmax);pair_gap=abs(m1-m2);repeat=max(abs(m1-m1b),abs(m2-m2b));err=max(abs(m1-w['margins'][0]),abs(m2-w['margins'][1]));dist=float(np.linalg.norm(h1-h2));eps=info['code_l2_upper']
                ok=bool(min(x.min(),y.min())>=-1e-7 and max(x.sum(),y.sum())<=rho+1e-7 and max(cost@x,cost@y)<=cap+1e-6*max(1.,cap) and max(np.linalg.norm(h1-h),np.linalg.norm(h2-h))<=cap+1e-5*max(1.,cap))
                numerical_valid=bool(info['same_support'] and info['code_l2']<=a.code_tol and dist>1e-5 and ok and err<=a.replay_tol and repeat<=a.replay_tol and np.array_equal(h1,r1) and np.array_equal(h2,r2))
                preserved=bool(numerical_valid and info['robust_support'] and eps is not None and eps<=a.code_tol)
                # Exact algebra: h1-h2 = decoder difference + residual difference.
                # Centered synthetic controls isolate each difference, NOT a causal additive decomposition.
                mid=(h1+h2)/2;residual=h1-h2-dec; split={}
                for name,v in [('decoded_only',dec),('residual_only',residual)]:
                    u,ma,_,_=lm.run(t,ab,mid+v/2);vv,mb,_,_=lm.run(t,ab,mid-v/2)
                    ci,_=code_check(enc,u,vv,a.steps,wmax,bmax);split[name]={'margins':[ma,mb],'gap':abs(ma-mb),'clearance':clearance([ma,mb]),'code_l2':ci['code_l2'],'same_support':ci['same_support']}
                ct=[]
                for q in contexts(t,[d for pp in r['panels'].values() for d in pp.get('donors',[])],lm,ab,a.contexts,np.random.SeedSequence([cfg['seed'],r['index'],91])):
                    hc,fc,_,_=lm.run(q,ab);u,ma,_,_=lm.run(q,ab,h1);vv,mb,_,_=lm.run(q,ab,h2)
                    # Exact same patched vectors must be observed; new contexts are not donor-hull constrained.
                    same=bool(np.array_equal(u,h1) and np.array_equal(vv,h2));ct.append({'text':q,'clean_margin':fc,'margins':[ma,mb],'clearance':clearance([ma,mb]),'gap':abs(ma-mb),'same_states':same,'displacements':[float(np.linalg.norm(h1-hc)),float(np.linalg.norm(h2-hc))]})
                result=dict(method=method,criterion=crit,cell=j,stored_margins=w['margins'],margins=[m1,m2],gap=pair_gap,clearance=clearance([m1,m2]),repeat_error=repeat,replay_error=err,valid=preserved,numerical_valid=numerical_valid,budget_ok=ok,activation_distance=dist,residual_l2=float(np.linalg.norm(residual)),lipschitz_lower=pair_gap/eps if eps is not None and eps>0 else None,split=split,contexts=ct,**info)
                # Lower bound for arbitrary decoder of exact shared *quantized* code, same context.
                result['quantized_decoder_error_lower']={k:pair_gap/2 if preserved and v else None for k,v in info['quantized_equal'].items()}
                panel['witnesses'].append(result)
        data['anchors'].append(rec);atomic(output,data);print('verified anchor',r['index'],flush=True)
    data['complete']=True;data['peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None;atomic(output,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--device',default='cuda');p.add_argument('--domains',nargs='+',choices=['same','contrast'],default=['contrast']);p.add_argument('--methods',nargs='+',choices=['anchor','path','random'],default=['path','random']);p.add_argument('--criteria',nargs='+',choices=['decision','gap'],default=['decision','gap']);p.add_argument('--contexts',type=int,default=8);p.add_argument('--skip-first',type=int,default=0);p.add_argument('--steps',nargs='+',type=float,default=[1e-4,1e-3,1e-2]);p.add_argument('--code-tol',type=float,default=1e-5);p.add_argument('--replay-tol',type=float,default=1e-4);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--allow-config-mismatch',action='store_true');a=p.parse_args()
    if min(a.contexts,a.skip_first)<0 or any(q<=0 for q in a.steps):p.error('invalid context count or bin width')
    run(a)
if __name__=='__main__':main()
