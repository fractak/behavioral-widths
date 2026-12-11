"""Cross-task transfer of the frozen v28 SAE-fiber protocol to subtraction.
Task: three-digit minus three-digit, result 1..9. Prompt ends in a space;
all nine digit continuations must be exactly one token without retokenization.
No tuning on evaluation anchors; separate anchor/donor minuend ranges.
"""
import argparse, hashlib, json, time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic
from mnsd_replication import panel, METHODS, is_budget


def prompt(a,d):
    return f'{a} - {a-d} = '


def digit_tokens(lm,t):
    p=lm.ids(t); ids=[]
    for d in range(1,10):
        q=lm.ids(t+str(d))
        if len(q)!=len(p)+1 or q[:-1]!=p:return None
        ids.append(int(q[-1]))
    return ids if len(set(ids))==9 else None


def specs(seed,n):
    # Balance correct answers approximately and use adjacent competing digits;
    # choose unique minuends, with no dependence on model predictions.
    rng=np.random.default_rng(np.random.SeedSequence([seed,3001])); out=[]
    nums=rng.permutation(np.arange(110,300));
    if n>len(nums):raise ValueError('at most 190 anchors')
    for k,a in enumerate(nums[:n]):
        if k%9==0:ds=rng.permutation(np.arange(1,10))
        d=int(ds[k%9]); alt=int(rng.choice([x for x in (d-1,d+1) if 1<=x<=9]))
        out.append((int(a),d,alt))
    return out


def donor_specs(seed,idx):
    rng=np.random.default_rng(np.random.SeedSequence([seed,3002,idx])); return rng.permutation(np.arange(310,1000)).tolist()


def collect(lm,t,ab,h,d,alt,a,idx):
    # No anchor operand reused as a donor; separate 64 correct-result and
    # 64 competing-result donors. Keep only donors whose full-vocab argmax
    # is their actual answer, not merely the desired binary sign.
    D=[[],[]]; ds=[[],[]]; attempts=[0,0]; skip=Counter(); base=lm.ids(t)
    for num in donor_specs(a.seed,idx):
        for side,result in enumerate((d,alt)):
            if len(D[side])>=a.donors//2:continue
            attempts[side]+=1; q=prompt(num,result); tok=digit_tokens(lm,q)
            if tok is None or len(lm.ids(q))!=len(base) or [tok[d-1],tok[alt-1]]!=ab:
                skip['tokenization']+=1;continue
            hh,m,_,top=lm.run(q,ab)
            if top!=ab[side] or (m<=0 if side==0 else m>=0):skip['clean_wrong']+=1;continue
            D[side].append(hh.astype(float)-h);ds[side].append({'text':q,'minuend':num,'result':result,'margin':m,'role_contrast':bool(side),'top_token':top})
        if all(len(v)==a.donors//2 for v in D):break
    return np.asarray(D[0]+D[1]),ds[0]+ds[1],[len(v) for v in D],attempts,dict(skip)


def topcheck(lm,t,ab,h,D,w):
    if not w or not w['confirmed']:return None
    replay=[lm.run(t,ab,h+np.asarray(w[key])@D) for key in ('x','y')]
    margins=[r[1] for r in replay]; tops=[r[3] for r in replay]
    # Full-vocabulary argmax (not merely best of nine digits).
    expected=[ab[0] if m>0 else ab[1] for m in margins]
    return {'margins':margins,'top_tokens':tops,'both_candidate_top1':bool(all(m!=0 for m in margins) and tops==expected),'repeat_error':max(abs(m-n) for m,n in zip(margins,w['confirmed_margins']))}


def run(a):
    torch.manual_seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=a.model,device=a.device,dtype='fp32',layer=a.layer));enc=Encoder(a.sae,a.layer,a.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    settings={k:v for k,v in vars(a).items() if k not in ('output','resume')};settings.update(task='three_digit_subtraction_single_digit',torch=torch.__version__,model_config_sha256=hashlib.sha256((Path(a.model)/'config.json').read_bytes()).hexdigest(),sae_config_sha256=hashlib.sha256((Path(a.sae)/'config.json').read_bytes()).hexdigest(),anchor_range=[110,299],donor_range=[310,999])
    out=Path(a.output);data={'settings':settings,'anchors':[]};start=time.time()
    if out.exists():
        if not a.resume:raise FileExistsError('use --resume or a new output')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
    for idx,(num,d,alt) in enumerate(specs(a.seed,a.anchors)):
        if idx<len(data['anchors']):continue
        before=(lm.calls,lm.grads);t=prompt(num,d);tok=digit_tokens(lm,t);r={'index':idx,'text':t,'minuend':num,'subtrahend':num-d,'answer':d,'competitor':alt,'status':'tokenization'}
        if tok is not None:
            ab=[tok[d-1],tok[alt-1]];h,f,_,top=lm.run(t,ab);h=h.astype(float);r.update(tokens=ab,clean_margin=f,clean_top1=top==ab[0],clean_top_token=top,status='clean_wrong')
            if f>0 and top==ab[0]:
                hh,ff,g,_=lm.run(t,ab,h,True)
                if not np.array_equal(hh,h) or abs(ff-f)>a.replay_tol or not np.isfinite(g).all():raise RuntimeError('no-op replay failed')
                D,ds,counts,attempts,skip=collect(lm,t,ab,h,d,alt,a,idx);r.update(donors=ds,donor_counts=counts,donor_attempts=attempts,donor_skip=skip,status='insufficient_donors')
                if min(counts)==a.donors//2:
                    r['status']='ok';r['panel']=panel(lm,enc,t,ab,h,f,g,D,a,np.random.default_rng(np.random.SeedSequence([a.seed,3003,idx])),wmax,bmax)
                    r['top_checks']={m:topcheck(lm,t,ab,h,D,r['panel']['best'][m]) for m in METHODS}
        r['forwards']=lm.calls-before[0];r['gradients']=lm.grads-before[1];data['anchors'].append(r);atomic(out,data);print('anchor',idx+1,'/',a.anchors,r['status'],flush=True)
    data.update(complete=True,session_seconds=time.time()-start,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None);atomic(out,data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=67);p.add_argument('--layer',type=int,default=23);p.add_argument('--anchors',type=int,default=24);p.add_argument('--donors',type=int,default=128);p.add_argument('--centers',type=int,default=17);p.add_argument('--cells',type=int,default=4);p.add_argument('--rho',type=float,default=1.);p.add_argument('--cap-factor',type=float,default=1.);p.add_argument('--scales',type=float,nargs='+',default=[1.,.5]);p.add_argument('--q',type=float,default=1e-4);p.add_argument('--code-tol',type=float,default=1e-5);p.add_argument('--tau',type=float,default=.1);p.add_argument('--replay-tol',type=float,default=1e-4);p.add_argument('--max-rounds',type=int,default=128);p.add_argument('--output',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 1<=a.anchors<=190 or a.donors<4 or a.donors%2 or a.donors>1380 or min(a.cells,a.centers)<1 or not 0<a.rho<=1 or min(a.cap_factor,a.q,a.code_tol,a.tau,a.replay_tol)<=0 or any(not 0<s<=1 for s in a.scales):p.error('invalid budget')
    run(a)
if __name__=='__main__':main()
