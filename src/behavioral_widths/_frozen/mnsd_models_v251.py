"""Frozen BF16 text-only probes through native HF model classes, no prior MNSD required."""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import torch
from mnsd_topk import solve,support

MODELS={'qwen':'Qwen/Qwen3.5-9B-Base','llama':'meta-llama/Llama-3.1-8B','gemma':'google/gemma-4-12B'}
SAE='Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50'
NAMES='John Mary James Alice Robert Sarah David Emma Michael Anna William Jane Daniel Laura Thomas Kate George Lisa Richard Susan Paul Helen Mark Emily Steven Julia Peter Nancy Andrew Lucy Charles Grace Joseph Olivia Edward Rachel Henry Amy'.split()
PLACES='store park office school library station garden hotel museum market restaurant theater airport hospital beach'.split()
ITEMS='book bag letter gift ball key ticket phone cup pen box card note map bottle'.split()
TEMPLATES=['When {a} and {b} went to the {p}, {s} gave the {i} to','After {a} and {b} arrived at the {p}, {s} handed the {i} to','While {a} and {b} were at the {p}, {s} passed the {i} to']

def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));tmp.replace(path)

def download(a):
    from huggingface_hub import snapshot_download,model_info
    repo=MODELS[a.family]; root=Path(a.model); root.mkdir(parents=True,exist_ok=True)
    def fetch(repo,root,patterns):
        root=Path(root);root.mkdir(parents=True,exist_ok=True); p=root/'mnsd_download.json'
        rev=json.loads(p.read_text())['revision'] if p.exists() else model_info(repo).sha
        atomic(p,{'repo':repo,'revision':rev}); snapshot_download(repo_id=repo,revision=rev,local_dir=root,allow_patterns=patterns,max_workers=1);print('downloaded',repo,rev,root,flush=True)
    fetch(repo,root,['*.json','*.safetensors','*.model','*.txt','*.jinja','*.tiktoken'])
    if a.family=='qwen' and a.sae:fetch(SAE,Path(a.sae),['config.json',f'layer{a.layer}.sae.pt','README.md'])

def locate(model):
    for path in ['model.language_model.layers','model.layers','language_model.model.layers','language_model.layers','model.language_model.model.layers','model.text_model.layers','model.model.layers','transformer.h']:
        obj=model
        try:
            for k in path.split('.'):obj=getattr(obj,k)
        except AttributeError:continue
        if isinstance(obj,torch.nn.ModuleList) and len(obj):return obj,path
    raise RuntimeError('Cannot identify decoder block list; inspect model architecture, do not guess hook.')

class LM:
    def __init__(self,a):
        from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
        self.device=a.device; self.dtype={'bf16':torch.bfloat16,'fp32':torch.float32}[a.dtype];self.calls=0;self.grads=0
        self.tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        cfg=AutoConfig.from_pretrained(a.model,local_files_only=True)
        cls=AutoModelForImageTextToText if getattr(cfg,'vision_config',None) is not None else AutoModelForCausalLM
        # Some unified multimodal models expose vision via config rather than vision_config.
        if any('ConditionalGeneration' in x for x in (getattr(cfg,'architectures',None) or [])):cls=AutoModelForImageTextToText
        self.model=cls.from_pretrained(a.model,local_files_only=True,dtype=self.dtype,device_map={'':a.device},attn_implementation='eager').eval().requires_grad_(False)
        self.blocks,self.path=locate(self.model); self.layer=a.layer
        if not 0<=a.layer<len(self.blocks):raise ValueError(f'layer {a.layer} outside {len(self.blocks)} blocks')
        print('loaded',type(self.model).__name__,self.path,len(self.blocks),'dtype',self.dtype,flush=True)
    def ids(self,text):return self.tok.encode(text,add_special_tokens=False)
    def continuation(self,text,name):
        p=self.ids(text); q=self.ids(text+' '+name)
        return q[-1] if len(q)==len(p)+1 and q[:-1]==p else None
    def run(self,text,ab,patch=None,grad=False):
        self.calls+=1; self.grads+=int(grad); ids=torch.tensor([self.ids(text)],device=self.device); captured={}; leaf=None
        if patch is not None:leaf=torch.tensor(patch,device=self.device,dtype=torch.float32,requires_grad=grad)
        def hook(mod,inp,out):
            h=out[0] if isinstance(out,tuple) else out
            if not torch.is_tensor(h) or h.ndim!=3:raise RuntimeError('unexpected decoder output')
            if leaf is not None:
                new=leaf.to(h.dtype); h=torch.cat([h[:,:-1,:],new[None,None,:]],dim=1)
                out=(h,)+out[1:] if isinstance(out,tuple) else h
            captured['h']=h[0,-1].detach().float().cpu().numpy().copy();return out
        handle=self.blocks[self.layer].register_forward_hook(hook)
        try:
            with torch.set_grad_enabled(grad):
                out=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
                logits=out.logits[0,-1].float(); m=logits[ab[0]]-logits[ab[1]]
                g=torch.autograd.grad(m,leaf)[0].detach().float().cpu().numpy() if grad else None
                v=float(m.detach()); top=int(logits.detach().argmax())
        finally:handle.remove()
        return captured['h'],v,g,top

class Encoder:
    def __init__(self,path,layer,device):
        path=Path(path); cfg=json.loads((path/'config.json').read_text());
        if cfg.get('hook_point')!='resid_post' or cfg.get('model_type')!='topk_sae':raise ValueError('unexpected SAE configuration')
        self.k=int(cfg['k']); self.device=device; state=torch.load(path/f'layer{layer}.sae.pt',map_location='cpu',weights_only=True)
        self.W=state['W_enc'].to(device,dtype=torch.float64);self.b=state['b_enc'].to(device,dtype=torch.float64);self.Wd=state['W_dec'].to(device,dtype=torch.float32);self.bd=state['b_dec'].to(device,dtype=torch.float32)
        if self.W.shape!=(cfg['d_sae'],cfg['d_model']) or self.Wd.shape!=self.W.T.shape:raise ValueError('SAE dimensions wrong')
    @torch.no_grad()
    def encode(self,h):return (torch.as_tensor(h,device=self.device,dtype=torch.float64)@self.W.T+self.b).cpu().double().numpy()
    @torch.no_grad()
    def affine(self,h,D):
        # Encoder products and LP both use float64.
        z=self.encode(h); B=(self.W@torch.as_tensor(D.T.copy(),device=self.device,dtype=torch.float64)).cpu().double().numpy();return z,B
    @torch.no_grad()
    def decoded_diff(self,z1,z2,s1,s2):
        union=np.union1d(s1,s2); v=np.where(np.isin(union,s1),z1[union],0.)-np.where(np.isin(union,s2),z2[union],0.)
        ii=torch.as_tensor(union,device=self.device); vec=torch.as_tensor(v,device=self.device,dtype=torch.float64)
        return (self.Wd[:,ii].double()@vec).cpu().numpy(),float(np.max(np.abs(v),initial=0)),float(np.linalg.norm(v))
    @torch.no_grad()
    def reconstruction(self,h):
        z=self.encode(h); S=support(z,self.k); ii=torch.as_tensor(S.copy(),device=self.device);v=torch.as_tensor(z[S],device=self.device,dtype=torch.float64); r=self.Wd[:,ii].double()@v+self.bd.double()
        return float(torch.linalg.vector_norm(torch.as_tensor(h,device=self.device,dtype=torch.float64)-r).item()/max(np.linalg.norm(h),1e-12))

def score_errors(x,y,z):
    err=np.abs(np.asarray(x)-np.asarray(y)); z=np.asarray(z)
    return (float(np.max(err,initial=0)),float(np.max(err,initial=0)/max(1.,float(np.max(np.abs(z),initial=0)))),float(np.max(err/np.maximum(1.,np.abs(z)),initial=0)))

def text(e,p,i):
    a,b,t,role=e;return TEMPLATES[t].format(a=a,b=b,s=(a,b)[1-role],p=p,i=i)

def run(a):
    from importlib.metadata import version
    torch.manual_seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(a); rng=np.random.default_rng(a.seed)
    enc=Encoder(a.sae,a.layer,a.device) if a.sae else None
    if enc and a.family!='qwen':raise ValueError('Qwen SAE cannot be applied to other model families')
    if not enc and not a.smoke:raise ValueError('SAE required for audit; use --smoke for architecture validation')
    specs=[]
    for _ in range(a.anchors*50):
        aa,bb=rng.choice(NAMES,2,replace=False);e=(str(aa),str(bb),int(rng.integers(len(TEMPLATES))),int(rng.integers(2)));p=str(rng.choice(PLACES));i=str(rng.choice(ITEMS));t=text(e,p,i);n=(e[0],e[1]);ab=[lm.continuation(t,n[e[3]]),lm.continuation(t,n[1-e[3]])]
        if None not in ab and ab[0]!=ab[1] and t not in [s[3] for s in specs]:specs.append((e,p,i,t,ab))
        if len(specs)==a.anchors:break
    if len(specs)!=a.anchors:raise RuntimeError('insufficient single-token prompt pairs')
    settings={k:v for k,v in vars(a).items() if k not in ('resume','output')}; settings['torch']=torch.__version__;settings['transformers']=version('transformers');settings['hook']=lm.path;settings['model_manifest']=(Path(a.model)/'mnsd_download.json').read_text() if (Path(a.model)/'mnsd_download.json').exists() else None;settings['sae_manifest']=(Path(a.sae)/'mnsd_download.json').read_text() if a.sae and (Path(a.sae)/'mnsd_download.json').exists() else None
    output=Path(a.output); data={'settings':settings,'anchors':[]};
    if a.resume and output.exists():
        data=json.loads(output.read_text());
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
    elif output.exists():raise FileExistsError('output exists; use --resume or new filename')
    for idx,(e,p,i,t,ab) in enumerate(specs):
        if idx<len(data['anchors']):continue
        arng=np.random.default_rng(np.random.SeedSequence([a.seed,idx])); h,f,_,top=lm.run(t,ab); h=h.astype(float); rec={'index':idx,'text':t,'tokens':ab,'clean_margin':f,'clean_top1':top==ab[0],'status':'clean_wrong' if f<=0 else 'ok','results':[]}
        # Null patch verifies exact replay through actual model hook; gradient at FP32 leaf with BF16 forward.
        if idx==0 or (f>0 and enc):
            actual,fp,g,top_p=lm.run(t,ab,h,True); rec.update({'noop_margin_error':abs(fp-f),'noop_hidden_error':float(np.max(np.abs(actual-h))),'gradient_norm':float(np.linalg.norm(g))})
            if not np.isfinite(g).all() or abs(fp-f)>a.noop_tol or np.max(np.abs(actual-h))>1e-6:raise RuntimeError('hook no-op or gradient sanity failure')
        if enc:rec['sae_reconstruction_relative_l2']=enc.reconstruction(h)
        if a.smoke or f<=0:
            data['anchors'].append(rec);atomic(output,data);print('anchor',idx+1,rec['status'],'margin',f,flush=True);continue
        candidates=[(pp,ii) for pp in PLACES for ii in ITEMS if (pp,ii)!=(p,i)];arng.shuffle(candidates);ds=[];donors=[];base_len=len(lm.ids(t))
        for pp,ii in candidates:
            if len(ds)>=a.donors:break
            q=text(e,pp,ii)
            if len(lm.ids(q))!=base_len or [lm.continuation(q,(e[0],e[1])[e[3]]),lm.continuation(q,(e[0],e[1])[1-e[3]])]!=ab:continue
            hd,fd,_,_=lm.run(q,ab)
            if fd>0:ds.append(hd.astype(float)-h);donors.append({'text':q,'margin':fd})
        rec['donors']=donors
        if len(ds)<3:
            rec['status']='insufficient_donors';data['anchors'].append(rec);atomic(output,data);continue
        D=np.array(ds);z,B=enc.affine(h,D);S=support(z,enc.k);cost=np.linalg.norm(D,axis=1); rec['support']=S.tolist(); rec['support_gap']=float(z[S[-1]]-np.max(np.delete(z,S)));rec['donor_rank']=int(np.linalg.matrix_rank(D)); rec['median_donor_l2']=float(np.median(cost));obj=D@g.astype(float)
        def evaluate(sol,sel,rho,cap,lock):
            if 'x' not in sol:return sol
            attempts=[]
            for factor in a.scales:
                x,y=factor*np.asarray(sol['x']),factor*np.asarray(sol['y']); states=[];marg=[];zz=[]
                for v in (x,y):
                    actual,ff,_,_=lm.run(t,ab,h+v@D);states.append(actual.astype(float));marg.append(ff);zz.append(enc.encode(actual))
                sx,sy=[support(v,enc.k) for v in zz];setS=set(S);ss=[set(sx),set(sy)]; stable=[q==setS for q in ss];active=[set(sel).issubset(q) for q in ss]
                fs=[np.where(np.isin(sel,s),v[sel],0.) for s,v in zip((sx,sy),zz)]
                err,rel,coord=score_errors(fs[0],fs[1],z[sel]); decoded,full_err,full_l2=enc.decoded_diff(zz[0],zz[1],sx,sy); actual_diff=states[0]-states[1]; dist=float(np.linalg.norm(actual_diff)); disp=[float(np.linalg.norm(v-h)) for v in states]; cost_ok=max(disp)<=cap+a.disp_tol*max(1.,cap)
                rounding=[float(np.linalg.norm(v-(h+w@D))) for v,w in zip(states,(x,y))]
                gap=abs(marg[0]-marg[1]); valid=bool(all(active) and coord<=a.score_tol and cost_ok)
                attempts.append(dict(scale=factor,margins=marg,gap=gap,decision_clearance=max(min(marg[0],-marg[1]),min(marg[1],-marg[0])),actual_support_preserved=stable,selected_active=active,actual_score_error=err,relative_score_error=rel,coordinate_score_error=coord,actual_displacement=disp,rounding_l2=rounding,valid_selected=valid,valid_locked=bool(all(stable) and valid),support_overlap=[len(q&setS) for q in ss],full_code_max_error=full_err,full_code_l2_error=full_l2,decoded_difference_l2=float(np.linalg.norm(decoded)),activation_difference_l2=dist,residual_difference_l2=float(np.linalg.norm(actual_diff-decoded)),distinct=dist>1e-5,lipschitz_threshold=gap/full_l2 if full_l2>0 else None))
            valid=[v for v in attempts if v['valid_locked' if lock else 'valid_selected']]
            best=max(valid,key=lambda v:(v['gap'],v['activation_difference_l2'])) if valid else attempts[0]
            return dict(sol,**best,replay_attempts=attempts,selected_scale=best['scale'])
        for k in sorted(set(min(int(v),enc.k) for v in a.features.split(','))):
            sel=S[:k];rank=int(np.linalg.matrix_rank(B[sel]));
            for rho in a.rhos:
                cap=rho*a.cap_factor*float(np.median(cost)); opts={}; cfgs=[('locked_pair',obj,True,'pair',sel),('relaxed_pair',obj,False,'pair',sel),('locked_anchor_pos',obj,True,'anchor',sel),('locked_anchor_neg',-obj,True,'anchor',sel),('free_pair',obj,False,'pair',np.array([],dtype=int)),('support_only',obj,True,'pair',np.array([],dtype=int))]
                cfgs += [(f'locked_random_{j}',arng.normal(size=len(D)),True,'pair',sel) for j in range(a.random)]
                for name,ob,lock,mode,selected in cfgs:
                    sol=solve(z,B,S,selected,ob,rho,cost,cap,mode=mode,lock=lock,max_rounds=a.max_rounds,clearance=a.guard_frac*rec['support_gap'] if lock else 0.)
                    opts[name]=evaluate(sol,selected,rho,cap,lock)
                rec['results'].append({'k':k,'selected':sel.tolist(),'score_rank':rank,'rho':rho,'cap':cap,'methods':opts})
        rec['calls_total']=lm.calls;rec['gradients_total']=lm.grads;data['anchors'].append(rec);atomic(output,data);print('anchor',idx+1,'margin',f,'donors',len(ds),'saved',flush=True)
    data['complete']=True;data['peak_cuda_gib']=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda') else None;atomic(output,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',choices=MODELS,default='qwen');p.add_argument('--model',required=True);p.add_argument('--sae');p.add_argument('--layer',type=int,default=23);p.add_argument('--download',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--dtype',choices=['bf16','fp32'],default='bf16');p.add_argument('--seed',type=int,default=67);p.add_argument('--anchors',type=int,default=24);p.add_argument('--donors',type=int,default=96);p.add_argument('--features',default='8,50');p.add_argument('--rhos',type=float,nargs='+',default=[.25,.5,1.]);p.add_argument('--cap-factor',type=float,default=1.);p.add_argument('--score-tol',type=float,default=1e-5);p.add_argument('--scales',type=float,nargs='+',default=[1.,.5,.25]);p.add_argument('--disp-tol',type=float,default=.01);p.add_argument('--noop-tol',type=float,default=.05);p.add_argument('--random',type=int,default=4);p.add_argument('--max-rounds',type=int,default=128);p.add_argument('--guard-frac',type=float,default=.1);p.add_argument('--output',default='runs/qwen251_67.json');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.download:download(a)
    else:
        if not all(0<r<=1 for r in a.rhos+a.scales):p.error('rho and scales must be in (0,1]')
        run(a)
if __name__=='__main__':main()
