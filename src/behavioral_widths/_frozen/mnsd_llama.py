"""Cross-model confirmation on the exact v28/v30 Qwen anchor prompts.
EleutherAI residual SAE, native TopK; CPU FP64 encoder, FP32 frozen Llama.
"""
import argparse, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, atomic, text, PLACES, ITEMS
from mnsd_topk import support
from mnsd_verify_fibers import identify
from mnsd_replication import panel, donors_for, METHODS
from mnsd_arithmetic import digit_tokens, collect, topcheck

MODEL_REPO='meta-llama/Llama-3.1-8B'
SAE_REPO='EleutherAI/sae-llama-3.1-8b-64x'
SAE_REV='cca69a815bf3e8ce60f3ed19d197cd6e4e3662cc'
SAE_SHA='18019eac071bb434036788844ecfe8ceab2cca47bf432a76cc8191de43dfd879'
HOOK='layers.23'

def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def download(a):
    from huggingface_hub import model_info,snapshot_download
    for repo,root,rev,patterns in [(MODEL_REPO,a.model,None,['config.json','generation_config.json','model*.safetensors','model.safetensors.index.json','tokenizer*','special_tokens_map.json']), (SAE_REPO,a.sae,SAE_REV,[HOOK+'/cfg.json',HOOK+'/sae.safetensors'])]:
        root=Path(root);root.mkdir(parents=True,exist_ok=True);p=root/'mnsd_download.json'
        if p.exists():
            prev=json.loads(p.read_text())
            if prev['repo']!=repo or (rev is not None and prev['revision']!=rev):raise ValueError('manifest mismatch: '+str(p))
            rev=prev['revision']
        if rev is None:rev=model_info(repo).sha
        atomic(p,{'repo':repo,'revision':rev})
        snapshot_download(repo_id=repo,revision=rev,local_dir=root,allow_patterns=patterns,max_workers=1)
        print('downloaded',repo,rev,flush=True)
    check_sae(a.sae)

def check_sae(path):
    p=Path(path)/HOOK/'sae.safetensors';actual=sha(p)
    if actual!=SAE_SHA:raise ValueError('SAE SHA256 does not match pinned released checkpoint: '+actual)
    print('SAE SHA256 verified',actual,flush=True);return actual

class LlamaLM(LM):
    def __init__(self,a):
        from transformers import AutoConfig
        cfg=AutoConfig.from_pretrained(a.model,local_files_only=True)
        if cfg.model_type!='llama' or cfg.hidden_size!=4096 or cfg.num_hidden_layers!=32:raise ValueError('expected Llama 3.1 8B architecture; use the matching BASE checkpoint')
        super().__init__(a)
        if self.path!='model.layers' or self.tok.bos_token_id is None:raise ValueError('unexpected Llama hook or tokenizer')
    def ids(self,t):
        # Native Llama BOS, no EOS; exact continuation prefix checked separately.
        return [int(self.tok.bos_token_id)]+self.tok.encode(t,add_special_tokens=False)

class EleutherEncoder:
    def __init__(self,path,threads=8,verify=True):
        from safetensors.torch import load_file
        root=Path(path)/HOOK
        cfg=json.loads((root/'cfg.json').read_text())
        if cfg.get('d_in')!=4096 or cfg.get('expansion_factor')!=64 or cfg.get('k')!=32 or cfg.get('multi_topk') is not True or cfg.get('activation','topk')!='topk' or cfg.get('transcode',False):raise ValueError('unexpected native SAE config')
        self.checkpoint_sha=check_sae(path) if verify else None
        torch.set_num_threads(threads)
        state=load_file(str(root/'sae.safetensors'),device='cpu')
        self.init_state(state,int(cfg['k']),4096,262144)
        print('SAE',self.W.shape,'k',self.k,'CPU FP64 encoder',flush=True)
    def init_state(self,state,k,d,n):
        required={'encoder.weight','encoder.bias','W_dec','b_dec'}
        if set(state)!=required:raise ValueError('unexpected SAE tensors: '+str(sorted(state)))
        self.k=k;self.W=state['encoder.weight'].double().contiguous();self.b=state['encoder.bias'].double().contiguous();self.bd=state['b_dec'].double().contiguous();self.Wd=state['W_dec'].contiguous()
        if self.W.shape!=(n,d) or self.Wd.shape!=(n,d) or self.b.shape!=(n,) or self.bd.shape!=(d,):raise ValueError('unexpected encoder/decoder tensor shapes')
        if any(not torch.isfinite(v).all() for v in (self.b,self.bd)):raise ValueError('nonfinite bias')
    @torch.no_grad()
    def encode(self,h):
        # Native formula: linear(h - b_dec), then ReLU of selected TopK.
        # Return RAW preactivations to existing LP; verifier requires all selected > 0.
        return (self.W@(torch.as_tensor(h,dtype=torch.float64)-self.bd)+self.b).numpy()
    @torch.no_grad()
    def affine(self,h,D):
        return self.encode(h),(self.W@torch.as_tensor(D.T.copy(),dtype=torch.float64)).numpy()
    @torch.no_grad()
    def decoded_diff(self,z1,z2,s1,s2):
        union=np.union1d(s1,s2)
        v=np.where(np.isin(union,s1),np.maximum(z1[union],0),0.)-np.where(np.isin(union,s2),np.maximum(z2[union],0),0.)
        dd=torch.as_tensor(v,dtype=torch.float64)@self.Wd[torch.as_tensor(union)].double()
        return dd.numpy(),float(np.max(np.abs(v),initial=0)),float(np.linalg.norm(v))
    @torch.no_grad()
    def reconstruction(self,h):
        z=self.encode(h);S=support(z,self.k);r=torch.as_tensor(np.maximum(z[S],0),dtype=torch.float64)@self.Wd[torch.as_tensor(S.copy())].double()+self.bd
        return float(np.linalg.norm(h-r.numpy())/max(np.linalg.norm(h),1e-12))
    def error_parameters(self):
        # bound_dot uses wmax ||h||_1 + bmax. Absorb the centering term into
        # bmax, with an extra factor-two guard. Arithmetic envelope conditional
        # on normal finite binary64 operations; no claim about logits rounding.
        wmax=max(float(w.abs().max()) for w in self.W.split(1024)); raw=float(self.b.abs().max()); shift=wmax*float(self.bd.abs().sum())
        return wmax,2*(raw+shift+1.)

def anchor_spec(r,task,lm):
    t=r['text']
    if task=='arithmetic':
        d,alt=int(r['answer']),int(r['competitor']);tok=digit_tokens(lm,t)
        return t,([tok[d-1],tok[alt-1]] if tok is not None else None),(d,alt)
    e=identify(t); matching=[(p,i) for p in PLACES for i in ITEMS if text(e,p,i)==t]
    if len(matching)!=1:raise ValueError('cannot identify exact prompt')
    ab=[lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]
    return t,(ab if None not in ab and ab[0]!=ab[1] else None),(e,*matching[0])

def get_donors(lm,t,ab,h,aux,task,a,idx):
    if task=='arithmetic':return collect(lm,t,ab,h,*aux,a,idx)
    e,p,i=aux
    D,ds,counts=donors_for(lm,e,p,i,t,ab,h,a,np.random.default_rng(np.random.SeedSequence([a.seed,2802,idx])))
    return D,ds,counts,None,None

def protocol(src,task):
    s=src['settings']; keys=['seed','donors','centers','cells','rho','cap_factor','scales','q','code_tol','tau','replay_tol','max_rounds']
    if not src.get('complete') or s.get('seed')!=67 or s.get('layer')!=23:raise ValueError('expected complete seed-67 layer-23 source')
    if (s.get('task')=='three_digit_subtraction_single_digit')!=(task=='arithmetic'):raise ValueError('source/task mismatch')
    if len(src['anchors'])!=24:raise ValueError('expected primary 24-anchor source, not smoke run')
    return {k:s[k] for k in keys}

def run(cli):
    src=json.loads(Path(cli.source).read_text());p=protocol(src,cli.task);a=SimpleNamespace(**p,model=cli.model,sae=cli.sae,device=cli.device,dtype='fp32',layer=23)
    torch.manual_seed(a.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    enc=EleutherEncoder(a.sae,cli.threads);wmax,bmax=enc.error_parameters();lm=LlamaLM(a)
    out=Path(cli.output); settings=dict(p,task=cli.task,model=cli.model,sae=cli.sae,layer=23,dtype='fp32',source_sha256=sha(cli.source),sae_sha256=enc.checkpoint_sha,sae_config_sha256=sha(Path(a.sae)/HOOK/'cfg.json'),model_config_sha256=sha(Path(a.model)/'config.json'),model_manifest=(Path(a.model)/'mnsd_download.json').read_text() if (Path(a.model)/'mnsd_download.json').exists() else None,anchors=cli.anchors,threads=cli.threads,torch=torch.__version__,native_k=enc.k,sae_width=enc.W.shape[0],bos=True)
    data={'settings':settings,'anchors':[]};start=time.time()
    if out.exists():
        if not cli.resume:raise FileExistsError('use --resume or a new output')
        data=json.loads(out.read_text())
        if data['settings']!=settings:raise ValueError('resume settings mismatch')
    for pos,original in enumerate(src['anchors'][:cli.anchors]):
        if pos<len(data['anchors']):continue
        idx=original['index']; before=lm.calls,lm.grads;t,ab,aux=anchor_spec(original,cli.task,lm)
        r={'index':idx,'text':t,'status':'tokenization','source_status':original['status'],'source_robust':bool(original.get('panel',{}).get('best',{}).get('local_decision') and original['panel']['best']['local_decision'].get('confirmed') and original['panel']['best']['local_decision']['confirmed_clearance']>=p['tau'])}
        if cli.task=='arithmetic':r.update(answer=aux[0],competitor=aux[1])
        else:r['names']=list(aux[0][:2])
        if ab is not None:
            h,f,_,top=lm.run(t,ab);h=h.astype(float);z=enc.encode(h);S=support(z,enc.k);r.update(tokens=ab,clean_margin=f,clean_top1=top==ab[0],clean_top_token=top,sae_reconstruction_relative_l2=enc.reconstruction(h),native_positive_selected=int(np.sum(z[S]>0)),status='clean_wrong')
            if f>0 and (cli.task!='arithmetic' or top==ab[0]):
                hh,ff,g,_=lm.run(t,ab,h,True)
                if not np.array_equal(hh,h) or abs(ff-f)>a.replay_tol or not np.isfinite(g).all():raise RuntimeError('no-op or gradient failed')
                D,ds,counts,attempts,skip=get_donors(lm,t,ab,h,aux,cli.task,a,idx);r.update(donors=ds,donor_counts=counts,donor_attempts=attempts,donor_skip=skip,status='insufficient_donors')
                if min(counts)==a.donors//2:
                    r['status']='ok';subseed=3003 if cli.task=='arithmetic' else 2803
                    r['panel']=panel(lm,enc,t,ab,h,f,g,D,a,np.random.default_rng(np.random.SeedSequence([a.seed,subseed,idx])),wmax,bmax)
                    r['top_checks']={m:topcheck(lm,t,ab,h,D,r['panel']['best'][m]) for m in METHODS}
        r['forwards']=lm.calls-before[0];r['gradients']=lm.grads-before[1];data['anchors'].append(r);atomic(out,data);print('anchor',idx,r['status'],flush=True)
    data.update(complete=True,session_seconds=time.time()-start,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cli.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--sae',required=True);p.add_argument('--download',action='store_true');p.add_argument('--task',choices=['ioi','arithmetic'],default='ioi');p.add_argument('--source');p.add_argument('--anchors',type=int,default=24);p.add_argument('--threads',type=int,default=8);p.add_argument('--device',default='cuda');p.add_argument('--output');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.download:download(a);return
    if not a.source or not a.output or not 1<=a.anchors<=24 or a.threads<1:p.error('source/output, 1..24 anchors and positive threads required')
    run(a)
if __name__=='__main__':main()
