"""Frozen v35 rank-two bases, new entity-disjoint IOI panel. No fitting."""
import argparse, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mnsd_models_v251 import LM, Encoder, atomic, text, NAMES, PLACES, ITEMS, TEMPLATES
from mnsd_replication import donors_for, panel
from mnsd_completion_v34_core import source, resolved_settings, SOURCE_FIELDS, CONFIG_KEYS, sha, audit
from mnsd_causal_completion import METHODS

FRESH_NAMES='Adam Adrian Alan Albert Alex Alfred Alvin Anthony Arthur Austin Benjamin Bernard Blake Brandon Brian Bruce Bryan Carl Carlos Carter Christopher Colin Connor Craig Curtis Dennis Derek Douglas Dylan Eric Ethan Evan Felix Frank Gabriel Gary Gavin Gerald Gordon Graham Gregory Harry Howard Ian Isaac Jack Jacob Jason Jeffrey Jeremy Jesse Jonathan Jordan Joshua Justin Keith Kenneth Kevin Kyle Lawrence Leo Liam Logan Louis Lucas Luke Martin Mason Matthew Max Nathan Nicholas Noah Oliver Oscar Patrick Philip Ralph Raymond Roger Ronald Ryan Samuel Scott Sean Simon Stanley Stephen Terry Timothy Tyler Victor Vincent Walter Wayne Aaron Abigail Adele Andrea Angela Anita Audrey Barbara Beatrice Beth Brenda Brianna Brooke Carol Caroline Catherine Cecilia Charlotte Chloe Clara Claudia Cynthia Daisy Diana Diane Dorothy Elaine Eleanor Elizabeth Ella Ellen Erica Eva Evelyn Fiona Frances Gabrielle Hannah Heather Holly Irene Isabel Jackie Jacqueline Janet Jasmine Jennifer Jessica Jill Joan Joanna Joyce Judith Julie Karen Katherine Kathleen Kelly Kimberly Kristen Lily Linda Louise Lydia Madeline Margaret Maria Martha Megan Melanie Melissa Michelle Molly Monica Natalie Nicole Nora Patricia Paula Rebecca Renee Rita Rose Ruby Sandra Sophia Stella Stephanie Teresa Valerie Vanessa Vera Veronica Victoria Violet Wendy Zoe'.split()
N=24

def fresh_specs(lm, excluded):
    # Tokenization only; no behavioral measurements or rejection by margin.
    rng=np.random.default_rng(np.random.SeedSequence([67,3601]))
    names=sorted(set(FRESH_NAMES)-set(NAMES)-set(excluded));rng.shuffle(names)
    probe=text(('Adam','Eve',0,0),PLACES[0],ITEMS[0]);names=[n for n in names if lm.continuation(probe,n) is not None]
    specs=[];used=set()
    while len(names)>=2 and len(specs)<N:
        aa,bb=names.pop(),names.pop();e=(aa,bb,int(rng.integers(len(TEMPLATES))),int(rng.integers(2)));p=str(rng.choice(PLACES));i=str(rng.choice(ITEMS));t=text(e,p,i);ab=[lm.continuation(t,e[e[3]]),lm.continuation(t,e[1-e[3]])]
        if None in ab or ab[0]==ab[1]:continue
        assert not (used&{aa,bb});used.update([aa,bb]);specs.append(dict(index=24+len(specs),entity=list(e),place=p,item=i,text=t,tokens=ab,names=[aa,bb]))
    if len(specs)!=N:raise ValueError('insufficient fresh token-compatible names')
    return specs

def frozen(path,srcpath,cfg):
    d=json.loads(Path(path).read_text());s=d['settings']
    if not d.get('complete') or s.get('source_sha256')!=sha(srcpath) or s.get('task')!='ioi' or s.get('ranks')!=[2] or s.get('rank')!=2 or s.get('steps')!=120 or s.get('anchors')!=0 or s.get('methods')!=list(METHODS):raise ValueError('expected full frozen rank-2 v35 run')
    if s['source_settings']!={f:cfg[f] for f in SOURCE_FIELDS}:raise ValueError('frozen settings mismatch')
    if [r['index'] for r in d['anchors']]!=list(range(12,24)) or [r['index'] for r in d['training']['samples']['ioi']]!=list(range(12)):raise ValueError('unexpected fit/evaluation split')
    U={k:np.asarray(d['bases'][k],float) for k in METHODS}
    for k,u in U.items():
        if u.shape!=(2,4096) or not np.isfinite(u).all() or not np.allclose(u@u.T,np.eye(2),atol=1e-10,rtol=0):raise ValueError('invalid frozen basis '+k)
    return d,U

def run(cli):
    src=source(cli.source);cfg=resolved_settings(src,cli.source,cli.discovery);fit,U=frozen(cli.fitted,cli.source,cfg)
    for key,path in zip(CONFIG_KEYS,(cli.model,cli.sae)):
        if sha(Path(path)/'config.json')!=cfg[key]:raise ValueError('checkpoint config mismatch '+key)
    fields=(*SOURCE_FIELDS,'donors','centers','cells','cap_factor');a=SimpleNamespace(**{f:cfg[f] for f in fields},ranks=[2],methods=METHODS)
    settings=dict(task='ioi',seed=67,ranks=[2],methods=list(METHODS),source_settings={f:cfg[f] for f in fields},source_sha256=sha(cli.source),fitted_sha256=sha(cli.fitted),protocol='entity-disjoint-24-fixed-v36',device=cli.device,model=cli.model,sae=cli.sae)
    out=Path(cli.output);data=dict(settings=settings,anchors=[],training=fit['training'],bases=fit['bases'])
    if out.exists():
        if not cli.resume:raise FileExistsError('use --resume')
        data=json.loads(out.read_text());
        if data['settings']!=settings or data['bases']!=fit['bases']:raise ValueError('resume mismatch')
        if data.get('complete'):print('already complete');return
    torch.manual_seed(67);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    lm=LM(SimpleNamespace(model=cli.model,device=cli.device,dtype='fp32',layer=a.layer));enc=Encoder(cli.sae,a.layer,cli.device)
    wmax=max(float(w.abs().max().item()) for w in enc.W.split(1024));bmax=float(enc.b.abs().max().item())
    specs=fresh_specs(lm,set(src['settings'].get('excluded_names',[]))|set(src['settings'].get('heldout_names',[]))|{n for r in src['anchors'] for n in r['names']})
    if 'manifest' in data and data['manifest']!=specs:raise ValueError('manifest mismatch')
    data['manifest']=specs;atomic(out,data)
    for spec in specs:
        idx=spec['index'];
        if any(r['index']==idx for r in data['anchors']):continue
        before=lm.calls,lm.grads; t,ab,e,p,i=(spec[k] for k in ('text','tokens','entity','place','item'));h,f,_,_=lm.run(t,ab);h=h.astype(float)
        r=dict(spec,clean_margin=f,status='clean_wrong' if f<=0 else 'ok')
        if f>0:
            hh,ff,g,_=lm.run(t,ab,h,True)
            if not np.array_equal(hh,h) or abs(ff-f)>a.replay_tol or not np.isfinite(g).all():raise RuntimeError('no-op check failed')
            D,ds,counts=donors_for(lm,e,p,i,t,ab,h,a,np.random.default_rng(np.random.SeedSequence([67,3602,idx])));r.update(donors=ds,donor_counts=counts)
            if min(counts)<a.donors//2:r['status']='insufficient_donors'
            else:
                r['panel']=panel(lm,enc,t,ab,h,f,g,D,a,np.random.default_rng(np.random.SeedSequence([67,3603,idx])),wmax,bmax)
                r.update(audit(lm,enc,r,a,U,wmax,bmax))
        r.update(forwards=lm.calls-before[0],gradients=lm.grads-before[1]);data['anchors'].append(r);atomic(out,data);print('audit',idx,r['status'],flush=True)
    data.update(complete=True,peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if cli.device.startswith('cuda') else None);atomic(out,data)

def main():
    p=argparse.ArgumentParser()
    for f in ('source','fitted','model','sae','output'):p.add_argument('--'+f,required=True)
    p.add_argument('--discovery');p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true');run(p.parse_args())
if __name__=='__main__':main()
