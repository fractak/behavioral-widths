"""Verify saved v62 plans, distances/witness arithmetic and projected uppers.
Not independent ambient activation, SAE or model replay."""
import argparse,json
from pathlib import Path
import numpy as np
from mnsd_prospective_width import *

def compare(a,b):
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise ValueError('record keys')
        for k in a:compare(a[k],b[k])
    elif isinstance(a,(bool,str)) or a is None:
        if a!=b:raise ValueError('record mismatch')
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise ValueError('record length')
        for x,y in zip(a,b):compare(x,y)
    elif not np.isclose(a,b,atol=1e-9,rtol=1e-8):raise ValueError('arithmetic mismatch')

def projected_upper(Z,Y):
    i,j=np.triu_indices(len(Y),1);d=squared_distances(np.asarray(Z))[i,j];g=squared_distances(Y)[i,j]
    if np.any((d<=0)&(g>0)):return None
    return float(np.max(np.sqrt(np.divide(g,d,out=np.zeros_like(g),where=d>0)))+GUARD)

def verify(r,caps=CAPS):
    if 'reference' not in r:return
    Y,_=panel_rows(r['reference']);L0=intrinsic(np.asarray(r['reference_X']),Y);compare(L0,r['L0']);sv=np.asarray(r['spectrum']);sets={}
    for key,a in r.get('panels',{}).items():
        dim=int(key);p=plan(sv[:dim]/L0,caps[dim]);compare(compact_plan(p),a['plan']);topology(p['cells'],len(p['vertices']),dim)
        if a['status']!='ok':continue
        Y,hh=panel_rows(a['panel']);rad=a['radius'];Yn=(Y-Y.mean(0))/(rad*L0);s=np.asarray(p['cells']);B=np.asarray(a['B']);cross=np.linalg.norm(Yn[s[:,:,None]]-Yn[(s^1)[:,None,:]],axis=-1)
        if len(Y)!=len(p['vertices']) or B.shape!=cross.shape or not np.isfinite(B).all() or np.any(B<0):raise ValueError('bad ambient B')
        for i,row in enumerate(a['panel']):
            if row['pair']!=i or not np.allclose(row['vector'],p['vertices'][2*i],atol=1e-14,rtol=0) or not 0<=row['code_upper']<=CFG['code_tol'] or len(row['ref_bounds'])!=2 or not all(0<=x<=CFG['code_tol']/2 for x in row['ref_bounds']):raise ValueError('pair metadata')
        ph=a['physical'];leak,_,_=cross_leak(np.asarray(ph['active_delta']),np.asarray(ph['active_error']),np.asarray(a['decoder_columns']),s,rad);compare(float(leak.max()),a['max_leak']);hi=projected_upper(a['projected_coordinates'],Yn);compare(hi,a['rank_upper'])
        # Recompute guarded certificates from the stored weights; optimization need not be repeated.
        compare(gain_sweep(cross,B,leak,a['bounds'],rad,L0,hi),a['gain']);sets[dim]=(Y,hh)
    if r['status']=='ok':
        Y4,H4=sets[4];Y5,H5=sets[5];ix={h:i for i,h in enumerate(H4)};keep=[]
        for i,h in enumerate(H5):
            if h in ix:compare(Y5[i].tolist(),Y4[ix[h]].tolist())
            else:keep.append(i)
        Y=np.vstack([Y4,Y5[keep]]);HH=H4+[H5[i] for i in keep];u=r['union'];compare(HH,u['hashes']);compare(len(HH),u['endpoints']);compare(len(H4)+len(H5)-len(HH),u['overlap']);hi=projected_upper(u['projected_coordinates'],(Y-Y.mean(0))/(r['panels']['5']['radius']*L0));compare(hi,u['upper']);compare(nested_result(r['panels']['4'],r['panels']['5'],hi),r['nested'])

def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+');p.add_argument('--verify',action='store_true');a=p.parse_args();total=[]
    for f in a.files:
        d=json.loads(Path(f).read_text());s=d['settings'];rs=d['anchors'];n=len(rs)
        if s['protocol']!=PROTOCOL or s['seed']!=67 or s['manifest']!=SPECS or s['caps']!={str(k):v for k,v in CAPS.items()} or s['alphas']!=list(ALPHAS) or s['betas']!=list(BETAS) or s['primary']!=[2.,500.] or s['harder']!=[2.,1000.] or n>len(SPECS) or [r['index'] for r in rs]!=list(range(n)) or bool(d['complete'])!=(n==len(SPECS)):raise ValueError('protocol mismatch')
        print('\n',f,'family',s['family'],'complete',d['complete'],'statuses',dict(Counter(r['status'] for r in rs)))
        for r in rs:
            if any(r[k]!=v for k,v in SPECS[r['index']].items()):raise ValueError('manifest mismatch')
            if a.verify:verify(r)
            print('anchor',r['index'],r['task'],r['text'],r['status'],'forwards',r['forwards'],'gradients',r['gradients'])
            if r['status']=='ok':
                print(' L0',r['L0'],'union upper',r['union']['upper'],'pairs',[len(x['panel']) for x in r['panels'].values()]);print(' nested',r['nested']);print(' rank4 raw at 2L0',[(b,v['raw_lower']) for b,v in r['panels']['5']['gain']['2.0'].items()])
            else:print(' donor counts',r.get('donor_counts'),'reference attempts',r.get('reference_attempts'),'mesh attempts',{k:v['attempts'] for k,v in r.get('panels',{}).items()})
        for task in ('ioi','subtraction','all'):
            rows=[r for r in rs if task=='all' or r['task']==task];ok=[r for r in rows if r['status']=='ok'];planned=sum(task=='all' or r['task']==task for r in SPECS)
            print(task,'completed',len(ok),'/',planned,'observed',len(rows),'primary strict',sum(r['nested']['2.0']['500.0']['strict_increase'] for r in ok),'harder strict',sum(r['nested']['2.0']['1000.0']['strict_increase'] for r in ok))
        if a.verify:print('stored plan, metric and witness arithmetic verified (not independent ambient/SAE/model replay)')
if __name__=='__main__':main()
