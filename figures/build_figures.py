#!/usr/bin/env python3
"""Generate paper-ready vector figures from named experiment summaries.
The plots are recreated from the recorded data, not a byte-identical copy of
previous Overleaf artwork (the original figure source was not in the upload).
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from behavioral_widths.report import summaries, reaggregate, load

INK='#21323B'; TEAL='#176A76'; RED='#A64240'; GRAY='#64748B'

def save(fig,output,name):
    for ext in ('pdf','svg','png'):
        fig.savefig(output/f'{name}.{ext}',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def methodology(output):
    fig,ax=plt.subplots(figsize=(8.4,4.25));ax.set(xlim=(0,8.4),ylim=(0,4.25));ax.axis('off');fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    def box(x,y,w,h,fc='#F7F9FA',ec='#CAD3D8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.06',facecolor=fc,edgecolor=ec,lw=.8))
    def text(x,y,s,size=9,ha='left',bold=False,color=INK):ax.text(x,y,s,fontsize=size,ha=ha,va='center',color=color,fontweight='bold' if bold else 'normal')
    def arrow(x,y,X,Y):ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=9,lw=1,color=GRAY))
    box(.06,1.8,2.36,2.35);text(.18,3.94,'A  Neural activation',10,bold=True);box(.83,3.22,.82,.36,'white');text(1.24,3.40,r'$h_i$',13,'center');arrow(1.14,3.22,.68,2.94);arrow(1.34,3.22,1.80,2.94)
    for x,l,desc in [(.25,r'$S(h_i)$','Existing\nrepresentation'),(1.37,r'$F(h_i)$','Behavioral\nlabel')]:
        box(x,2.57,.85,.37,'white');text(x+.425,2.755,l,12,'center');text(x+.425,2.31,desc,9,'center')
    text(1.24,1.99,'Fixed prompt and intervention site',8,'center',color=GRAY)
    box(2.65,1.8,2.60,2.35);text(2.77,3.94,'B  Controlled interventions',10,bold=True);text(3.95,3.64,'Finite evaluation domains',9,'center',color=GRAY)
    for x,label,angs,c in [(3.28,'Targeted',[-.3,0,.3],TEAL),(4.61,'Random',[.13,1.08,2.15],GRAY)]:
        ax.add_patch(Circle((x,2.92),.46,fill=False,edgecolor=GRAY,linestyle='--',lw=.8))
        for a in angs:
            dx=.45*np.cos(a);dy=.45*np.sin(a);ax.plot([x-dx,x+dx],[2.92-dy,2.92+dy],color=c,lw=1);ax.scatter([x-dx,x+dx],[2.92-dy,2.92+dy],s=10,c=c)
        ax.scatter([x],[2.92],s=16,c=INK);text(x,2.28,label,9,'center',True)
    text(3.95,1.99,'Measure states and labels',8,'center',color=GRAY);arrow(2.42,2.95,2.65,2.95)
    for y,letter,title,formula,desc,fc,ec,c in [(3.0,'C','Lower certificate',r'$\ell_k\leq W_k$','Every admissible pair incurs\nat least this worst-case error.','#FBF3F1','#D9B4AE',RED),(1.8,'D','Upper certificate',r'$W_k\leq u_k$','An admissible pair achieves\nat most this worst-case error.','#EFF7F6','#A9C9C8',TEAL)]:
        box(5.55,y,2.78,1.15,fc,ec);text(5.68,y+.94,f'{letter}  {title}',10,bold=True);text(5.68,y+.63,formula,13,color=c);text(5.68,y+.23,desc,8.7);arrow(5.25,2.95,5.55,y+.56)
    text(.18,1.48,'E  Certified behavioral width interval',11,bold=True);text(8.25,1.48,r'Fixed $D,S,F,k,K,L$',9,'right',color=GRAY)
    for a,b,fc,c,label in [(.2,2.72,'#F4DAD6',RED,'Excluded'),(2.72,5.35,'#DCE1E5',INK,'Unresolved'),(5.35,8.15,'#CFE6E2',TEAL,'Attainable')]:
        ax.add_patch(Rectangle((a,.69),b-a,.44,facecolor=fc,edgecolor='none'));text((a+b)/2,.91,label,10,'center',True,c)
    arrow(.2,.57,8.27,.57);text(.2,.38,'0',9,'center');text(2.72,.38,r'$\ell_k$',12,'center',color=RED);text(5.35,.38,r'$u_k$',12,'center',color=TEAL);text(8.2,.38,r'Error tolerance $\epsilon$',9,'right');text(4.2,.12,r'$\ell_k\leq W_k\leq u_k$',12,'center');save(fig,output,'methodology_pipeline')

def tolerance(d,output):
    group=d['prospective']['groups']['all/all'];fig,ax=plt.subplots(figsize=(6.6,3.5),layout='constrained')
    for arm,c in [('sphere',GRAY),('recentered',TEAL)]:
        v=group['arms'][arm]['settings']['fixed_500']['direct_exact'];eps=[float(k) for k in v];ax.plot(range(len(eps)),list(v.values()),'o-',lw=1.7,ms=4,color=c,label=arm.capitalize())
    ax.set_xticks(range(len(eps)),[f'{x:g}' for x in eps],rotation=35,ha='right');ax.set(xlabel='Logit-contrast error tolerance',ylabel='Exact dimension-five certificates\n(out of 64 planned contexts)',ylim=(0,64));ax.axvline(eps.index(.001),ls='--',c=RED,lw=.8);ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);save(fig,output,'dimensionality_certificates')

def representation(d,output):
    ranks=[1,2,4,5,8,15];fig,axes=plt.subplots(1,2,figsize=(8,3.6),sharey=True,layout='constrained')
    for ax,domain,title in zip(axes,['fiber','neutral'],['SAE-fiber stress test','Donor-random domain']):
        g=d['representation']['groups'][f'{domain}/all/all'];r=g['representations']
        for name,c,style in [('pca',GRAY,'--'),('random','#9B7043',':'),('supervised',TEAL,'-')]:
            vals=[r[f'{name}_{k}']['gains']['2.0'] for k in ranks];lo=np.array([x['median_lower'] for x in vals]);hi=np.array([x['median_upper'] for x in vals]);ax.plot(ranks,lo,style,marker='o',ms=3,color=c,label=name.capitalize());ax.fill_between(ranks,lo,hi,color=c,alpha=.12)
        a=r['sae']['gains']['2.0'];ax.axhspan(a['median_lower'],a['median_upper'],color=RED,alpha=.14);ax.axhline(a['median_lower'],color=RED,ls='--',lw=.8,label='SAE lower');ax.axhline(.001,color=INK,ls=':',lw=.8);ax.set(title=f"{title} (n={g['completed']})",xlabel='Linear rank',xticks=ranks);ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Median certified W₀ bound\n(logit-contrast units)');axes[1].legend(frameon=False,fontsize=8);save(fig,output,'representation_benchmark')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--output',default='results/figures');p.add_argument('--workspace');a=p.parse_args();d=summaries(a.repo,a.workspace);reaggregate(d,load(Path(a.repo)/'configs/v70_manifest.json'));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'}):methodology(out);tolerance(d,out);representation(d,out)
    print('generated figures in',out)
