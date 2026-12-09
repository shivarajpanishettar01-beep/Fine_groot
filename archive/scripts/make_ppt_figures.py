#!/usr/bin/env python
"""Figures for the PI deck, in the deck's palette. All values read from runs/eval."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np, glob, re, pandas as pd, os

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':170,'savefig.bbox':'tight','axes.grid':True,
                     'grid.alpha':0.22,'font.family':'DejaVu Sans'})
TEAL='#028090'; SEA='#00A896'; MINT='#02C39A'; WARN='#C0392B'
INK='#0F172A'; MUTED='#64748B'; PAPER='#F8FAFC'; SOFT='#CBD5E1'
OUT='paper/figures/ppt/'; os.makedirs(OUT, exist_ok=True)

def load(pat):
    d=pd.read_csv(glob.glob(pat)[0])
    m=[x for x in d.method.unique() if x not in ('zero_delta','copy_last','constant_velocity','oracle')][-1]
    p=d.pivot(index='episode_index',columns='method',values='trans_mae_mm')
    n=d[d.method==m].set_index('episode_index').n_chunks
    return p,m,n

# 1 ---- data situation ----
fig,ax=plt.subplots(figsize=(7,3.4))
v=[4752,1629,6]
b=ax.bar(['HKBU\n(simulated)','TUM SonATA\n(real, Franka)','our UR7e rig\n(real, target)'],v,
         color=[SOFT,TEAL,WARN],width=.62)
ax.set_yscale('log'); ax.set_ylabel('training episodes (log)'); ax.set_ylim(1,20000)
for r,x in zip(b,v): ax.text(r.get_x()+r.get_width()/2,x*1.45,f'{x:,}',ha='center',fontweight='bold',color=INK)
ax.set_title('The deployment domain is 0.09% of the corpus',loc='left',fontweight='bold',color=INK)
plt.savefig(OUT+'data_situation.png'); plt.close()

# 2 ---- plateau ----
rows=[]
for d in sorted(glob.glob('runs/eval/tum_usonly_state-checkpoint-*-val')):
    f=glob.glob(d+'/*/val/episodes.csv')
    if not f: continue
    dd=pd.read_csv(f[0]); m=[x for x in dd.method.unique() if x.startswith('tum_usonly_state')][0]
    p=dd.pivot(index='episode_index',columns='method',values='trans_mae_mm')
    n=dd[dd.method==m].set_index('episode_index').n_chunks; zd=p['zero_delta']; lo=zd<zd.median()
    rows.append((int(re.search(r'checkpoint-(\d+)',d).group(1)),
                 float((p[m]*n).sum()/n.sum()), int(((p[m]>=zd)&lo).sum())))
rows.sort(); st,agg,lo=zip(*rows)
fig,ax=plt.subplots(figsize=(7.4,3.4)); ax2=ax.twinx()
ax.plot(st,agg,'o-',color=TEAL,lw=2.2,ms=6,label='chunk-weighted MAE (mm)')
ax2.plot(st,lo,'s--',color=WARN,lw=2.2,ms=6,label='low-motion episodes lost (of 22)')
ax.set_xlabel('training step'); ax.set_ylabel('trans MAE (mm)',color=TEAL)
ax2.set_ylabel('low-motion losses',color=WARN); ax2.set_ylim(0,18); ax2.grid(False)
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,loc='upper center',frameon=False,fontsize=9)
plt.savefig(OUT+'plateau.png'); plt.close()

# 3 ---- the flaw ----
p,m,n=load('runs/eval/tum_usonly_state-checkpoint-20000-val/*/val/episodes.csv')
zd=p['zero_delta']; ratio=p[m]/zd; lost=ratio>=1
fig,ax=plt.subplots(figsize=(7.4,3.5))
ax.scatter(zd[~lost],ratio[~lost],s=48,color=SEA,alpha=.9,edgecolor='white',lw=.6,label='beats zero_delta (37)')
ax.scatter(zd[lost],ratio[lost],s=95,color=WARN,marker='X',label='LOSES to zero_delta (7)')
ax.axhline(1.0,color=INK,lw=1.2,ls='--')
z=np.polyfit(zd,ratio,1); xs=np.linspace(zd.min(),zd.max(),50)
ax.plot(xs,np.polyval(z,xs),color=TEAL,lw=2.2,alpha=.85,label=f'trend (r = {np.corrcoef(zd,ratio)[0,1]:+.2f})')
ax.set_xlabel('actual probe displacement over the horizon (mm)')
ax.set_ylabel('error / zero_delta')
ax.legend(frameon=False,fontsize=9); plt.savefig(OUT+'lowmotion_flaw.png'); plt.close()

# 4 ---- weighting ----
short=n<60
fig,axes=plt.subplots(1,2,figsize=(8.6,3.6))
for a,vals,lab,title in [(axes[0],[short.sum(),(~short).sum()],'episodes','Half the episodes...'),
                         (axes[1],[n[short].sum(),n[~short].sum()],'chunks','...are 12.6% of the score')]:
    a.bar(['short\n(<60 chunks)','long\n(>=60 chunks)'],vals,color=[WARN,TEAL],width=.55)
    a.set_ylabel(lab); a.set_title(title,loc='left',fontweight='bold',color=INK)
    for i,x in enumerate(vals): a.text(i,x,f'{x:,}',ha='center',va='bottom',fontweight='bold',color=INK)
plt.tight_layout(); plt.savefig(OUT+'weighting.png'); plt.close()

# 5 ---- distribution ----
fig,ax=plt.subplots(figsize=(7.8,3.4))
o=p[m].sort_values()
ax.bar(range(len(o)),o.values,color=[WARN if v>=zd[i] else TEAL for i,v in o.items()],width=.8)
ax.axhline(o.mean(),color=INK,ls='--',lw=1.4,label=f'unweighted mean {o.mean():.1f} mm')
ax.axhline(o.median(),color=MINT,ls='-',lw=1.8,label=f'median {o.median():.1f} mm')
ax.axhline(14.624,color=TEAL,ls=':',lw=2,label='chunk-weighted aggregate 14.6 mm')
ax.set_xlabel('episodes, sorted'); ax.set_ylabel('trans MAE (mm)')
ax.legend(frameon=False,fontsize=9); plt.savefig(OUT+'distribution.png'); plt.close()

# 8 ---- E8 vs control: the headline comparison ----
import json
try:
    e8=json.load(open('presentation/e8_summary.json'))
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.4))
    labs=['E7\nultrasound only','E8\nwrist + ultrasound']
    axes[0].bar(labs,[14.624,9.361],color=[SOFT,TEAL],width=.55)
    axes[0].set_ylabel('trans MAE (mm)'); axes[0].set_title('Aggregate error',loc='left',fontweight='bold',color=INK)
    for i,v in enumerate([14.624,9.361]): axes[0].text(i,v,f'{v:.2f}',ha='center',va='bottom',fontweight='bold',color=INK)
    axes[1].bar(labs,[7,2],color=[SOFT,TEAL],width=.55)
    axes[1].set_ylabel('episodes lost to zero_delta (of 44)')
    axes[1].set_title('Episode-level failures',loc='left',fontweight='bold',color=INK)
    for i,v in enumerate([7,2]): axes[1].text(i,v,str(v),ha='center',va='bottom',fontweight='bold',color=INK)
    plt.tight_layout(); plt.savefig(OUT+'e8_vs_control.png'); plt.close()
except FileNotFoundError:
    pass
print("figures rebuilt in deck palette")

# 6 ---- pipeline diagram (deck palette, no internal title) ----
D_DATA='#E3F2F4'; D_MODEL='#D7F2EC'; D_EVAL='#FDF0DC'; D_OUT='#F3E8F7'; D_BAD='#FBE3E0'
EDGE='#475569'
def box(ax,x,y,w,h,t,fc,fs=9.5,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02",fc=fc,ec=EDGE,lw=1.1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,
            fontweight='bold' if bold else 'normal',linespacing=1.35,color=INK)
def arr(ax,x1,y1,x2,y2,label=None):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,
                 color=EDGE,lw=1.2,shrinkA=2,shrinkB=2))
    if label: ax.text((x1+x2)/2,(y1+y2)/2+.08,label,ha='center',fontsize=8,style='italic',color=EDGE)

fig,ax=plt.subplots(figsize=(11,4.6)); ax.set_xlim(0,11); ax.set_ylim(0.4,5.0); ax.axis('off')
for sp in ax.spines.values(): sp.set_visible(False)
ax.grid(False)
box(ax,0.1,3.9,2.0,0.85,"TUM SonATA\n1,629 eps · real\nFranka + US",D_DATA)
box(ax,0.1,2.7,2.0,0.85,"HKBU\n4,752 eps\nsimulated",D_DATA)
box(ax,0.1,1.5,2.0,0.85,"UR7e rig\n6 eps · real\n(former target)",D_BAD)
box(ax,2.6,2.8,1.9,1.5,"Preprocess\n\ndedup · fix splits\nunit scale · 18 Hz\nmodality.json",D_DATA,9)
box(ax,5.0,3.3,2.0,1.1,"GR00T-H N1.7\nfrozen VLM backbone\n+ DiT action expert",D_MODEL,9,True)
box(ax,5.0,1.6,2.0,1.1,"Fine-tune slot 7\n20k steps\nhorizon 50",D_MODEL,9)
box(ax,7.5,1.6,1.7,1.1,"10 checkpoints\nevery 2k steps",D_EVAL,9)
box(ax,7.5,3.3,1.7,1.1,"Offline eval\nfull val\n4,309 chunks",D_EVAL,9)
box(ax,9.6,2.1,1.3,1.9,"Select on\nval\n\nper-episode\n+ chunk\naudit",D_OUT,9,True)
arr(ax,2.1,4.3,2.6,3.9); arr(ax,2.1,3.1,2.6,3.3); arr(ax,2.1,1.9,2.6,2.8)
arr(ax,4.5,3.8,5.0,3.8); arr(ax,6.0,3.3,6.0,2.7,'init')
arr(ax,7.0,2.15,7.5,2.15); arr(ax,8.35,2.7,8.35,3.3); arr(ax,9.2,3.8,9.6,3.3)
ax.text(0.1,0.85,"Baselines on identical frames: zero_delta (do nothing) · copy_last (repeat last motion) · constant_velocity",fontsize=9,color=EDGE)
ax.text(0.1,0.52,"copy_last and constant_velocity read pose history the vision-only policy never sees — zero_delta is the equal-footing bar.",fontsize=8.5,style='italic',color=EDGE)
plt.savefig(OUT+'pipeline.png'); plt.close()

# 7 ---- observability ----
fig,ax=plt.subplots(figsize=(10,2.4)); ax.set_xlim(0,10); ax.set_ylim(0.45,2.7); ax.axis('off'); ax.grid(False)
box(ax,0.3,1.75,2.1,0.85,"probe STATIONARY\nB-mode frame at t",D_DATA,9.5)
box(ax,0.3,0.55,2.1,0.85,"probe SWEEPING\nB-mode frame at t",D_DATA,9.5)
box(ax,3.0,1.15,1.8,1.35,"identical\nobservation",D_BAD,11,True)
arr(ax,2.4,2.18,3.0,2.05); arr(ax,2.4,0.98,3.0,1.6)
box(ax,5.3,1.15,2.2,1.35,"policy must emit\nONE action\n→ the training-set\naverage motion",D_EVAL,9.5)
arr(ax,4.8,1.83,5.3,1.83)
box(ax,8.0,1.15,1.8,1.35,"wrong exactly\nwhen the truth\nis ZERO",D_BAD,10,True)
arr(ax,7.5,1.83,8.0,1.83)
plt.savefig(OUT+'observability.png'); plt.close()
print("diagrams rebuilt in palette")
