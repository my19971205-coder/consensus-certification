"""The two Kunshan figures. Run python plot_case.py --exports."""
from fractions import Fraction as F
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.lines import Line2D
from plot_style import (DATA,STYLE,BLUE,RED,AMBER,TEAL,INK,RULE,REF,DOT,
                        figure,panel,point,key,legend,note,pointer,finish,options)

def ring(a,x,y):
    a.plot(x,y,marker='o',mfc='none',ms=8.7,mec=INK,mew=.79,ls='none',zorder=7)

def ranks(exports=False):
    d=pd.read_csv(DATA/'attainable_scores.csv')
    t=pd.read_csv(DATA/'initiatives.csv').set_index('id')
    assert len(d)==36 and d.recommended.sum()==1
    assert (d.D31_720==d.Q3_720-d.Q1_720).all()
    assert (d.D43_720==d.Q4_720-d.Q3_720).all()
    pair=d[['D31_720','D43_720']].drop_duplicates()
    assert len(pair)==28 and (pair.D31_720+pair.D43_720).min()==5
    f=figure(191)
    a=panel(f,28,226,'a',r'Initiative scores at minimum cost')
    b=panel(f,275,473,'b',r'Jointly attainable margins ($n=28$)')
    a.set(xlim=(.633,.789),ylim=(-.55,3.72))
    ticks=np.arange(64,79,2)/100
    a.set_xticks(ticks,[f'{k:.2f}' for k in ticks])
    a.set_yticks([3,2,1,0],[f'$X_{i}$' for i in [2,4,3,1]],fontsize=7.3)
    a.set_xlabel(r'Initiative score, $Q_i$')
    for i,k in zip([2,4,3,1],[3,2,1,0]):
        u=np.unique(d[f'Q{i}_720'])/720
        ini,rec=t.loc[f'X{i}', ['Q0_720','Qrec_720']]/720
        assert rec==d.loc[d.recommended==1,f'Q{i}_720'].item()/720
        a.plot(u,np.repeat(k,len(u)),**point(BLUE,'D',4.5),ls='none',zorder=3)
        a.plot([ini,ini],[k,k+.24],lw=.71,color=AMBER,zorder=2)
        a.plot(ini,k+.24,**point(AMBER,'s',4.25,True),ls='none',zorder=4)
        ring(a,rec,k)
    left=max(d.Q4_720.max(),d.Q3_720.max(),d.Q1_720.max())/720
    right=d.Q2_720.min()/720
    assert abs(right-left-49/720)<1e-10 and (d.Q2_720-d.Q4_720).min()==49
    a.plot([left,left],[2.10,2.52],ls=DOT,lw=.64,c=RULE)
    a.plot([right,right],[2.52,2.81],ls=DOT,lw=.64,c=RULE)
    a.annotate('',xy=(right,2.52),xytext=(left,2.52),
               arrowprops=dict(arrowstyle='<->',shrinkA=0,shrinkB=0,color=RULE,lw=.65,mutation_scale=6.1))
    note(a,(left+right)/2,2.52,'49/720',BLUE,dy=5.9,ha='center')
    legend(a,[key(AMBER,'s',4.0,True),key(BLUE,'D',4.25),
            Line2D([],[],mfc='none',mec=INK,mew=.75,ms=6.0,marker='o',ls='none')],
            ['Initial','Attainable','Recommended'],.962,.069,loc='lower right',handlelength=1.28)
    b.set(xlim=(-6.5,36.0),ylim=(-12.3,20.5))
    b.set_xticks([-3,1,5,9,13,17,21,25,29,33])
    b.set_yticks([-8,0,8,16])
    b.grid(visible=False,axis='x')
    b.axhline(0,lw=.71,color=RULE,ls=REF)
    b.axvline(0,lw=.71,color=RULE,ls=REF)
    b.set_xlabel(r'$x=720\,(Q_3-Q_1)$')
    b.set_ylabel(r'$y=720\,(Q_4-Q_3)$')
    diag=np.array([-6.5,17.3])
    b.fill_between(diag,-12.3,5-diag,fc=RED,alpha=.055,lw=0,zorder=0)
    b.plot(diag,5-diag,ls=DOT,c=RULE,lw=.68,zorder=2)
    note(b,4.55,-8.15,'Infeasible\n'+r'$x+y<5$',RED,ha='center',size=6.28)
    for x,y in pair.to_numpy():
        kw=point(RED,'o',4.3,True) if min(x,y)<0 else (point(TEAL,'s',4.6) if y==0 else point(BLUE,'D',4.62))
        b.plot(x,y,**kw,ls='none',zorder=3)
    x,y=d.loc[d.recommended==1,['D31_720','D43_720']].values[0]
    ring(b,x,y)
    legend(b,[key(BLUE,'D',4.24),key(TEAL,'s',4.35),key(RED,'o',4.04,True)],
           ['Same order','Tie','Reversal'],.974,.955,loc='upper right',handlelength=1.23)
    finish(f,'kunshan_rankings',exports)

def sweep(exports=False):
    g=pd.read_csv(DATA/'threshold_grid.csv')
    assert len(g)==2190
    limits=g.right.map(F).tolist()
    assert g.left.map(F).tolist()[1:]==limits[:-1]
    x=np.array([float(t) for t in limits])
    y=g.worst_720.to_numpy()
    s=g.steps.to_numpy()
    assert x[0]==.9 and x[-1]==.98 and (np.diff(x)>0).all()
    assert (g[['m21_720','m23_720','m24_720']].min(axis=1)==y).all()
    z=F(12509,13680)
    j=np.flatnonzero(y<=0)[-1]
    assert limits[j]==z and (y[j],y[j+1])==(-1,3)
    assert s[j]==s[j+1]==74
    f=figure(198)
    a=panel(f,33,230,'a',r'Worst margin across consensus targets')
    b=panel(f,276,474,'b',r'Changes in the minimum step count')
    for ax in (a,b):
        ax.set_xlabel(r'Consensus target, $\mathrm{GC}^{*}$')
        ax.set_ylabel(r'Worst margin of $X_2$ (units of $1/720$)')
        ax.axhline(0,lw=.74,c=RULE,ls=REF,zorder=2)
    xl,xh=.91255,.91525
    a.set(xlim=(.899,.9812),ylim=(-25.2,76.8))
    a.set_xticks([.90,.92,.94,.96,.98])
    a.set_yticks([-20,0,20,40,60])
    # All intervals are left-open and right-closed, except the first singleton.
    a.step(x,y,where='pre',lw=.58,color=BLUE,zorder=3)
    a.axvspan(xl,xh,fc=TEAL,alpha=.138,lw=0,zorder=0)
    pointer(a,((xl+xh)/2,8),'Detail in b',(.9102,40),TEAL,shrink=1.0)
    assert y[np.searchsorted(x,.97)]==49
    a.plot(.97,49,ls='none',**point(AMBER,'D',5.0),zorder=6)
    pointer(a,(.97,49),'49 at 0.97',(.9762,18),AMBER,ha='right')
    b.set(xlim=(xl,xh),ylim=(-3.36,9.70))
    b.set_xticks([.913,.914,.915],['0.913','0.914','0.915'])
    b.set_yticks([-2,0,2,4,6,8])
    b.grid(visible=False,axis='x')
    for k in range(71,76):
        idx=np.flatnonzero(s==k)
        left=x[idx[0]-1]
        right=x[idx[-1]]
        if k in [71,73,75]:
            b.axvspan(left,right,fc=BLUE,alpha=.046,linewidth=0,zorder=0)
        b.axvline(left,color=RULE,lw=.60,ls=REF,zorder=1.8)
        if k<75:
            note(b,(left+right)/2,8.79,str(k)+' steps',INK,ha='center',size=6.28)
    b.step(x,y,where='pre',color=BLUE,lw=1.23,zorder=3)
    t=float(z)
    b.plot(t,-1,ls='none',**point(RED,'s',4.8),zorder=5)
    b.plot(t,3,ls='none',**point(TEAL,'o',4.43,True),zorder=5)
    pointer(b,(t,-1),'12,509/13,680',(.914625,-2.61),RED,shrink=3.0)
    finish(f,'kunshan_targets',exports)

if __name__=='__main__':
    full=options()
    with mpl.rc_context(STYLE):
        ranks(full)
        sweep(full)
