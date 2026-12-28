"""Figures 2 and 3. Input tables are produced by analysis/tables.py."""
from fractions import Fraction as F
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.ticker import NullLocator, NullFormatter
from matplotlib.lines import Line2D
from plot_style import (DATA,STYLE,BLUE,RED,AMBER,TEAL,INK,RULE,DASH,REF,DOT,
                        figure,panel,point,key,legend,note,pointer,finish,options)

def certification(exports=False):
    d=pd.read_csv(DATA/'fig2.csv')
    assert len(d)==d.task_id.nunique()==270 and np.allclose(d.LD/d.WC,d.ratio)
    f=figure(205)
    a=panel(f,37,232,'a',r'Weight precision and slack ($n=30$)')
    b=panel(f,276,472,'b',r'Maximum slack at $W=12{,}000$ ($n=30$)')
    for ax in (a,b):
        ax.set_yscale('log',base=2)
        ax.set_yticks([.0625,.25,1,4,16],['1/16','1/4','1','4','16'])
        ax.set_ylim(.048,35)
        ax.axhline(1,c=RULE,ls=REF,lw=.76,zorder=2)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel('Paired time ratio (LD / WC)')
        ax.grid(axis='x',visible=False)
    a.set_xlim(-.48,2.51)
    a.set_xticks([0,1,2],['120','1,200','12,000'])
    a.set_xlabel(r'Reduced weight denominator, $W$')
    specs=[('zero',BLUE,'D',4.53),('mid',TEAL,'^',5.22),('max',AMBER,'s',4.6)]
    for i,(code,c,m,ms) in enumerate(specs):
        rows=d[d.slack_level==code].groupby('W').ratio
        assert rows.size().eq(30).all()
        pq=rows.quantile([.25,.50,.75]).unstack()
        assert list(pq.index)==[120,1200,12000]
        lo,med,hi=pq.to_numpy().T
        x=np.arange(3)+(i-1)*.285
        a.vlines(x,lo,hi,color=c,lw=1.34,alpha=.87,zorder=3)
        for y in [lo,hi]:
            a.plot(x,y,marker='_',color=c,mew=.91,ms=5.35,ls='none',zorder=3)
        a.plot(x,med,**point(c,m,ms),ls='none',zorder=4)
        for k in range(3):
            note(a,x[k],hi[k],f'{med[k]:.2f}',c,0,6.1,'center',6.22,bold=k==2 and i!=0)
    legend(a,[key(c,m,s) for code,c,m,s in specs],
           ['Zero slack','Middle slack','Maximum slack'],.03,.956,handlelength=1.2)
    b.set_xscale('log')
    b.set_xticks([1e3,1e4,1e5,1e6],['1,000','10,000','100,000','1,000,000'])
    b.set_xlim(170,7.1e6)
    b.xaxis.set_minor_formatter(NullFormatter())
    b.xaxis.set_minor_locator(NullLocator())
    b.grid(axis='x',visible=True)
    b.set_xlabel('States visited by WC')
    v=d.loc[(d.W==12000)&(d.slack_level=='max')]
    assert len(v)==30 and sum(v.ratio<1)==sum((v.profile==22)&(v.ratio<1))==7
    styles=[(6,BLUE,'D',4.3,False),(12,TEAL,'s',4.35,False),(22,RED,'o',4.03,True)]
    for profile,col,m,sz,hollow in styles:
        z=v[v.profile==profile]
        assert len(z)==10
        b.plot(z.wc_states,z.ratio,ls='none',**point(col,m,sz,hollow,.94),zorder=4)
    note(b,230,1,'WC faster',BLUE,dy=7.2)
    note(b,230,1,'LD faster',RED,dy=-7.2)
    legend(b,[key(c,m,s,h) for _,c,m,s,h in styles],
           ['Concentrated','Mixed','Dispersed'],.027,.05,loc='lower left',handlelength=1.23)
    finish(f,'certification',exports)

def surplus(exports=False):
    d=pd.read_csv(DATA/'threshold_gap.csv')
    u,v=[d[k].map(F) for k in ('GB_surplus','GB_minus_additive')]
    groups=[v>u,(v>0)&(v<=u),v==0]
    assert len(d)==d.task_id.nunique()==101 and min(u)>0 and min(v)>=0
    assert groups[0].equals(d.miss) and [int(m.sum()) for m in groups]==[84,9,8]
    x,y=[r.map(lambda z:float(10000*z)) for r in (u,v)]
    assert max(x)<=5 and max(y)<45
    zoom=v<=F(5,10000)
    assert int(zoom.sum())==35 and (groups[0]&zoom).sum()==18
    f=figure(205)
    a=panel(f,35,232,'a',r'Consensus loss at minimum cost ($n=101$)',bottom=31)
    b=panel(f,276,473,'b',r'Detail near the target ($n=35$)',bottom=31)
    for ax in [a,b]:
        ax.set_xlim(-.135,5.12)
        ax.set_xticks(range(6))
        ax.set_xlabel(r'Consensus surplus under GB ($\times 10^{-4}$)')
        ax.set_ylabel(r'Loss under additive optimization ($\times 10^{-4}$)')
        if ax==a:
            ax.set_ylim(-2.3,45)
            ax.set_yticks([0,5,10,20,30,40])
            ax.fill_between([0,5],0,5,fc=BLUE,alpha=.095,lw=0,zorder=0)
            ax.plot([0,5,5],[5,5,0],c=BLUE,lw=.6,ls=DOT,zorder=2)
        else:
            ax.set_ylim(-.245,5.13)
            ax.set_yticks(range(6))
            ax.fill_between([0,5,5.12],[0,5,5.12],5.13,fc=RED,alpha=.048,lw=0,zorder=0)
        ax.plot([0,5],[0,5],lw=.78,ls=REF,c=RULE,zorder=2)
        for i,group in enumerate(groups):
            sel=group if ax==a else group&zoom
            if i==2:
                ax.plot(x[sel],y[sel],marker='|',ms=5.55,mew=.58,ls='none',color=BLUE,zorder=4)
            elif i==1:
                ax.plot(x[sel],y[sel],ls='none',**point(TEAL,'D',4.15 if ax==a else 4.8),zorder=5)
            elif ax==a:
                ax.scatter(x[sel],y[sel],s=15.4,marker='o',fc=RED,ec='white',alpha=.79,lw=.37,zorder=3)
            else:
                ax.plot(x[sel],y[sel],ls='none',**point(RED,'o',4.1,True,.96),zorder=3)
    legend(a,[key(RED,'o',4.2),key(TEAL,'D',4.35),Line2D([],[],color=BLUE,marker='|',ms=5.6,mew=.63,ls='none')],
           ['Target missed (84)','Target met with a loss (9)','No loss (8)'],
           .964,.946,loc='upper right',handlelength=1.25)
    note(a,5.015,5,'Detail in b',BLUE,dy=5.8,ha='right')
    note(b,.035,4.84,'Target missed',RED,size=6.65)
    note(b,4.92,2.78,'Target met',TEAL,ha='right',size=6.65)
    angle=np.degrees(np.arctan2(*np.diff(b.transData.transform([(0,0),(1,1)]),axis=0)[0][::-1]))
    note(b,2.44,2.19,'Loss = surplus',RULE,ha='center',size=6.15,rotation=angle)
    finish(f,'surplus',exports)

def render(exports=False):
    with mpl.rc_context(STYLE):
        certification(exports)
        surplus(exports)

if __name__=='__main__':
    render(options())
