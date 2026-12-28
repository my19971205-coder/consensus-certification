"""Render Figure 1 directly from the independently aggregated RQ1 timing data."""
import numpy as np
import sys
import csv
from pathlib import Path
from matplotlib.ticker import NullLocator
from plot_style import (mpl, STYLE, BLUE, RED, TEAL, DASH, figure, panel, point, key, legend, note, finish)
def draw():
    with Path('data/figure1_verified.csv').open() as h:data=list(csv.DictReader(h))
    assert len(data)==35 and all(int(r['n'])==30 for r in data)
    f=figure(171)
    specs=[(33,161,'fixed',r'Fixed total budget ($B=60$)'),
           (188,316,'scaled',r'Per-expert budget ($B/q=2.4$)'),
           (347,475,'grades',r'Unused grades ($q=25$)')]
    styles=[('EF',RED,'o',DASH,True),('EF-trim',TEAL,'s',(0,(4.3,1.6,1.1,1.6)),False),('GB',BLUE,'D','-',False)]
    for j,(left,right,kind,title) in enumerate(specs):
        a=panel(f,left,right,'abc'[j],title,size=7.38)
        a.set_xscale('log')
        a.set_yscale('log')
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_locator(NullLocator())
        xx=np.array([10,25,50,100,200] if j<2 else [4,16,64,256,1024])
        a.set_xticks(xx,[f'{v:,}' for v in xx])
        a.set_xlim(xx[0]/((xx[-1]/xx[0])**.052),xx[-1]*((xx[-1]/xx[0])**(.215 if j<2 else .23)))
        yt=[2,5,10,20,50,100] if j<2 else [5,10,20,50,100,200,500,1000]
        a.set_yticks(yt,[f'{i:,}' for i in yt])
        a.set_ylim((1.45,175) if j<2 else (2.45,1150))
        a.set_xlabel(r'Number of experts, $q$' if j<2 else r'Number of grades, $g+1$')
        for name,col,m,ls,hollow in styles:
            if j<2 and name=='EF-trim':continue
            rows=sorted((v for v in data if v['panel']==kind and v['method']==name),key=lambda v:int(v['x']))
            assert list(xx)==[int(v['x'])+int(j==2) for v in rows]
            y,lo,hi=[np.array([float(v[k]) for v in rows]) for k in ('median_ms','q25_ms','q75_ms')]
            assert np.all((lo<=y)&(y<=hi)) and min(lo)>a.get_ylim()[0] and max(hi)<a.get_ylim()[1]
            a.fill_between(xx,lo,hi,facecolor=col,alpha=.084 if name!='GB' else .105,lw=0,zorder=1)
            a.plot(xx,y,**point(col,m,3.9 if hollow else (3.8 if name=='EF-trim' else 4.35),hollow),ls=ls,lw=1.29,zorder=4)
            off=({0:.6,1:2.0,2:0}[j] if hollow else (1.9 if name=='EF-trim' else [-.8,-2.0,-1.7][j]))
            note(a,xx[-1],y[-1],f'{y[-1]:.1f}',col,4.2,off,size=6.16,bold=name=='GB')
        if j==0:
            a.set_ylabel('Wall-clock time (ms)')
            legend(a,[key(BLUE,'D',4.3,False,'-'),key(RED,'o',3.9,True,DASH)],
                   ['Grade-boundary DP (GB)','Endpoint frontier DP (EF)'],.036,.957,handlelength=1.88,fontsize=6.02)
        if j==2:
            legend(a,[key(TEAL,'s',3.8,False,styles[1][3])],['EF-trim'],.042,.954,handlelength=2.36,fontsize=6.24)
    finish(f,'optimization','--exports' in sys.argv)
if __name__=='__main__':
    with mpl.rc_context(STYLE):draw()
