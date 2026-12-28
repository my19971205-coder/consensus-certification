"""Independent integer reconstruction of the Kunshan exhibits."""
import sys, io, csv, json
from pathlib import Path
from fractions import Fraction as F
from math import ceil,comb
from itertools import combinations, product
from collections import Counter
import numpy as np

if not __debug__: raise RuntimeError("Assertions are required. Run without -O.")
out=Path.cwd()
base=Path(__file__).resolve().parents[1]
def read(name):
    d = 'study/candidate/data' if name=='kunshan_evaluations.csv' else 'reference/kunshan'
    return (base/d/name).read_text(encoding='utf-8-sig')
def rows(name):
    return list(csv.DictReader(io.StringIO(read('kunshan_'+name+'.csv'))))
def emit(name,header,data):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(header.split()); w.writerows(data)
def idnum(s):return int(s[1:])-1
def num(x):return 'X'+str(x+1)
def getdata():
    raw=rows('evaluations')
    cells={(r['expert_id'],idnum(r['alternative']),idnum(r['attribute'])):
         [int(r['initial_l']),int(r['initial_r'])] for r in raw}
    experts=sorted({e for e,i,j in cells})
    assert len(experts)==20 and len(cells)==len(raw)==480
    h=np.array([cells[e,i,j] for e in experts for i in range(4) for j in range(6)],dtype=np.int64).reshape(20,4,6,2)
    assert h.min()>=0 and h.max()<=3 and (h[...,0]<=h[...,1]).all()
    return h
def disp(h):
    return np.abs(h[:,None]-h[None,:]).sum(axis=(0,1))//2
def scores(h):
    return tuple(map(int,h.sum(axis=(0,2,3))))
def choices(h):
    q=len(h)
    B=[]
    for i,j,k in product(range(4),range(6),range(2)):
        counts=np.bincount(h[:,i,j,k],minlength=4)
        for g in range(3):
            n=int(counts[:g+1].sum())
            options=[(0,0,0)]
            for shift in range(-counts[g+1],counts[g]+1):
                y=shift*(q-2*n+shift)
                if y>0: options.append((abs(shift),shift,y))
            if len(options)>1: B.append((i,options))
    return B
# Best scaled gain for each step count and signed score change (one weight class).
def pair_grid(B,i,j,K):
    A=np.full((K+1,2*K+1),-10**8,dtype=np.int32)
    A[0,K]=0
    for who,opts in B:
        D=A.copy()
        sign=int(who==i)-int(who==j)
        for c,u,v in opts[1:]:
            t=sign*u
            source=A[:-c,max(0,-t):2*K+1-max(0,t)]
            target=D[c:,max(0,t):2*K+1-max(0,-t)]
            np.maximum(target,source+v,out=target)
        A=D
    return A
def all_scores(h,B,s,L):
    # Suffix bound and a forward DP retaining the best gain per (steps,score vector).
    suffix=[{0:0}]
    for _,opts in B[::-1]:
        m={}
        for t,a in suffix[-1].items():
            for c,u,v in opts:
                if t+c<=s:m[t+c]=max(m.get(t+c,-1),a+v)
        suffix.append(m)
    assert suffix.pop()[s]==2798
    tab={(0,scores(h)):0}
    for who,opts in B:
        aft=suffix.pop()
        m={}
        for (t,x),y in tab.items():
            for c,u,v in opts:
                if y+v+aft.get(s-t-c,-10**8)<L:continue
                key=(t+c,x[:who]+(x[who]+u,)+x[who+1:])
                m[key]=max(m.get(key,-1),y+v)
        tab=m
    return {x:y for (t,x),y in tab.items() if t==s and y>=L}
def order(x):
    return ' > '.join(' = '.join(num(i) for i in range(4) if x[i]==value) for value in sorted(set(x),reverse=True))
def validate_witnesses(h,vec):
    checks=[]
    for label,wit in json.loads(read('kunshan_reversal_witnesses.json')).items():
        y=h.copy()
        for a in wit['edits']:
            k=(a['expert_index']-1,idnum(a['alternative']),idnum(a['attribute']))
            assert list(y[k])==a['initial']
            y[k]=a['revised']
        delta=np.abs(y-h)
        assert y.min()>=0 and y.max()<=3 and (y[...,0]<=y[...,1]).all()
        assert delta.max()==1 and delta.sum()==184 and F(wit['cost_exact'])==F(92,3)
        assert int(disp(h).sum()-disp(y).sum())==2798 and scores(y) in vec
        assert all(F(a,720)==F(wit['scores_exact'][num(i)]) for i,a in enumerate(scores(y)))
        checks.append([label,*scores(y),order(scores(y))])
        if label=='recommended_plan_T_star':rec=y
    emit('witness_scores','witness Q1_720 Q2_720 Q3_720 Q4_720 order',checks)
    recorded=h.copy()
    changes=rows("recommended_adjustments")
    assert len(changes)==148
    for r in changes:
        key=int(r["expert_id"][-2:])-1,idnum(r["alternative"]),idnum(r["attribute"])
        assert list(recorded[key])==[int(r["initial_l"]),int(r["initial_r"])]
        recorded[key]=int(r["model_revised_l"]),int(r["model_revised_r"])
    assert np.array_equal(rec,recorded)
    return rec
def analyse():
    h=getdata()
    base=scores(h)
    scale=4*6*6*comb(len(h),2)
    gc0=1-F(int(disp(h).sum()),scale)
    assert scale==27360 and gc0==F(742,855)
    B=choices(h)
    assert len(B)==65
    K=288
    grids={(i,j):pair_grid(B,i,j,K) for i,j in combinations(range(4),2)}
    V=grids[0,1].max(axis=1)
    assert all(np.array_equal(A.max(axis=1),V) for A in grids.values())
    assert V[184]==2798 and V[:184].max()<2796
    print('Scaled gains, 183 and 184:',V[183:185],'GC at 183',gc0+F(int(V[183]),scale))
    vec=all_scores(h,B,184,2796)
    assert len(vec)==36 and set(vec.values())=={2798}
    y=validate_witnesses(h,vec)
    assert scores(y)==(469,547,482,490)
    sol=sorted(vec)
    emit('attainable_scores','Q1_720 Q2_720 Q3_720 Q4_720 D43_720 D31_720 order recommended',
         [[*x,x[3]-x[2],x[2]-x[0],order(x),int(x==scores(y))] for x in sol])
    print('Orders:',Counter(map(order,sol)), 'Joint margin pairs:',len(set((x[3]-x[2],x[2]-x[0]) for x in sol)))
    pair_rows=[]
    for row in rows('6pairs_table'):
        i,j=map(idnum,row['pair'].split(' - '))
        ds=[x[i]-x[j] for x in sol]
        assert F(min(ds),720)==F(row['full_lower_exact'])==F(row['max_gain_lower_exact'])
        assert F(max(ds),720)==F(row['full_upper_exact'])==F(row['max_gain_upper_exact'])
        assert int(0 in ds)==int(row['discrete_tie_attainable'])
        assert F(scores(y)[i]-scores(y)[j],720)==F(row['recommended_diff_exact'])
        pair_rows.append([num(i),num(j),scores(y)[i]-scores(y)[j],min(ds),max(ds),int(0 in ds),' '.join(map(str,sorted(set(ds))))])
    emit('pairwise_margins','first second rec_720 min_720 max_720 tie attainable_720',pair_rows)
    assert len(set(map(order,sol)))==4
    assert len(set((x[3]-x[2],x[2]-x[0]) for x in sol))==28
    assert int(V[183])==int(max(V[:184]))==2789
    single=np.zeros((4,6),dtype=int)
    for e,i,j in np.argwhere((h!=y).any(axis=-1)):
        a=h[:,i,j]
        single[i,j]=int(single[i,j]+np.abs(a-a[e]).sum()-np.abs(a-y[e,i,j]).sum()+np.abs(a[e]-y[e,i,j]).sum())
    gains=(disp(h)-disp(y)).sum(axis=-1)
    assert single.sum()==2126 and gains.sum()==2798
    changes=np.abs(y-h)
    lines=[]
    for i in range(4):
        lines.append([num(i),base[i],scores(y)[i],int(changes[:,i].any(axis=-1).sum()),int(changes[:,i].sum()),int(single[i].sum()),int((gains-single)[i].sum()),int(gains[i].sum())])
    print('By initiative:',lines)
    print('Change (attribute totals)',(y-h).sum(axis=(0,3)))
    emit('initiatives','id Q0_720 Qrec_720 cells steps standalone_27360 interaction_27360 total_27360',lines)
    emit('attribute_totals','id attribute initial_endpoint_sum terminal_endpoint_sum gain_27360',
         [[num(i),'C'+str(j+1),h[:,i,j].sum(),y[:,i,j].sum(),gains[i,j]] for i in range(4) for j in range(6)])
    def margin(i,j,s,L):
        row=grids[min(i,j),max(i,j)][s]
        change=int(np.nonzero(row>=L)[0][0 if i<j else -1])-K
        return base[i]-base[j]+(change if i<j else -change)
    low,high=F(90,100),F(98,100)
    data={}
    for L in range(ceil((low-gc0)*scale),ceil((high-gc0)*scale)+1):
        s=int(np.flatnonzero(V>=L)[0])
        bounds=[min(margin(i,j,s,L) for j in range(4) if j!=i) for i in range(4)]
        res=[margin(1,j,s,L) for j in (0,2,3)]
        win=next((num(i) for i,b in enumerate(bounds) if b>0),'none')
        data[L]=[L,max(low,gc0+F(L-1,scale)),min(high,gc0+F(L,scale)),s,F(s,6),*res,min(res),win,min(margin(i,j,s,L)*(-margin(j,i,s,L)) for i,j in combinations(range(4),2))<0]
    for entry in rows('thresholds_exact'):
        L=int(entry['L_min'])
        assert data[L][3]==int(entry['steps'])
        assert all(F(data[L][5+k],720)==F(entry['min_Q2'+j]) for k,j in enumerate('134'))
    for e in rows('threshold_sensitivity'):
        t=F(e['gc_target']); a=data[ceil((t-gc0)*scale)]
        assert a[3]==int(e['s_star']) and a[-2]==e['recommended_winner'] and int(a[-1])==int(e['full_any_reversal'])
    emit('threshold_grid','L left right steps cost m21_720 m23_720 m24_720 worst_720 unique_winner any_reversal',list(data.values()))
    print('Sweep',len(data),Counter(a[-2] for a in data.values()))
    assert len(data)==2190 and max(t for t,a in data.items() if a[-3]<=0)==1274
    assert data[1274][2]==F(12509,13680) and data[1274][-3]==-1 and data[1275][-3]==3
    assert min(x[-3] for l,x in data.items() if l>=1428)==7
    changes=[(l,str(x[1]),float(x[1]),x[-2]) for l,x in data.items() if l-1 not in data or data[l-1][-2]!=x[-2]]
    print('Last change in certified winner',changes[-1])
    print('Floor 92-98',min(x[-3] for l,x in data.items() if l>=1428))
    loo=rows('leave_one_expert_out')
    assert len(loo)==20 and all(int(r['X2_unique_invariant_winner']) for r in loo)
    n=sum(int(r['full_invariant_order']) for r in loo)
    rev=sum(int(r['full_any_reversal']) for r in loo)
    assert (n,rev)==(4,15)
    print('Deletion, invariant and reversal',n,rev)
    loo_table=[]
    for idx,e in enumerate(loo):
        assert int(e['omitted_expert'].split('-')[-1])==idx+1
        hh=np.delete(h,idx,axis=0)
        bc=choices(hh)
        lim=int(F(6*48*19,20))
        L=ceil(int(disp(hh).sum())-F(3,100)*4*6*6*comb(19,2))
        s0=scores(hh)
        mins={}
        for a,b in combinations(range(4),2):
            m=pair_grid(bc,a,b,lim)
            s=int(np.flatnonzero(m.max(axis=1)>=L)[0])
            assert int(e['s_star'])==s
            js=np.flatnonzero(m[s]>=L)
            mins[a,b]=s0[a]-s0[b]+int(js[0])-lim
            mins[b,a]=s0[b]-s0[a]-int(js[-1])+lim
        gap=min(mins[1,b] for b in (0,2,3))
        strict=all(max(mins[i,j],mins[j,i])>0 for i,j in combinations(range(4),2))
        rev=any(max(mins[i,j],mins[j,i])<0 for i,j in combinations(range(4),2))
        assert gap>0 and int(strict)==int(e['full_invariant_order']) and int(rev)==int(e['full_any_reversal'])
        loo_table.append([idx+1,s,F(s,6),F(gap,684),int(strict),int(rev)])
    emit('panel_deletions','omission steps cost worst_X2 strict_order any_reversal',loo_table)
    print('20 panel deletions confirmed.')
if __name__=='__main__':analyse()
