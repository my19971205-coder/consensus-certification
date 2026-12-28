"""Independent integer frontier, no project imports."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
import csv
from fractions import Fraction as F
from itertools import permutations
from collections import Counter
from math import comb,ceil
import numpy as np
assert __debug__
def data(f):
    with open(f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))

X=np.load(root/'study/kit/inputs/matrices.npz',allow_pickle=False)
meta={t['id']:t for t in data(root/'study/kit/protocol/benchmark.csv')}
pair={ (r['task_id'],int(float(r['i']))-1,int(float(r['k']))-1): (F(r['L_plus_exact']),F(r['L_full_exact'])) for r in data('pairs.csv')}
out=[]
n=Counter()
for row in data('panels.csv'):
    key=row['task_id']; t=meta[key]
    h=X[t['matrix']].astype(int);q,m,nattr,_=h.shape
    g=int(t['g']);w=list(map(int,t['weights'].split()))
    denom=2*g*q*sum(w); scale=2*g*m*sum(w)*comb(q,2)
    Q=[int(a) for a in h.sum(axis=(0,3))@w]
    base=scale-int(np.abs(h[:,None]-h[None,:]).sum(axis=(0,1,2,4))@w)//2
    assert F(base,scale)==F(row['initial_gc_exact'])
    target=F(t['GC_target']); L=ceil(target*scale)-base
    blocks=[]
    for i,j,k in np.ndindex(m,nattr,2):
        v=h[:,i,j,k]
        c=np.bincount(v,minlength=g+1).tolist()
        for b in range(g):
            lo=sum(c[:b+1])
            vs=[(0,0,0)]
            for z in range(-c[b+1],c[b]+1):
                y=w[j]*(lo*(q-lo)-(lo-z)*(q-lo+z))
                if y>0:vs.append((abs(z),y,z*w[j]))
            if len(vs)>1:blocks.append((i,vs))
    # Exact suffix gain, higher than or equal to L only at admissible step counts.
    C=min(int(2*g*F(t['B'])),sum(max(x[0] for x in b) for _,b in blocks))
    U=np.full((len(blocks)+1,C+1),-10**10,dtype=np.int64);U[-1,0]=0
    for b in reversed(range(len(blocks))):
        for cost,val,_ in blocks[b][1]:
            if cost<=C:np.maximum(U[b,cost:],U[b+1,:C+1-cost]+val,out=U[b,cost:])
    hit=np.flatnonzero(U[0]>=L)
    if L<=0 or len(hit)==0:
        assert row['target_status']==('initial_met' if L<=0 else 'unreachable')
        n[row['target_status']]+=1
        continue
    s=int(hit[0]);Y=int(U[0,s])
    assert s==int(row['s_star']) and F(base+Y,scale)==F(row['terminal_gc_exact'])
    n[key[0]]+=1
    # For each (steps, total gain) keep the componentwise envelope, never
    # assuming that one plan realizes all directed minima at once.
    pairs=list(permutations(range(m),2))
    layer={(0,0):[Q[i]-Q[k] for i,k in pairs]}
    for b,(i0,options) in enumerate(blocks):
        nxt={}
        pos=[(a,int(i==i0)-int(k==i0)) for a,(i,k) in enumerate(pairs) if i0 in (i,k)]
        for (spent,gain),v in layer.items():
            for cost,val,d in options:
                st=spent+cost; y=gain+val
                if st>s or y+U[b+1,s-st]<L:continue
                upd=v.copy()
                for a,sign in pos:upd[a]+=sign*d
                if (st,y) in nxt:upd=list(map(min,upd,nxt[st,y]))
                nxt[st,y]=upd
        layer=nxt
    assert max(layer)==(s,Y)
    for a,(i,k) in enumerate(pairs):
        plus=layer[s,Y][a]; full=min(v[a] for v in layer.values())
        assert (F(plus,denom),F(full,denom))==pair[key,i,k]
        n['margins']+=2
        if plus>0>=full:
            bad=max(y for (st,y),v in layer.items() if v[a]<=0)
            assert L<=bad<Y
            out.append([key,i+1,k+1,s,F(full,denom),F(plus,denom),F(base+bad,scale),F(base+Y,scale),F(base+bad,scale)-target,F(base+bad+1,scale),Y-bad])
print(n)
assert n['margins']==6120 and n['D']==101 and n['N']==104 and n['H']==50
with open('pair_cutoffs.csv','x',newline='') as h:
    writer=csv.writer(h)
    writer.writerow('task i k steps min_full min_plus cutoff_exclusive max_gc cutoff_minus_target next_grid_target slack_gap'.split())
    writer.writerows(out)
print('affected pairs',Counter(r[0][0] for r in out))
print('D022',[r for r in out if r[0]=='D022'])
print('affected tasks',Counter(u[0] for u in set(r[0] for r in out)))
