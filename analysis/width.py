"""Conditional case check. Uses only admissible interval destinations and histogram states.
No solver or grade-boundary implementation imported.
"""
from pathlib import Path
base=Path(__file__).resolve().parents[1]
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from collections import Counter,defaultdict
import csv,itertools,json,numpy as np
from fractions import Fraction as F
from math import ceil
assert __debug__
def rows(path):
    with open(path,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
raw=rows(base/'study/candidate/data/kunshan_evaluations.csv')
q=20
H=defaultdict(list)
for row in raw:
    H[int(row['alternative'][1:])-1,int(row['attribute'][1:])-1].append((int(row['initial_l']),int(row['initial_r'])))
assert len(H)==24 and all(len(x)==q for x in H.values())
widths=Counter(b-a for X in H.values() for a,b in X)
print('Widths in the data',widths)
assert widths=={0:124,1:356}
for key,rec in json.load(open(base/'reference/kunshan/kunshan_reversal_witnesses.json')).items():
    print('witness',key,'largest width among revisions',max(t['revised'][1]-t['revised'][0] for t in rec['edits']))
terms=[(i,j) for i in range(4) for j in range(i,min(i+2,4))]
denom=27360
def dist(x,y):return abs(x[0]-y[0])+abs(x[1]-y[1])
D=np.array([[dist(x,y) for y in terms] for x in terms],dtype=np.int64)
def phi(x):return sum(dist(u,v) for u,v in itertools.combinations(x,2))
def options(X):
    # Keep the least cost of each feasible histogram. Encode its seven counts in base 21.
    states={0:0}
    for a,b in sorted(X):
        nxt={}
        for j,(u,v) in enumerate(terms):
            if abs(a-u)>1 or abs(b-v)>1:continue
            val=dist((a,b),(u,v)); inc=(q+1)**j
            for code,cost in states.items():
                key=code+inc
                if cost+val<nxt.get(key,10**6):nxt[key]=cost+val
        states=nxt
    code=np.array(list(states),dtype=np.int64)
    A=np.array([(code//(q+1)**j)%(q+1) for j in range(len(terms))]).T
    assert np.all(A.sum(axis=1)==q)
    gain=phi(X)-((A@D)*A).sum(axis=1)//2
    diff=A@np.array(list(map(sum,terms)))-sum(map(sum,X))
    t=defaultdict(dict)
    for cost,y,d in zip(states.values(),gain.tolist(),diff.tolist()):
        t[cost][d]=max(y,t[cost].get(d,-10**6))
    prev=-1; choices=[]
    for cost,x in sorted(t.items()):
        # At minimum cost only a cheaper option with at least as much gain dominates.
        choices.extend((cost,d,y) for d,y in x.items() if y>prev)
        prev=max(prev,max(x.values()))
    return choices
B=[(i,options(X)) for (i,j),X in sorted(H.items())]
s0=tuple(sum(sum(x) for (k,j),X in H.items() if k==i for x in X) for i in range(4))
base=denom-sum(map(phi,H.values()))
s=184;L=ceil(denom*F(97,100))-base
suffix=[{0:0}]
for i,opts in B[::-1]:
    u={}
    for c,d,y in opts:
        for step,g in suffix[-1].items():
            if step+c<=s:u[step+c]=max(u.get(step+c,-1),g+y)
    suffix.append(u)
print('target',L,'best before 184',max(y for c,y in suffix[-1].items() if c<s),'at 184',suffix[-1].get(s))
assert max(y for c,y in suffix[-1].items() if c<s)<L
layer={(0,s0):0}
for idx,(i,opts) in enumerate(B):
    nxt={}
    for (t,v),a in layer.items():
        for c,d,y in opts:
            if a+y+suffix[len(B)-1-idx].get(s-t-c,-10**6)<L:continue
            key=t+c,v[:i]+(v[i]+d,)+v[i+1:]
            nxt[key]=max(nxt.get(key,-1),a+y)
    layer=nxt
assert all(t==184 and a>=L for (t,v),a in layer.items())
print('vectors',len(layer),'best gain per vector',Counter(layer.values()))
with open('width_scores.csv','x',newline='') as h:
    w=csv.writer(h);w.writerow(('Q1_720','Q2_720','Q3_720','Q4_720','best_gain_27360'))
    for (t,v),a in sorted(layer.items()):w.writerow([*v,a])
