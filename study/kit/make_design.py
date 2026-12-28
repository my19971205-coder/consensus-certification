"""Section 6 design v2. Build input matrices and manifests. No benchmarks.
Run with --candidate PATH_TO_CANDIDATE --out NEW_DIRECTORY.
Requires Python 3.10+, candidate requirements. Never run with python -O.
"""
from __future__ import annotations
import argparse, csv, json, sys, hashlib, math, itertools
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import numpy as np

# Independent 6-class synthetic share baseline (v2-indep, fixed attribute order, gcd-reduced per n)
W=(16,17,19,21,23,24)
T=F(97,100)
dens=(6,12,22)
ROOT={'S':610000,'R':620000,'Q':630000,'D':640000,'V':650000}
def rng(seed,channel):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,channel])))
def sample(seed,q,m,n,profile):
    # Row-major cells. Shared centres, positions and expert shocks for nested q.
    r=rng(seed,0)
    r2=rng(seed,1)
    K=(m*n*dens[profile]+12)//24
    centre=r.integers(0,3,size=(m,n))
    base=np.stack((centre,centre+1),-1)
    loc=r.choice(m*n,K,replace=False)
    H=np.broadcast_to(base,(q,m,n,2)).copy()
    # Per selected cell: keep with .30, translate +/-1 or collapse to
    # one of its endpoints with .175 each. Translation clips endpoints.
    code=r2.integers(0,40,size=(q,K))
    for c,id0 in enumerate(loc):
        i,j=divmod(int(id0),n)
        a=int(centre[i,j])
        cand=np.clip(np.array([(a,a+1),(a-1,a),(a+1,a+2),(a,a),(a+1,a+1)]),0,3)
        H[:,i,j,:]=cand[np.searchsorted([12,19,26,33],code[:,c],side="right")]
    return H.astype(np.int16)
def near(H,seed):
    # Perturb one legal endpoint in a copy of X1. No post-solution filtering.
    out=H.copy()
    out[:,1]=out[:,0]
    edits=[]
    for e,j,k in np.ndindex(len(out),out.shape[2],2):
        for d in (-1,1):
            l,u=map(int,out[e,1,j])
            l,u=(l+d,u) if k==0 else (l,u+d)
            if 0<=l<=u<=3: edits.append((e,j,l,u))
    e,j,l,u=edits[int(rng(seed,2).integers(len(edits)))]
    out[e,1,j]=(l,u)
    return out
def store(H):
    H=np.ascontiguousarray(H,dtype='<i2')
    key='h'+hashlib.sha256((str(H.shape)+'|').encode()+H.tobytes()).hexdigest()[:24]
    if key in arrays: assert np.array_equal(arrays[key],H)
    else: arrays[key]=H
    return key
def add(uid,H,seed,group,weight,B,target,methods,**more):
    q,m,n,_=H.shape
    assert n==len(weight) and min(weight)>0 and H.shape[-1]==2
    g=more.pop('g',3)
    assert np.all(H[...,0]<=H[...,1]) and H.min()>=0 and H.max()<=g
    assert B>=0 and F(0)<target<=1
    weight=list(map(int,weight))
    d=math.gcd(*weight)
    weight=[x//d for x in weight]
    active=int(np.any(H!=H[:1],axis=(0,3)).sum())
    design.append(dict(id=uid,block=uid[0],seed=seed,profile=group,matrix=store(H),q=q,m=m,n=n,g=g,
        weights=' '.join(map(str,weight)),p=len(set(weight)),W=sum(weight),a_max=max(weight),
        B=str(B),GC_target=str(target),active_cells=active,methods=methods,**more))
def small():
    # Evaluate only to calibrate the gate. Independent ordered-interval enumeration.
    for ix,(q,m,n,g) in enumerate(itertools.product([2,3,4],[2,3],[1,2],[1,2,3])):
        seed=ROOT['V']+ix
        r=rng(seed,0)
        opts=np.array([(a,b) for a in range(g+1) for b in range(a,g+1)],dtype=np.int16)
        for attempt in range(500):
            h=np.repeat(opts[r.integers(len(opts),size=(1,m,n))],q,axis=0)
            for k in r.choice(m*n,(2 if q==2 else 1),replace=False):
                i,j=divmod(int(k),n)
                h[:,i,j]=opts[r.integers(len(opts),size=q)]
            active=np.any(h!=h[:1],axis=(0,3))
            if not active.any():continue
            choices=[opts[abs(opts-h[e,i,j]).max(1)<=1] if active[i,j] else [h[e,i,j]] for e,i,j in np.ndindex(q,m,n)]
            N=math.prod(map(len,choices))
            if N>20000:continue
            w=[1,3][:n]
            denom=2*g*m*math.comb(q,2)*sum(w)
            x,y=np.triu_indices(q,k=1)
            def gc_num(arr):
                return denom-(abs(arr[:,x]-arr[:,y]).sum(axis=(1,4))@np.array(w)).sum(axis=1)
            start=int(gc_num(h[None])[0])
            if start<=0:continue
            allh=np.array(list(itertools.product(*choices)),dtype=np.int16).reshape(-1,q,m,n,2)
            costs=abs(allh-h).sum(axis=(1,2,3,4))
            values=gc_num(allh)
            if values.max()<=start:continue
            target=(int(values.max())+start+1)//2
            s=int(costs[values>=target].min())
            for label,cap,t in [('met',s,start),('hit',s,target),('miss',s-1,target)]:
                add(f'V{ix:02d}_{label}',h,seed,'tiny',w,F(cap,2*g),F(t,denom),
                    'ENUM|A-MILP|I-MILP|EF|GB'+('|LD|WC|R-MILP' if label=='hit' else ''),
                    g=g,variant=label,enum_count=N,draw=attempt,query='all_directed' if label=='hit' else 'optimization')
            break
        else: raise ValueError('tiny gate construction failed')
def scale():
    # Baseline + 8 q + 6 n + 2 m + 4 B + 2 targets = 23.
    settings=[('base',25,4,6,60,T)]
    for q in (10,50,100,200):
        settings.extend([(f'q{q}_fixed',q,4,6,60,T),(f'q{q}_scaled',q,4,6,F(12*q,5),T)])
    for n in (3,12,24):
        settings.extend([(f'n{n}_fixed',25,4,n,60,T),(f'n{n}_scaled',25,4,n,10*n,T)])
    for m in (2,8):settings.append((f'm{m}',25,m,6,15*m,T))
    for b in (15,30,45,90):settings.append((f'B{b}',25,4,6,b,T))
    for t in (90,94):settings.append((f'T{t}',25,4,6,60,F(t,100)))
    assert len(settings)==len(set(i[1:] for i in settings))==23
    for a in range(30):
        seed=ROOT['S']+a
        for label,q,m,n,b,t in settings:
            h=sample(seed,q,m,n,a%3)
            add(f'S{a:02d}_{label}',h,seed,dens[a%3],(W*4)[:n],b,t,
                'EF|GB'+('|I-MILP' if a<6 else ''),variant=label,query='optimization')
        for g in (15,63,255,1023):
            add(f'G{a:02d}_{g}',sample(seed,25,4,6,a%3),seed,dens[a%3],W,F(180,g),1-(1-T)*F(3,g),'EF|GB',
                variant='padding',g=g,query='optimization')
def weights(seed,mode):
    by_p={1:[1]*6,2:[17]*3+[23]*3,3:[16,16,21,21,23,23],6:[16,17,19,21,23,24]}
    perm=rng(seed,3).permutation(6)
    items=[(f'p{p}',[w[i] for i in perm]) for p,w in by_p.items() if mode=='R' or p in (1,6)]
    if mode=='R':
        for k in (10,100):
            w=[k*v for v in by_p[6]]
            w[0]+=1
            w[1]-=1
            items.append((f'k{k}',[w[i] for i in perm]))
    return items
def certification(mode):
    for a in range(30 if mode=='R' else 9):
        seed=ROOT[mode]+a
        cross_size=set(range(4))
        group_start=len(design)
        for q in ([12] if mode=='R' else [25,50,100]):
            b=F(q*12,5)
            h=sample(seed,q,4,6,a%3)
            fronts={}
            for label,w in weights(seed,mode):
                # T=1 yields the whole forward row for nonunanimous data.
                t=solve(h,w,3,b,F(1))
                cross_size.intersection_update(bnd.alternative for bnd in t.boundaries)
                rec={}
                top=0
                for s,y in enumerate(t.V_table[-1]):
                    if y is not None and int(y)>top:
                        rec[s]=(int(y),top)
                        top=int(y)
                fronts[label]=(w,t,rec)
            common=set.intersection(*[set(r) for _,t,r in fronts.values()])
            ok=[s for s in common if all(r[s][0]-r[s][1]>=3 for _,t,r in fronts.values())]
            if not ok:raise ValueError(('No common strict record',mode,a,q))
            anchor=min(max(r) for _,t,r in fronts.values())
            s=min(ok,key=lambda v:(abs(5*v-3*anchor),v))
            for label,(w,t,r) in fronts.items():
                y,prev=r[s]
                for level in ([0,1,2] if mode=='R' else [1]):
                    tau=(y-prev-1)*level//2
                    L=y-tau
                    target=t.initial_gc_exact+F(L,t.Lambda)
                    assert prev<L<=y and t.initial_gc_exact<target<=1
                    algs=['LD','WC']
                    if mode=='R' and a<6 and label.startswith('p'):algs+=['R-MILP']
                    if mode=='R' and a<9 and label in ('p1','p2') and level==1:
                        algs+=['WC-U']
                        if label=='p1':algs+=['WC-D']
                    add(f'{mode}{a:02d}_{q}_{label}_{level}',h,seed,dens[a%3],w,b,target,'|'.join(algs),
                        variant=label,query='X1-X2',slack_level=['zero','mid','max'][level],
                        s_design=s,Y_star_design=y,Y_prev_design=prev,L_design=L,tau_design=tau,
                        M_design=t.M,trace_cells=t.M*(s+1)*(tau+1))
        # Select from boundary incidence alone, before timing and ranking. Use one pair across all q.
        if len(cross_size)<2:
            raise ValueError(('No common pair with both sides active',seed))
        i,k=sorted(cross_size)[:2]
        for r in design[group_start:]:
            r['query']=f'X{i+1}-X{k+1}'
def decisions():
    for a in range(150):
        seed=ROOT['D']+a
        H=sample(seed,25,4,6,a%3)
        add(f'D{a:03d}',H,seed,dens[a%3],W,60,T,'GB|WC|A|B|C|CSS|MCC|Zhang|Guo|Dong',variant='general',query='full_vs_max')
        add(f'N{a:03d}',near(H,seed),seed,dens[a%3],W,60,T,'GB|WC',variant='close_X1_X2',query='full_vs_max')
def read_case(row,npz):
    """Pass read_case(row, npz) as **kwargs to solve_grade_boundary_dp."""
    return dict(h=npz[row['matrix']].astype(int),weights=list(map(int,row['weights'].split())),
        g=int(row['g']),budget=F(row['B']),gc_star=F(row['GC_target']))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must stay enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.candidate.resolve()))
    from src.grade_boundary_dp import solve_grade_boundary_dp as solve
    design,arrays=[],{}
    small()
    scale()
    certification('R')
    certification('Q')
    decisions()
    assert len(set(r['id'] for r in design))==len(design)
    assert Counter(r['block'] for r in design)==dict(V=108,S=690,G=120,R=540,Q=54,D=150,N=150)
    dest=args.out
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'manifest.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in design for k in row)))
        wr.writeheader()
        wr.writerows(design)
    np.savez_compressed(dest/'matrices.npz',**arrays)
    print('Tasks',len(design),'stored tensors',len(arrays))
    print('Control subset sizes',Counter(m for r in design for m in r['methods'].split('|')))
    print('Largest dense recovery trace (cell count)',max(r.get('trace_cells',0) for r in design))

