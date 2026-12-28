"""Recompute the archived optimization values, paired statistics and Figure 1 inputs."""
import csv,io,hashlib,json,math
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from statistics import median
import numpy as np
assert __debug__
base=Path(__file__).resolve().parents[1]
result=base/'reference/rq1'
def sha(s):return hashlib.sha256(s).hexdigest()
def read(n):return (base/'timing'/n).read_bytes()
def recorded(n):return (result/n).read_bytes()
def csvdata(n):return list(csv.DictReader(io.StringIO(recorded(n+'.csv').decode('utf-8-sig'))))
def write(n,d):
    with open(n,'w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(d[0]));wr.writeheader();wr.writerows(d)
env=json.loads(recorded('environment.json'))
su=json.loads(recorded('summary.json'))
assert su['mode']=='FORMAL' and su['status']=='PASS' and su['exceptions']==0 and su['records']==8988 and su['tasks']==810
assert env['threads']==1 and all(p['num_threads']==1 for p in env['pools'])
assert sha(read('run_rq1_fair.py'))==env['script_sha256']
assert read('MANIFEST.sha256')==recorded('input_manifest.sha256') and sha(read('MANIFEST.sha256'))==env['manifest_sha256']
for line in read('MANIFEST.sha256').decode().splitlines():
    code,name=line.split('  ',1);assert sha(read(name))==code
T={t['id']:t for t in csv.DictReader(io.StringIO(read('inputs/tasks.csv').decode()))}
X=np.load(io.BytesIO(read('inputs/matrices.npz')),allow_pickle=False)
assert len(T)==810
def solve(t):
    x=X[t['matrix']].astype(np.int64);q,m,n,_=x.shape
    g=int(t['g']); w=list(map(int,t['weights'].split()))
    assert (q,m,n)==tuple(int(t[s]) for s in ['q','m','n'])
    scale=2*g*m*math.comb(q,2)*sum(w)
    D=0;blocks=[]
    for i,j,k in np.ndindex(m,n,2):
        v,c=np.unique(x[:,i,j,k],return_counts=True)
        h=dict(zip(v.tolist(),c.tolist()))
        below=0;left=None
        for b in sorted(set(h)|{k-1 for k in h if k>0}):
            if left is not None:D+=w[j]*(b-left)*below*(q-below)
            left=b;below+=h.get(b,0)
            if b>=g:continue
            gain=lambda z:w[j]*(below*(q-below)-(below-z)*(q-below+z))
            opts=[(abs(z),gain(z)) for z in range(-h.get(b+1,0),1+h.get(b,0)) if gain(z)>0]
            if opts:blocks.append([(0,0)]+opts)
    cap=min(int(F(t['B'])*2*g),sum(max(a for a,y in b) for b in blocks))
    req=math.ceil(F(t['GC_target'])*scale)-(scale-D)
    if req<=0:return 'initial_met',0,F(scale-D,scale),0,0,0,1,0
    p=np.full(cap+1,-1,dtype=np.int64);p[0]=0
    states=1;arcs=0
    for b in blocks:
        u=np.full_like(p,-1)
        for s,gain in b:
            if s>cap:continue
            r=p[:cap+1-s]
            ok=(r>=0);arcs+=int(ok.sum())
            np.maximum(u[s:],r+gain,out=u[s:],where=ok)
        states+=int((u>=0).sum());p=u
    hits=np.flatnonzero(p>=req)
    j=int(hits[0] if len(hits) else p.argmax())
    return 'reachable' if len(hits) else 'unreachable',j,F(scale-D+int(p[j]),scale),len(blocks),cap,int(p[j]),states,arcs
results={}
for k,t in T.items():
    opt=solve(t);results[k]=opt
    assert opt[:3]==(t['ref_target_status'],int(t['ref_steps']),F(t['ref_terminal_gc'])),(k,opt)
    assert opt[3:5]+opt[-2:]==tuple(int(t['ref_'+a]) for a in ['M','P','states','arcs']),(k,opt)
print('Independent optimal values, costs, state and arc counts: 810/810.',flush=True)
runs=csvdata('runs')
assert len(runs)==8988 and Counter(r['method'] for r in runs)==su['method_counts']=={'GB':4050,'EF':4050,'EF-trim':750,'I-MILP':138}
mip={'initial_met':('skip_initial_met',''),'reachable':('0|0','0|0'),'unreachable':('2|0|0','NA|0|0')}
rng=np.random.default_rng([660002,1])
d=defaultdict(list);i=0
for j,ix in enumerate(rng.permutation(810),1):
    k=sorted(T)[ix];t=T[k];baseline=t['variant']=='base' or t['block']=='G'
    alg=['GB','EF']+(['EF-trim'] if baseline else [])
    seq=list(rng.permutation(alg))
    ins=int(rng.integers(len(alg)+1)) if 'I-MILP' in t['methods'] else None
    for rep in range(1,6):
        trial=seq.copy()
        if rep==1 and ins!=None:trial.insert(ins,'I-MILP')
        for pos,method in enumerate(trial,1):
            r=runs[i];i+=1
            assert (k,j,rep,pos,method)==(r['task_id'],int(r['task_order']),int(r['rep']),int(r['position']),r['method'])
            assert all(t[f]==r[f] for f in ['block','profile','seed','variant','q','g'])
            assert r['status']=='ok' and 0<float(r['ms'])<=120000
            assert (r['target_status'],int(r['steps']),F(r['terminal_gc']))==results[k][:3]
            if method=='I-MILP':assert (r['milp_status'],r['gap'])==mip[r['target_status']]
            d[k,method].append(float(r['ms']))
        seq=seq[1:]+seq[:1]
assert i==len(runs)
med={k:median(v) for k,v in d.items()}
tab=csvdata('task_medians')
assert len(tab)==len(med)==1908
for r in tab:
    key=(r['task_id'],r['method'])
    assert float(r['median_ms'])==med[key] and float(r['first_ms'])==d[key][0] and int(r['reps'])==len(d[key])
invar=csvdata('grade_invariance')
assert len(invar)==150 and len({a['task'] for a in invar})==150
for seed in set(t['seed'] for t in T.values()):
    rs=[r for r in invar if r['seed']==seed]
    assert {int(r['g']) for r in rs}=={3,15,63,255,1023}
    assert len(set(r['signature'] for r in rs))==1
    for r in rs:
        k=r['task'];o=results[k]
        assert [int(r[h]) for h in ['steps','M','P','Y_star','states','arcs']]==[o[1],*o[3:]]
        assert T[k]['seed']==seed and T[k]['g']==r['g']
    assert all(len({r[f] for r in rs})==1 for f in ('steps','M','P','Y_star','states','arcs'))
def panel(t):
    if t['variant']=='base':return [('scaled',25),('fixed',25),('grades',3)]
    if t['block']=='G':return [('grades',int(t['g']))]
    if t['variant'].startswith('q'):return [(t['variant'].split('_')[-1],int(t['q']))]
    return []
cells=defaultdict(list)
for (k,m),val in med.items():
    if m=='I-MILP':continue
    for pane,x in panel(T[k]):
        if pane=='grades' or m!='EF-trim':cells[pane,x,m].append(val)
assert len(cells)==35
fig=[]
for (pane,x,m),a in sorted(cells.items()):
    assert len(a)==30
    lo,mid,hi=np.percentile(a,[25,50,75])
    fig.append(dict(panel=pane,x=x,method=m,n=30,q25_ms=lo,median_ms=mid,q75_ms=hi))
for x,y in zip(fig,csvdata('figure1_data'),strict=True):
    assert all(str(x[h])==y[h] or math.isclose(float(x[h]),float(y[h]),abs_tol=1e-10) for h in x)
write('figure1_verified.csv',fig)
print('Schedule, solver log, medians, invariance and Figure 1 verified.',flush=True)
S=[k for k,t in T.items() if t['block']=='S' and results[k][0]!='initial_met']
assert Counter(results[k][0] for k in S)=={'reachable':435,'unreachable':235}
def subgroup(g):
    if g.startswith('G_g'):return [k for k,t in T.items() if ('grades',int(g[3:])) in panel(t)]
    if g=='S_nontrivial':return S
    if g=='S_MILP_first':return [k for k in S if (k,'I-MILP') in d]
    if g.startswith('S_q'):return [k for k in S if T[k]['q']==g[3:]]
    if g.startswith('S_profile_'):return [k for k in S if T[k]['profile']==g.split('_')[-1]]
    return [k for k in S if results[k][0]==g[2:]]
def bounds(keys,vals):
    groups=defaultdict(lambda:defaultdict(list))
    for k,x in zip(keys,vals):groups[T[k]['profile']][T[k]['seed']].append(x)
    v=[[np.array(groups[p][s]) for s in sorted(groups[p])] for p in sorted(groups)]
    generator=np.random.default_rng(660001)
    boots=np.empty(10000)
    for j in range(len(boots)):
        samples=[]
        for a in v:samples.extend(a[i] for i in generator.choice(len(a),size=len(a),replace=True))
        boots[j]=np.median(np.concatenate(samples))
    return np.percentile(boots,[2.5,97.5])
checks=[]
for r,u in zip(csvdata('paired_ratios'),su['ratios'],strict=True):
    g=r['group'];keys=subgroup(g);m=r['ratio'].split('/')[0]
    assert g==u['group'] and r['ratio']==u['ratio']
    a,b=[np.array([d[k,f][0] if m=='I-MILP' else med[k,f] for k in keys]) for f in [m,'GB']]
    stats=dict(eligible=len(a),paired=len(a),method_median_ms=median(a),GB_median_ms=median(b),paired_median_ratio=median(a/b),GB_faster=int(sum(a>b)))
    if r['ci025']:stats['ci025'],stats['ci975']=bounds(keys,a/b)
    for h,v in stats.items():assert abs(float(r[h])-v)<1e-10 and abs(float(u[h])-v)<1e-10,(g,h,v)
    checks.append(dict(group=g,ratio=r['ratio'],**stats))
assert len(checks)==22
write('ratios_verified.csv',checks)
print('All ratios and intervals agree. Number of CIs:',sum('ci025' in r for r in checks))
for var in ['q200_fixed','q200_scaled']:
    keys=[k for k,t in T.items() if t['variant']==var]
    print(var, 'M, states, arcs, GB time',*[median(results[k][i] for k in keys) for i in [3,6,7]],median(med[k,'GB'] for k in keys))
print('MILP status',Counter(r['milp_status'] for r in runs if r['method']=='I-MILP'))
print('Execution order sensitivity on S')
for rep in [1,2,3,4,5]:
    print(rep,median(d[k,'EF'][rep-1]/d[k,'GB'][rep-1] for k in S))
print('Excluding first repetition:',median(median(d[k,'EF'][1:])/median(d[k,'GB'][1:]) for k in S))
print('Median relative time saved versus EF',median(1-med[k,'GB']/med[k,'EF'] for k in S))
print('Sum of measured calls in s',sum(float(r['ms']) for r in runs)/1000)
