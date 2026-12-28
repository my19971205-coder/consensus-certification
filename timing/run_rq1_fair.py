"""One entry point for a fresh paired RQ1 run. Does not write to the original repository."""
import os,sys,csv,json,time,hashlib,zipfile,platform,uuid,datetime,argparse,gc
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from statistics import median
if not __debug__:raise RuntimeError("Run without -O and PYTHONOPTIMIZE.")
THREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')
for name in THREADS:os.environ[name]='1'
try:
    import numpy as np,scipy,sklearn,pandas,threadpoolctl
    from threadpoolctl import threadpool_info,threadpool_limits
except ImportError as e:
    raise SystemExit(str(e)+'\nUse the original Python 3.12 environment or install requirements.txt.')
import engine
from engine import reference_endpoint_dp as ef,trimmed_ef as tr
from engine.grade_boundary_dp import solve_grade_boundary_dp
from engine.interval_milp import run_i_milp_timed
from engine.metrics_and_attribution import apply_plan,global_consensus_exact,plan_cost_exact
ROOT=Path(__file__).resolve().parent
GB,EF,TR,IM='GB','EF','EF-trim','I-MILP'
FUN={GB:solve_grade_boundary_dp,EF:ef.solve_endpoint_frontier_dp,TR:tr.solve_endpoint_frontier_dp,IM:run_i_milp_timed}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=True),encoding='utf8')
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def save(p,rs):
    if not rs:return
    with p.open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def metadata():
    pools=[{k:v.get(k) for k in ('internal_api','prefix','version','num_threads')} for v in threadpool_info()]
    assert all(p['num_threads']==1 for p in pools),pools
    try:
        from scipy.optimize._highspy import _core
        hv=_core._Highs().version()
    except Exception:hv='bundled in SciPy '+scipy.__version__
    return dict(os=platform.platform(),arch=platform.machine(),processor=platform.processor(),
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                pandas=pandas.__version__,sklearn=sklearn.__version__,threadpoolctl=threadpoolctl.__version__,
                highs=hv,threads=1,pools=pools,logical_cores=os.cpu_count(),timer='perf_counter_ns')
def inputs():
    for line in (ROOT/'MANIFEST.sha256').read_text(encoding='utf8').splitlines():
        val,name=line.split('  ',1)
        if sha(ROOT/name)!=val:raise RuntimeError('Input mismatch: '+name+'. Extract the supplied ZIP again.')
    tasks=read(ROOT/'inputs/tasks.csv')
    assert len(set(t['id'] for t in tasks))==len(tasks)==810
    assert Counter(t['block'] for t in tasks)=={'S':690,'G':120}
    assert sum(IM in t['methods'] for t in tasks)==138
    assert Counter(t['ref_target_status'] for t in tasks if t['block']=='S')==dict(initial_met=20,reachable=435,unreachable=235)
    with np.load(ROOT/'inputs/matrices.npz',allow_pickle=False) as z:
        matrices={k:z[k].astype(int) for k in z.files}
    return tasks,matrices
def arguments(t,X):return (X[t['matrix']].copy(),list(map(int,t['weights'].split())),int(t['g']),F(t['B']),F(t['GC_target']))
def schedule(tasks):
    tasks=sorted(tasks,key=lambda t:t['id'])
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([660002,1])))
    for j in rng.permutation(len(tasks)):
        t=tasks[j];dps=[GB,EF]
        if t['block']=='G' or t['variant']=='base':dps.append(TR)
        order=[dps[j] for j in rng.permutation(len(dps))]
        first=order.copy()
        if IM in t['methods']:first.insert(int(rng.integers(0,len(order)+1)),IM)
        yield t, [(r+1,k+1,m) for r in range(5) for k,m in enumerate(first if r==0 else order[r%len(order):]+order[:r%len(order)])]
def timed(m,args):
    if m==EF:ef._move_counts.cache_clear()
    elif m==TR:tr._move_counts.cache_clear()
    params=(engine,*args,120.) if m==IM else args
    fn=FUN[m]
    tick=time.perf_counter_ns()
    res=fn(*params)
    ns=time.perf_counter_ns()-tick
    return (vars(res) if m==GB else res),ns
def verify(r,args,t=None):
    h,w,g,B,goal=args
    y=r['revised_matrix'];plan=r['plan']
    assert np.array_equal(y,apply_plan(h,plan,g))
    assert y.shape==h.shape and y.min()>=0 and y.max()<=g and np.all(y[...,0]<=y[...,1])
    assert np.abs(y-h).max()<=1
    assert not np.any((y!=h)&(h==h[:1]).all(axis=(0,3))[None,:,:,None])
    s=int(np.abs(y-h).sum())
    assert s==int(r.get('s_star',r.get('steps')))
    assert F(s,2*g)==plan_cost_exact(plan,g)==r['cost_exact']<=B
    a=global_consensus_exact(y,w,g)
    if r['terminal_gc_exact'] is not None:assert r['terminal_gc_exact']==a
    assert (a>=goal)==bool(r['target_met'])
    if t:
        assert (s,a,int(a>=goal))==(int(t['ref_steps']),F(t['ref_terminal_gc']),int(t['ref_target_met'])),t['id']
    return s,a
def verify_structure(r,t):
    if t['ref_target_status']=='initial_met':return None
    mask=r['V_table']>=0
    states=int(mask.sum())
    arcs=sum(int(mask[j,:r['P']+1-abs(z)].sum()) for j,b in enumerate(r['boundaries']) for z in b.choices if abs(z)<=r['P'])
    assert [r['M'],r['P'],states,arcs]==[int(t['ref_'+k]) for k in ('M','P','states','arcs')],t['id']
    return (states,arcs,r['M'],r['P'],r['s_star'],r['Y_star'],tuple((b.alternative,b.attribute,b.endpoint_type,b.grade_h,b.choices,tuple(b.y_values[z] for z in b.choices)) for b in r['boundaries']))
def warmup(X):
    a=(X['warmup'].copy(),[16,17,19,21,23,24],3,F(60),F(97,100))
    vals=[]
    for m in (GB,EF,TR,IM):
        r,_=timed(m,a)
        if r.get('status','ok')!='ok':raise RuntimeError('Warm-up failed: '+m)
        vals.append(verify(r,a))
    assert len(set(vals))==1
    gc.collect()
def ci(rows,draws):
    # Cluster bootstrap, sampling whole seeds with replacement within disagreement profiles.
    by=defaultdict(lambda:defaultdict(list))
    for profile,seed,v in rows:by[str(profile)][int(seed)].append(v)  # match v3.1 string sort of strata
    if not by:return None
    A=[[np.array(b[k]) for k in sorted(b)] for _,b in sorted(by.items())]
    rng=np.random.default_rng(660001)
    v=np.empty(draws)
    for i in range(draws):
        v[i]=np.median(np.concatenate([g[k] for g in A for k in rng.integers(0,len(g),size=len(g))]))
    return np.quantile(v,[.025,.975]).tolist()
def summarize(out,tasks,smoke):
    rows=read(out/'runs.csv')
    tt=defaultdict(list);ran=Counter();miss=[]
    for r in rows:
        key=(r['task_id'],r['method'])
        ran[key]+=1
        if r['status']=='ok':tt[key].append(float(r['ms']))
        else:miss.append(r)
    assert len(rows)==len(set((r['task_id'],r['method'],r['rep']) for r in rows))
    med=[];fig=defaultdict(list)
    for t in tasks:
        for m in (GB,EF,TR,IM):
            key=(t['id'],m)
            needed=(1 if IM in t['methods'] else 0) if m==IM else (0 if m==TR and t['block']!='G' and t['variant']!='base' else 5)
            assert ran[key]==needed
            if not needed or len(tt[key])!=needed:continue
            y=median(tt[key])
            med.append(dict(task_id=t['id'],method=m,block=t['block'],variant=t['variant'],profile=t['profile'],seed=t['seed'],q=t['q'],g=t['g'],target_status=t['ref_target_status'],reps=needed,median_ms=y,first_ms=tt[key][0],states=t['ref_states'] if m==GB else '',arcs=t['ref_arcs'] if m==GB else ''))
            if m==IM:continue
            for panel in ['fixed','scaled']:
                if m!=TR and (t['variant']=='base' or t['variant']==('q'+t['q']+'_'+panel)):
                    fig[panel,int(t['q']),m].append(y)
            if t['variant']=='base' or t['block']=='G':fig['grades',int(t['g']),m].append(y)
    save(out/'task_medians.csv',med)
    line=[]
    for (panel,x,m),a in sorted(fig.items()):
        if not smoke and not miss:assert len(a)==30
        q=np.quantile(a,[.25,.50,.75])
        line.append(dict(panel=panel,x=x,method=m,n=len(a),q25_ms=q[0],median_ms=q[1],q75_ms=q[2]))
    save(out/'figure1_data.csv',line)
    S=[t for t in tasks if t['block']=='S' and t['ref_target_status']!='initial_met']
    data=[]
    def compare(group,sub,m,boot=True):
        pairs=[]
        for t in sub:
            a,b=tt[t['id'],m],tt[t['id'],GB]
            if len(b)!=5 or len(a)!=(1 if m==IM else 5):continue
            u,v=(a[0],b[0]) if m==IM else (median(a),median(b))
            pairs.append((u,v,t['profile'],t['seed'],u/v))
        if not pairs:return
        lo,hi=ci([p[2:] for p in pairs],10000) if boot and not smoke else ('','')
        data.append(dict(group=group,ratio=m+'/GB',eligible=len(sub),paired=len(pairs),method_median_ms=median(x[0] for x in pairs),GB_median_ms=median(x[1] for x in pairs),paired_median_ratio=median(x[4] for x in pairs),ci025=lo,ci975=hi,GB_faster=sum(x[0]>x[1] for x in pairs)))
    compare('S_nontrivial',S,EF,True)
    compare('S_MILP_first',[t for t in S if IM in t['methods']],IM)
    for st in ('reachable','unreachable'):compare('S_'+st,[t for t in S if t['ref_target_status']==st],EF)
    for p in ('6','12','22'):compare('S_profile_'+p,[t for t in S if t['profile']==p],EF)
    for q in (10,25,50,100,200):compare('S_q'+str(q),[t for t in S if int(t['q'])==q],EF,False)
    for g in (3,15,63,255,1023):
        sub=[t for t in tasks if (t['block']=='G' or t['variant']=='base') and int(t['g'])==g]
        for m in (EF,TR):compare('G_g'+str(g),sub,m)
    save(out/'paired_ratios.csv',data)
    if miss:save(out/'exceptions.csv',miss)
    counts=dict(Counter(r['method'] for r in rows))
    if not smoke:
        assert counts=={GB:4050,EF:4050,TR:750,IM:138} and len(S)==670
        assert (len(line)==35 or miss) and sum(IM in t['methods'] for t in S)==134
    return dict(mode='SMOKE_ONLY' if smoke else 'FORMAL',tasks=len(tasks),records=len(rows),method_counts=counts,exceptions=len(miss),
                status='COMPLETED_WITH_EXCEPTIONS' if miss else 'PASS',bootstrap_draws=0 if smoke else 10000,ratios=data)
def execute(smoke):
    tasks,X=inputs()
    runlist=list(schedule(tasks))
    if smoke:
        ids={'S00_T90','S00_q10_fixed','S00_base','G00_15','G00_63','G00_255','G00_1023','G02_15','S02_q10_fixed'}
        runlist=[(r,v) for r,v in runlist if r['id'] in ids]
        assert len(runlist)==len(ids)
    names=[r for r,v in runlist]
    slug=('SMOKE_' if smoke else 'RQ1_Fair_')+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]
    out=ROOT/'output'/slug
    out.mkdir(parents=True,exist_ok=False)
    print('Output:',out,flush=True)
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        env=metadata()
        env.update(start=datetime.datetime.now().astimezone().isoformat(),schedule_seed=[660002,1],bootstrap_seed=660001,
                   warmup=660997,manifest_sha256=sha(ROOT/'MANIFEST.sha256'),script_sha256=sha(Path(__file__)),
                   timing='perf_counter_ns around solver call, cold EF move cache, plan recovery included, common replay outside',mip_limit_seconds=120)
        dump(out/'environment.json',env)
        print('Warming up on a separate synthetic input...',flush=True)
        warmup(X)
        signatures={};checks=[]
        with (out/'runs.csv').open('x',newline='',encoding='utf8') as f:
            wr=None
            for j,(t,order) in enumerate(runlist,1):
                args=arguments(t,X)
                for rep,pos,m in order:
                    r,ns=timed(m,args)
                    status=r.get('status','ok')
                    if ns>120*10**9 and status=='ok':status='overtime'
                    s=a=''
                    if status in ('ok','overtime'):
                        s,a=verify(r,args,t)
                        if m==GB and rep==1:
                            sig=verify_structure(r,t)
                            if t['block']=='G' or t['variant']=='base':
                                key=t['seed']
                                assert sig==signatures.setdefault(key,sig)
                                checks.append(dict(task=t['id'],seed=key,g=t['g'],states=sig[0],arcs=sig[1],M=sig[2],P=sig[3],steps=sig[4],Y_star=sig[5],signature=hashlib.sha256(repr(sig).encode()).hexdigest()))
                    log=dict(task_id=t['id'],block=t['block'],seed=t['seed'],profile=t['profile'],q=t['q'],g=t['g'],variant=t['variant'],target_status=t['ref_target_status'],task_order=j,method=m,rep=rep,position=pos,status=status,ms=ns/1e6,steps=s,terminal_gc=a,milp_status=r.get('milp_status',''),gap=r.get('milp_gap',''),branch=r.get('branch',''),detail=r.get('error_log',''))
                    if wr is None:
                        wr=csv.DictWriter(f,fieldnames=list(log));wr.writeheader()
                    wr.writerow(log)
                    del r
                f.flush()
                if j==1 or j%10==0 or j==len(names):print(f'{j}/{len(names)} tasks, elapsed {(time.perf_counter()-start)/60:.1f} min',flush=True)
        if not smoke:assert len(checks)==150 and len(signatures)==30
        save(out/'grade_invariance.csv',checks)
    print('Computing paired summaries...',flush=True)
    summary=summarize(out,names,smoke)
    summary.update(elapsed_s=time.perf_counter()-start,completed=datetime.datetime.now().astimezone().isoformat())
    dump(out/'summary.json',summary)
    (out/'input_manifest.sha256').write_bytes((ROOT/'MANIFEST.sha256').read_bytes())
    with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    print(summary['mode'],summary['status'],summary['records'],'records.',flush=True)
    print('Result ZIP:',out.with_suffix('.zip'),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true',help='Check nine tasks only. Never use these timings for the paper.')
    execute(cli.parse_args().smoke)
