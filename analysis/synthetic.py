"""Independent checks using the synthetic inputs, run logs and archived plans. No solver imports."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys, zipfile,json,io
from fractions import Fraction as F
from statistics import median
out=Path.cwd()
root=Path(__file__).resolve().parents[1]
logs=root/'reference/synthetic'
archives={f'witnesses_rq{i}':zipfile.ZipFile(logs/f'witnesses_rq{i}.zip') for i in (3,4)}
def read(path):
    if path.startswith('kit/'):
        return (root/'study'/path).read_bytes()
    _, *parts = path.split('/')
    if len(parts)==1:
        return (logs/parts[0]).read_bytes()
    return archives[parts[0]].read(parts[1])
def table(path):return pd.read_csv(io.BytesIO(read(path)))
meta=table('kit/protocol/benchmark.csv').set_index('id')
meta['p']=meta.weights.map(lambda v:len(set(v.split())))
mat=np.load(io.BytesIO(read('kit/inputs/matrices.npz')))
weights=np.array([16,17,19,21,23,24])
scale=2*3*4*300*120
goal=F(97,100)
def gc(h):
    return 1-F(int((np.abs(h[:,None]-h[None,:]).sum(axis=(0,1,2,4))@weights)//2),scale)
def direct(h,p):
    e,i,j=np.where(np.any(h!=p,axis=-1))
    x=h[:,i,j].transpose(1,0,2)
    before=np.abs(x-h[e,i,j][:,None]).sum(axis=(1,2))
    after=np.abs(x-p[e,i,j][:,None]).sum(axis=(1,2))
    self_term=np.abs(h[e,i,j]-p[e,i,j]).sum(axis=1)
    return F(int((before-after+self_term)@weights[j]),scale)
def tied(h,steps,uid):
    # For odd q, at most one direction per boundary has positive standalone value.
    # Relax the endpoint order. Select the largest standalone values, retaining all ties.
    groups=[]
    for i,j,k in np.ndindex(4,6,2):
        a=int(weights[j]);v=h[:,i,j,k]
        for t in range(3):
            n=int((v<=t).sum())
            for sign in [1,-1]:
                y=a*(sign*(25-2*n)+1)
                ids=np.flatnonzero(v==t+(sign<0)).tolist()
                if y>0 and ids:groups.append((y,a,ids,i,j,k,sign))
    values=sorted((r[0] for r in groups for _ in r[2]),reverse=True)
    assert len(values)>=steps
    cut=values[steps-1]; standalone=sum(values[:steps])
    mandatory=[r for r in groups if r[0]>cut]
    ties=[r for r in groups if r[0]==cut]
    needed=steps-sum(len(r[2]) for r in mandatory)
    fixed=sum(a*len(ids)*(len(ids)-1) for y,a,ids,*_ in mandatory)
    bounds=[]
    for direction in [-1,1]:
        dp={0:(0,[])}
        for y,a,ids,*_ in ties:
            nxt={}
            for count,(benefit,choice) in dp.items():
                for u in range(min(len(ids),needed-count)+1):
                    key=count+u; val=benefit+a*u*(u-1)
                    if key not in nxt or direction*(val-nxt[key][0])>0:nxt[key]=(val,choice+[u])
            dp=nxt
        var,take=dp[needed]
        value=gc(h)+F(standalone+fixed+var,scale)
        # Try to attain both bounds with an ordered plan, also checking every gain directly.
        plan=h.copy()
        for (y,a,ids,i,j,k,sign),u in zip(mandatory+ties,[len(r[2]) for r in mandatory]+take):
            ids.sort(key=lambda e:(h[e,i,j,0]==h[e,i,j,1],e))
            for e in ids[:u]:plan[e,i,j,k]+=sign
        legal=bool((plan[...,0]<=plan[...,1]).all())
        assert np.abs(plan-h).sum()==steps and np.abs(plan-h).max()==1
        assert 0<=plan.min() and plan.max()<=3 and gc(plan)==value
        assert not np.any((h!=plan)&(h==h[:1]).all(axis=(0,3))[None,:,:,None])
        assert legal and direct(h,plan)==F(standalone,scale)
        if uid=='D039':
            idx=np.argwhere(np.any(h!=plan,axis=-1))
            changes=[[int(e),int(i),int(j),*map(int,h[e,i,j]),*map(int,plan[e,i,j])] for e,i,j in idx]
            (out/('D039_'+('min' if direction<0 else 'max')+'.json')).write_text(json.dumps(dict(task=uid,steps=steps,gc=str(value),standalone=str(F(standalone,scale)),edits=changes),indent=1))
        bounds.append((value,legal))
    return F(standalone,scale),bounds
raw=table('results/runs_rq4.csv')
runs=raw[raw.stage=='matched_budget']
rows=[]
for _,r in runs[runs.method=='C'].sort_values('task_id').iterrows():
    h=mat[meta.loc[r.task_id,'matrix']].astype(int)
    a,[(lo,ok1),(hi,ok2)]=tied(h,int(r.steps),r.task_id)
    assert a==F(r.independent_gain) and lo<=F(r.terminal_gc)<=hi
    rows.append([r.task_id,int(r.steps),a,lo,F(r.terminal_gc),hi,ok1,ok2,lo>=goal,F(r.terminal_gc)>=goal,hi>=goal])
tab=pd.DataFrame(rows,columns=['task','steps','additive','minimum','selected','maximum','min_legal','max_legal','all_hit','selected_hit','possible_hit'])
print(tab.groupby(['min_legal','max_legal','all_hit','selected_hit','possible_hit']).size())
print(tab.query('min_legal==False or max_legal==False').task.tolist())
print('variable score',sum(tab.minimum!=tab.maximum))
tab.to_csv(out/'additive_ties.csv',index=False)
assert tuple(tab[['all_hit','selected_hit','possible_hit']].sum())==(17,17,18)
assert tab.loc[tab.possible_hit!=tab.all_hit,'task'].tolist()==['D039']
def replay(h,p):
    v=h.copy();seen=set()
    for e,i,j,l,u,y,t in p['edits']:
        assert (e,i,j) not in seen and list(h[e,i,j])==[l,u] and 0<=y<=t<=3
        seen.add((e,i,j));v[e,i,j]=y,t
    assert abs(h-v).max()<=1 and abs(h-v).sum()==p['steps'] and F(p['cost_exact'])==F(p['steps'],6)
    assert not np.any((v!=h)&(h==h[:1]).all(axis=(0,3))[None,:,:,None])
    g=gc(v); scores=[F(int(x),18000) for x in v.sum(axis=(0,3))@weights]
    assert g==F(p['terminal_gc_exact']) and scores==list(map(F,p['scores_exact']))
    if 'independent_gain_exact' in p:
        a=direct(h,v)
        assert a==F(p['independent_gain_exact']) and g-gc(h)-a==F(p['interaction_gain_exact'])
    return g,scores
r3=table('results/runs_rq3.csv')
total=0;details=[]
for uid,rr in r3.groupby('task_id'):
    h=mat[meta.at[uid,'matrix']].astype(int)
    doc=json.loads(read('results/witnesses_rq3/'+uid+'.json'))
    plans={p['plan_id']:replay(h,p) for p in doc['plans'].values()}
    total+=len(plans)
    if len(rr)==1:continue
    rec=rr[rr.solution_set=='recommended'].iloc[0]
    gt,ss=plans[rec.plan_id]
    assert gt>=goal and rec.steps>0
    pairs={}
    for t in rr[rr.stage=='cert'].itertuples():
        g,score=plans[t.plan_id]; i,k=int(t.i)-1,int(t.k)-1
        assert int(t.steps)==rec.steps and g>=goal and (t.solution_set=='full' or g==gt)
        assert F(t.lower)==score[i]-score[k]
        pairs[t.solution_set,i,k]=F(t.lower)
    assert len(pairs)==24
    a=b=rev=tie=0
    for i,k in [(i,j) for i in range(4) for j in range(4) if i!=j]:
        d=ss[i]-ss[k];p=pairs['max_gain',i,k];f=pairs['full',i,k]
        assert d>=p>=f
        a+=int(d>0>=p);b+=int(p>0>=f)
        rev+=int(p>0>f);tie+=int(p>0 and f==0)
    win=max(range(4),key=ss.__getitem__)
    def keep(group):
        return min(pairs[group,win,k] for k in range(4) if k!=win)>0
    strict=len(set(ss))==4
    def order(group):
        return strict and all(pairs[group,i,k]>0 for i in range(4) for k in range(4) if ss[i]>ss[k])
    details.append([uid,uid[0],a>0,b>0,a*b>0,a+b>0,rev>0,tie>0,keep('max_gain'),keep('full'),strict,strict and keep('full'),order('max_gain'),order('full')])
df=pd.DataFrame(details,columns='task series first second both either reverse tie winner_plus winner_full strict winner_strict order_plus order_full'.split())
print('RQ3 witnesses',total);print(df.drop(columns='task').groupby('series').sum().to_string())
df.to_csv(out/'ranking_instances.csv',index=False)
assert len(df)==255 and total==2152
assert len(r3)==6725 and r3.run_id.is_unique and (r3.status=='ok').all()
cert=r3[r3.stage=='cert']
bounds=cert.pivot(index=['task_id','i','k'],columns='solution_set',values='lower')
assert len(bounds)==3060 and not bounds.isna().any().any()
bounds.rename(columns={'full':'L_full_exact','max_gain':'L_plus_exact'}).to_csv('pairs.csv')
parents=r3[r3.solution_set=='recommended'].sort_values('task_id')
assert len(parents)==parents.task_id.nunique()==350
parents[['task_id','steps','target_status','initial_gc','terminal_gc']].rename(columns={'steps':'s_star','initial_gc':'initial_gc_exact','terminal_gc':'terminal_gc_exact'}).to_csv('panels.csv',index=False)
for uid,rr in raw.groupby('task_id'):
    h=mat[meta.at[uid,'matrix']].astype(int)
    plans=json.loads(read('results/witnesses_rq4/'+uid+'.json'))['plans']
    assert len(plans)==len(rr)
    for t in rr.itertuples():
        p=next(x for x in plans.values() if x['stage']==t.stage and x['method']==t.method)
        g,_=replay(h,p)
        assert g==F(t.terminal_gc) and p['steps']==int(t.steps)
        assert F(p['independent_gain_exact'])==F(t.independent_gain)
        assert t.stage!='matched_budget' or int(t.steps)==int(p['steps'])==int(plans['policy_GB']['steps'])
assert len(raw)==1754 and raw.run_id.is_unique and (raw.status=="ok").all()
contrasts=[]
for a,b in [('B','A'),('C','A'),('GB','B'),('GB','C')]:
    for field in ['terminal_gc','independent_gain','interaction_gain']:
        v=runs.pivot(index='task_id',columns='method',values=field)
        diff=v[a].map(F)-v[b].map(F)
        contrasts.append([a,b,field,(diff>0).sum(),(diff==0).sum(),(diff<0).sum(),str(median(diff)),float(median(diff))])
pd.DataFrame(contrasts,columns='left right metric higher equal lower median decimal'.split()).to_csv(out/'matched_contrasts.csv',index=False)
q=table('results/runs_rq2.csv')
t=q[q.method.isin(['WC','LD'])]
assert (t.groupby('task_id').lower.nunique()==1).all() and t.task_id.nunique()==594 and len(t)==5940
p=t.pivot_table(index='task_id',columns='method',values='time_wall_ms',aggfunc='median')
p['LD_WC']=p.LD/p.WC
p=p.join(t[t.method=='WC'].drop_duplicates('task_id').set_index('task_id')[['M','s_star','p_pair','tau','states']]).join(meta[['profile','variant','slack_level','q','p']])
p['LD_faster']=p.LD_WC<1
p.to_csv(out/'queries.csv')
print('p_pair<p',sum(p.p_pair<p.p))
print(p.query("variant=='k100' and slack_level=='max'").groupby('profile').agg({'M':'median','s_star':'median','p_pair':'median','states':'median','LD_WC':'median','LD_faster':'sum'}))
print(p[p.index.str.startswith('Q')].groupby(['q','variant']).agg({'LD_faster':'sum','LD_WC':'median'}))
