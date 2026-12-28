"""Finite V oracles, including witnesses. No timing, solver code unchanged."""
import sys,csv,argparse,math,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from make_design import read_case
ROOT=Path(__file__).resolve().parent

def numerator(Y,w,scale):
    # integer agreement numerator replicated over all original plans
    return scale-sum(int(a)*np.abs(Y[:,e,:,j]-Y[:,f,:,j]).sum(axis=(1,2))
            for j,a in enumerate(w) for e,f in itertools.combinations(range(Y.shape[1]),2))

def original_plans(h,w,g):
    q,m,n,_=h.shape
    active=np.any(h!=h[0],axis=(0,3))
    choices=[]
    for e,i,j in np.ndindex(q,m,n):
        a,b=map(int,h[e,i,j])
        choices.append([(a,b)] if not active[i,j] else [
            (x,y) for x in range(max(0,a-1),min(g,a+1)+1)
                  for y in range(max(x,b-1),min(g,b+1)+1)])
    Y=np.array(list(itertools.product(*choices)),dtype=int).reshape(-1,q,m,n,2)
    S=2*g*m*sum(w)*math.comb(q,2)
    return Y,abs(Y-h).sum(axis=(1,2,3,4)),numerator(Y,w,S),S

def audit(candidate,inputs,out):
    if not __debug__: raise ValueError('Run without -O')
    sys.path.insert(0,str(candidate.resolve()))
    from src import solve_grade_boundary_dp,apply_plan
    from src.reference_endpoint_dp import solve_endpoint_frontier_dp
    from src.reference_compact_milp import (solve_compact_interval_milp,solve_explicit_binary_milp,
        certify_rankings_compact_milp)
    from src.ranking_certification_dp import certify_pair_weight_class_dp,certify_pair_backward_dp
    rows=list(csv.DictReader((inputs/'manifest.csv').open(encoding='utf8')))
    summary=[]; bounds=[]
    with np.load(inputs/'matrices.npz',allow_pickle=False) as data:
        for r in rows:
            if r['block']!='V':continue
            kw=read_case(r,data)
            h,w,g=kw['h'],kw['weights'],kw['g']
            q,m,n,_=h.shape
            Y,c,ng,S=original_plans(h,w,g)
            assert len(c)==int(r['enum_count'])
            init=int(numerator(h[None],w,S)[0])
            ok=c<=int(kw['budget']*2*g)
            target=math.ceil(kw['gc_star']*S)
            reached=ok & (ng>=target)
            met=bool(reached.any())
            if met:
                s=int(c[reached].min())
                X=reached & (c==s)
                ngmax=int(ng[X].max())
            else:
                ngmax=int(ng[ok].max())
                s=int(c[ok & (ng==ngmax)].min())
                X=ok & (c==s) & (ng==ngmax)
            Xplus=X & (ng==ngmax)
            oracle=(met,s,F(ngmax-init,S))
            assert (r['variant']=='met' and met and s==0 or r['variant']=='hit' and met and s>0
                    or r['variant']=='miss' and not met)
            t=solve_grade_boundary_dp(**kw)
            assert (t.target_met,t.s_star,t.gain_exact)==oracle
            good={y.tobytes() for y in Y[Xplus]}
            def key(y):return np.ascontiguousarray(y,dtype=int).tobytes()
            assert key(t.revised_matrix) in good
            assert np.array_equal(apply_plan(h,t.plan,g),t.revised_matrix)
            for f in [solve_endpoint_frontier_dp,solve_compact_interval_milp,solve_explicit_binary_milp]:
                out1=f(**kw)
                assert (out1['target_met'],out1['s_star'],out1['gain_exact'])==oracle,(r['id'],f,oracle)
                if f!=solve_explicit_binary_milp and s:
                    assert key(out1['revised_matrix']) in good
                    assert np.array_equal(apply_plan(h,out1['plan'],g),out1['revised_matrix'])
            summary.append(dict(id=r['id'],combos=len(c),feasible=int(ok.sum()),target_met=int(met),
                chosen_steps=s,gain=str(oracle[2]),min_target_plans=int(X.sum()) if met else '',
                lex_optimal_plans=int(Xplus.sum()),agree_gb_ef_i_milp_a_milp=1))
            if r['variant']!='hit':continue
            pairs=list(itertools.permutations(range(m),2))
            M=certify_rankings_compact_milp(h,t.revised_matrix,w,s,kw['gc_star'],g,pairs=pairs)
            den=2*g*q*sum(w)
            scores=Y.sum(axis=(1,4))@np.array(w)
            for i,k in pairs:
                dif=scores[:,i]-scores[:,k]
                low=int(dif[X].min())
                high=int(dif[X].max())
                sub=int(dif[Xplus].min())
                valid={key(y) for y in Y[X & (dif==low)]}
                a=certify_pair_backward_dp(h,t,i,k,recover_plan=True)
                b=certify_pair_weight_class_dp(h,t,i,k,recover_plan=True,dense_state_limit=0,allow_suffix_pruning=True)
                mil=next(x for x in M if (x['i'],x['k'])==(i,k))
                assert a.min_margin_exact==b.min_margin_exact==mil['min_margin_exact']==F(low,den)
                assert key(mil['witness_matrix']) in valid
                for z in [a,b]:
                    assert key(z.attaining_matrix) in valid
                    assert np.array_equal(apply_plan(h,z.attaining_plan,g),z.attaining_matrix)
                bounds.append(dict(id=r['id'],i=i+1,k=k+1,lower=F(low,den),upper=F(high,den),
                    max_gain_lower=F(sub,den),has_tie=int((dif[X]==0).any()),agree_ld_wc_rmilp=1,
                    witnesses_checked=3))
    assert len(summary)==108 and len(bounds)==144
    d={(r['id'],r['i'],r['k']):r['lower'] for r in bounds}
    assert all(r['upper']==-d[r['id'],r['k'],r['i']] for r in bounds)
    out.mkdir(parents=True,exist_ok=False)
    for nm,x in [('V_opt.csv',summary),('V_pairs.csv',bounds)]:
        with (out/nm).open('w',encoding='utf8',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=x[0].keys())
            wr.writeheader();wr.writerows(x)
    print('OK. 108 V tasks, 144 ordered comparisons, 432 ranking witnesses.')
    print('Positive-cost targets with more plans than the max-gain subset:',
        sum(r['min_target_plans']>r['lex_optimal_plans'] for r in summary if r['id'].endswith('hit')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    p.add_argument('--out',type=Path,required=True)
    audit(**vars(p.parse_args()))

