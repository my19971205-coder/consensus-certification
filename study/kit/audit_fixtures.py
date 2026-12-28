"""Deterministic tests for score-set coverage and structural infeasibility. Never pool with random cases."""
import sys,csv,argparse,math,itertools
from pathlib import Path
import numpy as np
from fractions import Fraction as F
from audit_small import original_plans

def make_cases():
    for name,weights,L in [('split_reversal',(1,3),8),('strict_to_tie',(5,15,2),40),
                           ('stable_smaller_margin',(5,15,3),40),('zero_slack',(1,3),18),
                           ('both_orders_with_tie',(1,1),4),('both_orders_no_tie',(1,1),6)]:
        h=np.ones((5,2,len(weights),2),dtype=int)
        h[:2,0,0,0]=h[:2,1,1,0]=0
        if len(weights)==3:
            h[:,0,2,:]=0
            h[:,1,2,0]=0
        gc=1+F(L-6*(weights[0]+weights[1]),40*sum(weights))
        yield name,dict(h=h,weights=weights,g=1,budget=F(1),gc_star=gc)
    h=np.zeros((4,2,1,2),dtype=int)
    h[2:,0,0]=3
    h[:,1,0]=[1,2]
    for name,gc in [('ceiling',F(8,9)),('above_ceiling',F(8,9)+F(1,144))]:
        yield name,dict(h=h,weights=[1],g=3,budget=F(4,3),gc_star=gc)

def audit(candidate,out):
    if not __debug__: raise ValueError('Run without -O')
    sys.path.insert(0,str(candidate.resolve()))
    from src import solve_grade_boundary_dp,apply_plan
    from src.reference_endpoint_dp import solve_endpoint_frontier_dp
    from src.reference_compact_milp import solve_compact_interval_milp,certify_rankings_compact_milp
    from src.ranking_certification_dp import certify_pair_weight_class_dp,certify_pair_backward_dp
    expect={'split_reversal':(F(1,20),-F(1,20),F(1,20),False),
        'strict_to_tie':(F(1,11),F(0),F(1,11),True),
        'stable_smaller_margin':(F(5,46),F(1,46),F(5,46),False),
        'zero_slack':(F(1,20),F(1,20),F(1,20),False),
        'both_orders_with_tie':(-F(1,10),-F(1,10),F(1,10),True),
        'both_orders_no_tie':(-F(1,10),-F(1,10),F(1,10),False)}
    result=[]
    for name,kw in make_cases():
        h,g,w=kw['h'],kw['g'],kw['weights']
        q=len(h)
        Y,c,ng,S=original_plans(h,w,g)
        ok=c<=int(kw['budget']*2*g)
        target=math.ceil(kw['gc_star']*S)
        hit=ok & (ng>=target)
        met=bool(hit.any())
        if met:
            s=int(c[hit].min())
            X=hit & (c==s)
        else:
            best=int(ng[ok].max())
            s=int(c[ok & (ng==best)].min())
            X=ok & (ng==best) & (c==s)
        max_gc=F(int(ng[X].max()),S)
        r=solve_grade_boundary_dp(**kw)
        assert (r.s_star,r.target_met,r.terminal_gc_exact)==(s,met,max_gc)
        for f in [solve_endpoint_frontier_dp,solve_compact_interval_milp]:
            z=f(**kw)
            assert (z['s_star'],z['target_met'],z['terminal_gc_exact'])==(s,met,max_gc)
        row=dict(fixture=name,gc_target=kw['gc_star'],attainable=int(met),steps=s,chosen_gc=max_gc,
                 max_gain_lower_21='',full_lower_21='',full_upper_21='',full_has_tie='',checks='pass')
        if 'ceiling' in name:
            assert s==8 and max_gc==F(8,9) and met==(name=='ceiling')
        elif met:
            scores=Y.sum(axis=(1,4))@np.array(w)
            dif=scores[:,1]-scores[:,0]
            den=2*g*q*sum(w)
            Xplus=X & (ng==ng[X].max())
            vals=F(int(dif[Xplus].min()),den),F(int(dif[X].min()),den),F(int(dif[X].max()),den),bool(np.any(dif[X]==0))
            assert vals==expect[name],(name,vals)
            for scope,mask,tgt in [('full',X,kw['gc_star']),('plus',Xplus,max_gc)]:
                t=solve_grade_boundary_dp(**dict(kw,gc_star=tgt))
                assert t.s_star==s and (scope!='plus' or t.tau==0)
                for i,k in [(1,0),(0,1)]:
                    ds=scores[:,i]-scores[:,k]
                    low=int(ds[mask].min())
                    valid=Y[mask & (ds==low)]
                    mil=certify_rankings_compact_milp(h,t.revised_matrix,w,s,tgt,g,pairs=[(i,k)])[0]
                    assert mil['min_margin_exact']==F(low,den)
                    assert np.any(np.all(valid==mil['witness_matrix'],axis=(1,2,3,4)))
                    for f,opts in [(certify_pair_backward_dp,{}),(certify_pair_weight_class_dp,
                             dict(dense_state_limit=0,allow_suffix_pruning=True))]:
                        a=f(h,t,i,k,recover_plan=True,**opts)
                        assert a.min_margin_exact==F(low,den)
                        assert np.array_equal(apply_plan(h,a.attaining_plan,g),a.attaining_matrix)
                        assert np.any(np.all(valid==a.attaining_matrix,axis=(1,2,3,4)))
            row.update(max_gain_lower_21=vals[0],full_lower_21=vals[1],full_upper_21=vals[2],full_has_tie=int(vals[3]))
        result.append(row)
    with out.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result[0].keys())
        writer.writeheader();writer.writerows(result)
    print('8 deterministic fixtures passed. 6 paired set comparisons and 2 feasibility boundaries.')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--candidate',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    audit(**vars(ap.parse_args()))
