"""Regression assertions targeting the new guards. No changes to source data."""
from src import *
from src.data_loader import validate_hflts_matrix
from src.ranking_certification_dp import classify_bounds
import numpy as np
if not __debug__: raise RuntimeError("Assertions required")
def invalid(f):
    try:f()
    except ValueError:return
    raise AssertionError("invalid input accepted")
h=np.array([[[[0,0]],[[1,1]]]]*2)
invalid(lambda:solve_grade_boundary_dp(h,[1],1,-1,1))
invalid(lambda:solve_grade_boundary_dp(h,[1,1],1,0,1))
invalid(lambda:validate_hflts_matrix(h+0.1,1))
r=solve_grade_boundary_dp(h,[1],1,0,1)
for f in [certify_pair_backward_dp,certify_pair_weight_class_dp]:
    cert=f(h,r,0,1)
    assert cert.relation_status=="reverse_dominance"
for a,b,key in [(-1,-1,"reverse_dominance"),(-1,0,"reverse_weak_with_tie"),
                (0,0,"always_tied"),(0,1,"weak_with_tie"),(-1,1,"reversible"),(1,1,"strict_dominance")]:
    assert classify_bounds(a,b)==key
x=np.ones((3,2,2,2),dtype=int)
x[0,0,0,0]=0
for a in (10**18,10**20):
    r=solve_grade_boundary_dp(x,[a,1],1,1,1)
    assert r.s_star==1 and r.tau==0
    for i,k in [(0,1),(1,0)]:
        for c in (certify_pair_backward_dp(x,r,i,k),certify_pair_weight_class_dp(x,r,i,k),
                  certify_pair_weight_class_dp(x,r,i,k,allow_suffix_pruning=True)):
            assert c.min_margin_exact==0 and np.all(c.attaining_matrix==1)
print("Edge regressions passed")
