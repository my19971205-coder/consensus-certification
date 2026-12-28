"""Appendix C.2. Sparse exact-loss labels and minimum-loss counterexamples."""
from pathlib import Path
from fractions import Fraction as F
import sys, csv, json
import numpy as np
base=Path(__file__).resolve().parents[1]/'study'
sys.path.insert(0,str(base/'candidate'))
from src import solve_grade_boundary_dp as gb
from src import ranking_certification_dp as ld
assert __debug__
def read(f):
    with open(f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
from src.grade_boundary_dp import recover_plan_from_boundary_choices
from src.metrics_and_attribution import composite_scores_exact

def least_loss(h, res, i, k):
    """Keep the minimum displacement per exact (step, loss) suffix."""
    graph = ld.build_backward_loss_graph(res)
    scores = composite_scores_exact(h, res.a_weights, res.g)
    offset = (scores[i]-scores[k]) * (2*res.g*res.q*res.W)
    suffix = {res.s_star: {0: 0}}
    choices = []
    for b, arcs in reversed(list(zip(res.boundaries, graph.layer_arcs))):
        layer, back = {}, {}
        weight = b.weight_int*(int(b.alternative==i)-int(b.alternative==k))
        for arc in arcs:
            for d, value in suffix.get(arc.t, {}).items():
                if d > arc.max_d:
                    continue
                labels = layer.setdefault(arc.s,{})
                loss = d+arc.lam
                cost = value+weight*arc.z
                if loss not in labels or cost < labels[loss]:
                    labels[loss] = cost
                    back[arc.s,loss] = (arc.z,arc.t,d)
        suffix = layer
        choices.append(back)
    eta = min(d for d, length in suffix[0].items() if offset+length<=0)
    z, s, d = [], 0, eta
    for back in reversed(choices):
        count,s,d = back[s,d]
        z.append(count)
    assert (s,d)==(res.s_star,0)
    return recover_plan_from_boundary_choices(h,res.boundaries,z,res.g)[1], eta

meta={r['id']:r for r in read(base/'kit/protocol/benchmark.csv')}
X=np.load(base/'kit/inputs/matrices.npz',allow_pickle=False)
proof=[]
for r in read('pair_cutoffs.csv'):
    key=r['task'];t=meta[key]
    h=X[t['matrix']].astype(int);q,m,n,_=h.shape
    g=int(t['g']);w=list(map(int,t['weights'].split()))
    a=gb(h,w,g,F(t['B']),F(t['GC_target']))
    i=int(r['i'])-1;k=int(r['k'])-1
    v,d=least_loss(h,a,i,k)
    assert (v[...,0]<=v[...,1]).all() and v.min()>=0 and v.max()<=g and np.abs(v-h).max()<=1
    assert abs(v-h).sum()==a.s_star==int(r['steps']) and d==int(r['slack_gap'])
    assert not np.any((v!=h)&(h==h[:1]).all(axis=(0,3))[None,:,:,None])
    dis=int(np.abs(v[:,None]-v[None,:]).sum(axis=(0,1,2,4))@w)
    beta=1-F(dis,2*g*m*sum(w)*q*(q-1))
    Q=[F(int(x),2*g*q*sum(w)) for x in v.sum(axis=(0,3))@w]
    assert Q[i]<=Q[k] and beta==F(r['cutoff_exclusive'])==a.terminal_gc_exact-F(d,a.Lambda)
    changes=[[int(e),int(j),int(l),*map(int,v[e,j,l])] for e,j,l in np.argwhere(np.any(h!=v,axis=3))]
    proof.append(dict(task=key,pair_1based=[i+1,k+1],d=d,beta=str(beta),gap=str(Q[i]-Q[k]),edits_0based_e_i_j_then_l_r=changes))
assert len(proof)==51
with open('cutoff_witnesses.json','x') as f:json.dump(proof,f,separators=(',',':'))
print(len(proof),'LD witnesses agree with independently derived cutoffs.')
