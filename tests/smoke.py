"""Small fresh solves, including witness replay. Timing is deliberately ignored."""
import csv
from fractions import Fraction as F
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'study'), str(root/'study/candidate')]
from benchmark import env_guard
from benchmark.schema_io import load_protocol_tasks, parse_task_inputs
from benchmark.runner_rq2 import _verify_cert_witness
import src

case = src.load_kunshan_case()
assert len(case['dataframe']) == 480
gb = src.solve_grade_boundary_dp(case['initial'], case['weights_int'], 3, case['budget'], case['target'])
assert len(gb.plan) == 148
assert src.metrics_and_attribution.plan_cost_exact(gb.plan,3) == F(92,3)
assert src.metrics_and_attribution.global_consensus_exact(gb.revised_matrix,case['weights_int'],3) == F(13271,13680)
print('Kunshan recommendation verified.')

with (root/'reference/synthetic/runs_rq2.csv').open(encoding='utf8') as f:
    bounds = {r['task_id']:F(r['lower']) for r in csv.DictReader(f) if r['method']=='LD' and r['rep']=='1'}
rows, matrices = load_protocol_tasks(root/'study/kit', ['R'])
for name in ['R00_12_p1_1','R01_12_p2_0','R00_12_p6_2']:
    r = next(x for x in rows if x['id']==name)
    params = parse_task_inputs(r,matrices)
    h,w,g,b,t = (params[k] for k in ['h','weights','g','budget','gc_star'])
    i,k = int(r['i'])-1, int(r['k'])-1
    gb = src.solve_grade_boundary_dp(h,w,g,b,t)
    for cert in [src.certify_pair_backward_dp(h,gb,i,k,recover_plan=True),
                 src.certify_pair_weight_class_dp(h,gb,i,k,recover_plan=True,
                                                  dense_state_limit=0,allow_suffix_pruning=True)]:
        assert bounds[name] == cert.min_margin_exact
        assert _verify_cert_witness(src,h,gb,t,i,k,cert.attaining_plan,cert.attaining_matrix,bounds[name])
    print(name, bounds[name], 'LD and WC verified.')
