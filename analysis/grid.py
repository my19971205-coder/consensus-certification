"""Recompute the grid analysis and the LD traceback occupancy from stored data."""
from pathlib import Path
base=Path(__file__).resolve().parents[1]
import csv
from fractions import Fraction as F
from statistics import median
def read(f):
    with open(f,encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
cuts={}
for r in read('pair_cutoffs.csv'):
    task=r['task']
    if not task.startswith('D'):continue
    x,y=F(r['cutoff_exclusive']),F(r['max_gc'])
    if task in cuts:
        assert cuts[task][1]==y
        x=max(x,cuts[task][0])
    cuts[task]=(x,y)
assert cuts['D022']==(F(26191,27000),F(419089,432000))
def test(x,y,h):return int(10**h*x)+1<=int(10**h*y)
assert [sum(test(x,y,h) for x,y in cuts.values()) for h in range(3,7)]==[0,14,16,17]
with open('grid_audit.csv','x',newline='') as f:
    w=csv.writer(f);w.writerow('task max_bad_EXCLUSIVE max_gc_INCLUSIVE coarsest_decimal_places one_working_target'.split())
    for t,(x,y) in sorted(cuts.items()):
        h=next(h for h in range(2,7) if test(x,y,h))
        w.writerow([t,x,y,h,f'0.{int(x*10**h)+1:0{h}d}'])
rows=[]
for r in read(base/'reference/synthetic/rq2_diagnostics.csv'):
    if r['method']=='LD' and int(r['W'])==12000 and r['slack_level']=='max':
        count=int(r['states'])-1
        size=int(r['allocated_cells'])
        assert size==int(r['M'])*(1+int(r['s_star']))*(1+int(r['tau']))
        rows.append((r['task_id'],count,size,F(count,size)))
assert len(rows)==30
with open('ld_occupancy.csv','x',newline='') as f:
    w=csv.writer(f);w.writerow('task finite_nonterminal allocated proportion_exact'.split());w.writerows(sorted(rows))
size=median(t[2] for t in rows)
pc=float(median(t[3] for t in rows)*100)
assert size==45798460 and round(pc,3)==.014 and round(size*12/2**20,2)==524.12
print("Stage 2 base panels by target precision (3 to 6 digits): 0, 14, 16, 17.")
print("LD: median positions",size,"median occupancy (%)",pc)
