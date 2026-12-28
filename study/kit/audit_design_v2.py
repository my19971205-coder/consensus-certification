"""Rebuild coverage audit and solver-only manifest, no timings or D/N/H ranking certificates."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,csv,sys
import numpy as np
from make_design import read_case
ROOT=Path(__file__).resolve().parent
def get(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))
def save(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def audit(candidate,out,inputs,aux):
    if not __debug__: raise ValueError('Keep assertions enabled.')
    sys.path.insert(0,str(candidate.resolve()))
    from src import solve_grade_boundary_dp
    from src.grade_boundary_dp import scan_nontrivial_boundaries
    from src.metrics_and_attribution import composite_scores_exact
    rows=get(inputs/'manifest.csv')+get(aux/'supplement_H.csv')
    source={r['id']:r for r in rows}
    assert len(rows)==len(source)==1862
    assert len({r['matrix'] for r in rows})==693
    a=[];srows=[];pairs=[];drows=[]
    panel=defaultdict(lambda:set(range(4)))
    count=Counter()
    new=[]
    with np.load(inputs/'matrices.npz',allow_pickle=False) as z:
        for r in rows:
            k=r['block'];kw=read_case(r,z)
            base={f:r[f] for f in ('id','block','seed','profile','matrix','q','m','n','g','weights','B',
                    'GC_target','methods','variant','query','slack_level')}
            base.update(i='',k='')
            if k=='H':
                d=source['D'+r['id'][1:]]
                assert d['profile']=='22' and r['B']=='200' and d['B']=='60'
                assert all(r[j]==d[j] for j in ('matrix','seed','GC_target','weights','g','q','m','n'))
            if k in ('R','Q'):
                i,l=(int(v[1:])-1 for v in r['query'].split('-'))
                bs,_,_=scan_nontrivial_boundaries(kw['h'],kw['weights'],kw['g'])
                counts=Counter(b.alternative for b in bs)
                panel[r['seed']].intersection_update(counts)
                assert i!=l and counts[i] and counts[l]
                p_pair=len({b.weight_int for b in bs if b.alternative in (i,l)})
                changed=(i,l)!=(0,1)
                assert changed==(not(counts[0] and counts[1]))
                pairs.append(dict(id=r['id'],seed=r['seed'],q=r['q'],query=r['query'],changed=int(changed),
                                  M1=counts[0],M2=counts[1],Mi=counts[i],Mk=counts[l],p=r['p'],
                                  p_pair=p_pair,M=len(bs)))
                base.update(i=i+1,k=l+1)
            if k in ('S','D','N','H'):
                t=solve_grade_boundary_dp(**kw)
                state='unreachable' if not t.target_met else ('initial_met' if not t.s_star else 'positive')
                count[k,state]+=1
                if k=='S':
                    srows.append(dict(id=r['id'],variant=r['variant'],profile=r['profile'],state=state,
                                    I_MILP=int('I-MILP' in r['methods'])))
                else:
                    sc=composite_scores_exact(t.revised_matrix,kw['weights'],kw['g'])
                    sc0=composite_scores_exact(kw['h'],kw['weights'],kw['g'])
                    pos=state=='positive'
                    drows.append(dict(id=r['id'],seed=r['seed'],profile=r['profile'],state=state,
                        recommended_contains_tie=int(len(set(sc))<len(sc)) if pos else '',
                        recommended_unique_winner=int(list(sc).count(max(sc))==1) if pos else '',
                        original_X1_X2_top2_strict_separation=int(min(sc0[:2])>max(sc0[2:])) if pos else '',
                        tau_zero=int(t.tau==0) if pos else ''))
            new.append(base)
    for r in pairs:
        i,l=sorted(panel[r['seed']])[:2]
        assert r['query']==f'X{i+1}-X{l+1}'
    assert len(pairs)==594 and sum(x['changed'] for x in pairs)==90 and len(panel)==39
    assert count['D','positive']==101 and count['N','positive']==104 and count['H','positive']==50
    assert sum(x['recommended_contains_tie'] or 0 for x in drows if x['id'][0]=='N')==50
    assert count['S','initial_met']==20 and len(srows)==690
    assert sum(x['I_MILP'] for x in srows)==138
    out.mkdir(exist_ok=False,parents=True)
    for name,items in [('benchmark.csv',new),('pairs.csv',pairs),('eligibility_S.csv',srows),('eligibility_DNH.csv',drows)]:
        save(out/name,items)
    print('S + D/N/H:',sorted(count.items()))
    print('R/Q',len(pairs),'assignments. Changed',sum(r['changed'] for r in pairs))
    print('R/Q p_pair<p:',sum(r['p_pair']<int(r['p']) for r in pairs))
    print('I-MILP subset',Counter(r['state'] for r in srows if r['I_MILP']))
    for code in 'DNH':
        t=[x for x in drows if x['id'][0]==code and x['state']=='positive']
        print(code,len(t),'any tie',sum(x['recommended_contains_tie'] for x in t),
              'unique winner',sum(x['recommended_unique_winner'] for x in t),
              'original 1,2 separated from 3,4 on top',sum(x['original_X1_X2_top2_strict_separation'] for x in t))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    p.add_argument('--aux',type=Path,default=ROOT/'auxiliary')
    p.add_argument('--out',type=Path,required=True)
    audit(**vars(p.parse_args()))
