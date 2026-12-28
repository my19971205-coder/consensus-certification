"""Build manuscript tables and the two remaining plot inputs from audited records."""
from fractions import Fraction as F
from pathlib import Path
from statistics import median
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'reference/synthetic'
OUT = Path('../tables')
OUT.mkdir(exist_ok=True)


def save(name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(OUT / (name + '.csv'), index=False)


def raw(n):
    d = pd.read_csv(RAW / f'runs_rq{n}.csv', keep_default_na=False)
    assert d.run_id.is_unique
    return d


def paired_times(r):
    rows = []
    for a in pd.read_csv('ratios_verified.csv').iloc[:2].itertuples():
        rows.append([*a.ratio.split('/'), a.paired, a.method_median_ms,
                     a.GB_median_ms, a.paired_median_ratio])
    single = r[r.rep == 1]
    base = single[single.method == 'R-MILP'].set_index('task_id')
    assert len(base) == 72
    for method in ['LD', 'WC']:
        match = single[single.method == method].set_index('task_id').loc[base.index]
        assert (match.lower.map(F) == base.lower.map(F)).all()
        a, b = base.time_wall_ms.astype(float), match.time_wall_ms.astype(float)
        rows.append(['R-MILP', method, len(a), a.median(), b.median(), (a/b).median()])
    save('01_times', rows, ['first','second','n','first_ms','second_ms','median_paired_ratio'])
    assert [round(x[-1], 2) for x in rows] == [1.27, 107.54, 35.31, 52.78]
    queries = pd.read_csv('queries.csv')
    sub = queries[queries.task_id.str.startswith('R') &
                  queries.variant.isin(['p6','k10','k100'])].copy()
    sub['W'] = sub.variant.map({'p6':120,'k10':1200,'k100':12000})
    sub['block'] = 'R'
    assert len(sub) == 270
    sub.rename(columns={'LD_WC':'ratio','states':'wc_states'}).sort_values('task_id')[
        'task_id block q variant slack_level profile tau LD WC ratio wc_states W'.split()
    ].to_csv('fig2.csv',index=False)

    pruning = []
    for p in [1,2]:
        ids = queries[queries.task_id.str.fullmatch(f'R0[0-8]_12_p{p}_1')].task_id
        assert len(ids) == 9
        a = r[r.task_id.isin(ids) & r.method.isin(['WC-U','WC']) & (r.status == 'ok')]
        keys = a.groupby(['task_id','method']).size().unstack()
        use = keys.index[(keys == 5).all(axis=1)]
        assert set(ids) - set(use) == (set() if p == 1 else {'R02_12_p2_1'})
        b = a[a.task_id.isin(use)]
        t = b.time_wall_ms.astype(float).groupby([b.task_id,b.method]).median().unstack()
        s = b[b.rep == 1].pivot(index='task_id',columns='method',values='states').astype(float)
        pruning.append([p,len(use),len(ids),t['WC-U'].median(),t.WC.median(),
                        (t['WC-U']/t.WC).median(),100*(1-s.WC/s['WC-U']).median()])
    save('B2_pruning',pruning,['p','complete','total','unpruned_ms','pruned_ms','ratio','fewer_states_pct'])


def stability(design):
    d = pd.read_csv('ranking_instances.csv')
    counts = []
    for k in 'DNH':
        a = d[d.series == k]
        b = a[a.strict]
        counts.append([k,len(design[design.block == k]),len(a),a['first'].sum(),
                       a.second.sum(),a.either.sum(),b.winner_strict.sum(),b.order_full.sum(),len(b)])
    assert [x[2:] for x in counts] == [[101,6,17,22,96,79,101],[104,43,16,55,33,2,54],[50,7,8,14,44,36,50]]
    save('02_stability',counts,'series total eligible stage1 stage2 either winner full_order strict_denominator'.split())


def policies(d):
    p = d[d.stage == 'policy'].set_index(['task_id','method'])
    m = d[d.stage == 'matched_budget'].set_index(['task_id','method'])
    gb = p.xs('GB',level=1)
    yes, no = gb.index[gb.target_status == 'reachable'], gb.index[gb.target_status == 'unreachable']
    assert (len(yes),len(no)) == (101,49)
    gaps, internal, external = [], [], []
    for i in sorted(yes):
        gc = F(m.loc[(i,'GB'),'terminal_gc'])
        x = gc - F(97,100)
        y = gc - F(m.loc[(i,'C'),'terminal_gc'])
        assert x >= 0 and y >= 0
        gaps.append([i,x,y,y>x])
    assert sum(row[-1] for row in gaps) == 84
    pd.DataFrame(gaps,columns=['task_id','GB_surplus','GB_minus_additive','miss']).to_csv('threshold_gap.csv',index=False)
    for method in ['A','B','C','GB','CSS','MCC','Zhang','Guo','Dong']:
        a = p.xs(method,level=1)
        success = [i for i in yes if a.loc[i,'target_met'] == 1]
        costs = [(F(a.loc[i,'cost']),F(gb.loc[i,'cost'])) for i in success]
        excess = float(median(u-v for u,v in costs))
        if method in ['A','B','C','GB']:
            internal.append([method,len(success),excess,m.xs(method,level=1).target_met.sum()])
        else:
            gap = median(F(gb.loc[i,'terminal_gc'])-F(a.loc[i,'terminal_gc']) for i in no)
            external.append([method,len(success),excess,float(median(100*(1-v/u) for u,v in costs)),float(gap)])
    save('03a_policy',internal,['method','met','median_excess','met_at_optimal_cost'])
    contrasts = pd.read_csv('matched_contrasts.csv')
    save('03b_consensus',contrasts[contrasts.metric == 'terminal_gc'])
    save('B3_adaptations',external,['method','met','median_excess','median_saving_pct','median_gap_unreachable'])
    assert [r[1] for r in internal+external] == [65,65,100,101,43,100,99,100,100]


def case():
    a = pd.read_csv('initiatives.csv')
    assert (a.cells.sum(),a.steps.sum(),a.total_27360.sum()) == (148,184,2798)
    save('04_initiatives',a.assign(initial=a.Q0_720/720,revised=a.Qrec_720/720,
                                  standalone=a.standalone_27360/27360,interaction=a.interaction_27360/27360))
    save('05_margins',pd.read_csv('pairwise_margins.csv'))
    def scores(name):
        return set(pd.read_csv(name+'.csv').iloc[:,:4].itertuples(index=False,name=None))
    s = scores('attainable_scores')
    assert len(s) == 36 and s == scores('width_scores')
    sub = pd.read_csv(ROOT/'reference/kunshan/kunshan_subgroup_conflicts.csv')
    z = sub.groupby(['stage','relation_type']).Gamma_u.sum().reset_index()
    z['units_27360'] = (27360*z.Gamma_u).round().astype(int)
    assert sorted(z.units_27360) == [126,504,692,3112]
    save('A_attribution',z)


if __name__ == '__main__':
    design = pd.read_csv(ROOT/'study/kit/protocol/benchmark.csv')
    s = design[design.block == 'S']
    assert len(s) == 690 and s.seed.nunique() == 30
    save('B1_design',s[['variant','q','m','n','B','GC_target']].drop_duplicates())
    paired_times(raw(2))
    stability(design)
    policies(raw(4))
    case()
    print('Verified manuscript table inputs.')
