# Inputs, outputs and units

## Synthetic experiments

[benchmark.csv](../study/kit/protocol/benchmark.csv) contains 1,862 rows. The column `id` joins to `task_id` in the logs. Use the `matrix` key to index [matrices.npz](../study/kit/inputs/matrices.npz) with `numpy.load(..., allow_pickle=False)`. The 693 arrays are shared across design conditions. Their axes are expert, alternative, criterion and endpoint (lower, upper).

| Block | Rows | Purpose |
| --- | ---: | --- |
| V | 108 | Enumeration tests |
| S | 690 | Optimization at different problem sizes, budgets and targets |
| G | 120 | Empty-grade extensions of 30 S baselines |
| R | 540 | Certification under changes in weights and slack |
| Q | 54 | Certification under changes in panel size |
| D | 150 | Base panels used in both RQ3 and RQ4 |
| N | 150 | Close-pair panels |
| H | 50 | Dispersed panels at budget 200, reported separately |

The initial generator manifest has 1,812 rows. [The H schedule](../study/kit/auxiliary/supplement_H.csv) supplies the remaining 50 using existing arrays. The protocol strips design-only fields and specifies the directed queries. The integer criterion weights in the six-criterion base design are 16, 17, 19, 21, 23 and 24. They sum to 120. The timing harness carries a self-contained copy of its own 810-task input subset. Its `ref_*` columns support verification and never enter the solver arguments.

- `q`, `m`, `n` count experts, alternatives and criteria. Grades run from 0 through `g`. The budget is `B` and the consensus target is `GC_target`. One step changes one endpoint by one grade and costs 1/(2g).
- The panel profiles 6, 12 and 22 indicate concentrated, mixed and dispersed disagreement. A query's `i` and `k` are one-based alternative indices. The score difference is the score of i minus the score of k.
- `s_star` is the minimum positive step count on eligible instances. The scaled gain surplus `tau` is the largest gain at that cost less the required gain. A zero surplus restricts the feasible set to maximizers. A negative lower difference permits a reversal of a positive recommendation. A tie requires an attainable zero.
- Integer and fractional strings preserve exact values. In Python, use `fractions.Fraction(text)` before any conversion to floating point. Some logs use a blank field for quantities outside the scope of a run.

## Archived records

| Path under `reference/` | Rows | Description |
| --- | ---: | --- |
| `rq1/runs.csv` | 8,988 | Optimization with the final cache and timing protocol |
| `synthetic/runs_rq2.csv` | 6,739 | Shared forward solve, certification, pruning controls and MILP |
| `synthetic/runs_rq3.csv` | 6,725 | 350 recommendations, 255 additional maximum-gain queries and 6,120 directed bounds |
| `synthetic/runs_rq4.csv` | 1,754 | Nine policies on 150 panels and four policies on 101 panels at a common cost cap |

These 24,206 records use two schemas. Keep them separate. The RQ1 key is (task_id, method, rep). The other logs use run_id. Repeated measurements, policy variants, and alternative directions do not count as separate panels. The RQ2 diagnostics are separate measurements for state counts and memory. Keys in witness paths refer to files in the corresponding `witnesses_rq3.zip` and `witnesses_rq4.zip` archives under `reference/synthetic/`. The scripts read JSON members without extracting them.

RQ3 uses `max_gain` for the subset maximizing consensus at minimum cost and `full` for all minimum-cost plans satisfying the original target. RQ4 uses A for static greedy, B for dynamic greedy, C for additive optimization and GB for the exact joint policy. CSS, MCC, Zhang, Guo and Dong identify the adaptations defined in Appendix B.4. They implement the common single-round comparison protocol.

## Kunshan case

The [case driver](../study/case_study/run_kunshan_case.py) reads the evaluations bundled with the project. The synthetic experiments in Section 6 use separate inputs.

[Initial evaluations](../study/candidate/data/kunshan_evaluations.csv) contain 480 retrospective assessments from 20 experts, four initiatives and six benefit criteria. Each row is identified by a coded expert ID, an alternative and a criterion. The two integer endpoints encode a closed interval on grades 0 to 3. There are 124 singleton and 356 adjacent-grade entries. No names, contact details, individual biographies or ID crosswalk are supplied.

| ID | Initiative |
| --- | --- |
| X1 | Shift preparedness |
| X2 | Hazard reporting and follow-up |
| X3 | Joint drills |
| X4 | Medical coordination |

The criteria are expected casualty reduction (C1), coverage of shift workers (C2), speed of information transfer (C3), feasibility within six months (C4), affordability of recurring costs (C5) and coordination across agencies (C6). All experts have equal weight. Each criterion has weight 1/6. The baseline budget of 48 permits 288 endpoint steps and the target is 97/100.

[Case outputs](../reference/kunshan) are calculations based on simultaneous implementation of model recommendations. In particular, the 148 changed entries in `kunshan_recommended_adjustments.csv` are model revisions. They provide no evidence about expert acceptance or subsequent implementation. In the generated CSV files, suffixes `_720` and `_27360` denote integer numerators for scores and consensus contributions respectively.
