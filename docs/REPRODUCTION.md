# Reproduction guide

Run commands from the repository root. The replication snapshot for [the manuscript](../README.md) is `v1.0.2`. Use `python reproduce.py --help` for the command list. All stages check the tracked snapshot against `SHA256SUMS` and verify the original core and protocol hashes. A failed check identifies a missing or modified input. Restore a clean checkout before claiming replication. Output paths and filenames below refer to the first default run.

## From tables and figures to records

`python reproduce.py replay` writes the following under `build/replay/`. Each CSV retains the precision used for calculations. The paper rounds values for display.

| Manuscript | Files relative to the replay folder | Source or calculation |
| --- | --- | --- |
| Table 1 | `tables/01_times.csv`, `data/ratios_verified.csv` | Paired optimization and certification times |
| Figure 1 | `figures/optimization.pdf`, `data/figure1_verified.csv` | Scale, budget and empty-grade comparisons |
| Figure 2 | `figures/certification.pdf`, `data/fig2.csv` | Six-weight subset of 270 queries from `data/queries.csv` |
| Table 2 | `tables/02_stability.csv`, `data/ranking_instances.csv` | One event record per eligible panel, with directed margins in `data/pairs.csv` |
| Table 3 | `tables/03a_policy.csv`, `tables/03b_consensus.csv` | Original budget and common minimum-cost cap, with gain components in `data/matched_contrasts.csv` |
| Figure 3 | `figures/surplus.pdf`, `data/threshold_gap.csv` | Consensus loss and available surplus at the common cap |
| Table 4 | `tables/04_initiatives.csv`, `data/attribute_totals.csv` | Initial and revised scores, changed entries, steps and gain decomposition |
| Table 5 | `tables/05_margins.csv` | Recommended, extremal and attainable pairwise differences |
| Figure 4 | `figures/kunshan_rankings.pdf`, `data/attainable_scores.csv` | Joint projection of the four scores |
| Figure 5 | `figures/kunshan_targets.pdf`, `data/threshold_grid.csv` | Exact target grid. Panel deletions appear in `data/panel_deletions.csv` |
| Appendix A | `tables/A_attribution.csv` | Within- and between-group sums from the case decomposition |
| Appendix B, design and pruning | `tables/B1_design.csv`, `tables/B2_pruning.csv`, `data/ld_occupancy.csv` | 23 configurations per seed including the base, complete-pair ablation, traceback occupancy |
| Appendix B, ties and adaptations | `data/additive_ties.csv`, `data/D039_min.json`, `data/D039_max.json`, `tables/B3_adaptations.csv` | Extremes over tied additive optima and the five one-round adaptations |
| Appendix C | `data/width_scores.csv`, `data/pair_cutoffs.csv`, `data/cutoff_witnesses.json`, `data/grid_audit.csv` | Restricted interval widths, 51 pair cutoffs and decimal precision checks |

The replay checks 810 independent optimization values. It reconstructs 2,152 stored RQ3 plans and 1,754 RQ4 plans and checks their costs and scores. An attaining plan establishes feasibility at the reported value. To recompute the optimization bounds with the study solvers, run the corresponding fresh stage. The small-instance enumeration provides a separate check of optimality.

## Expected checks

- RQ1. The 690 main instances comprise 20 initially compliant, 435 positive-cost reachable and 235 unreachable instances. The additional 120 scale extensions reuse 30 base panels. The median paired EF/GB ratio on 670 nontrivial instances is 1.27. The first-run optimization MILP/GB ratio on 134 nontrivial instances is 107.54.
- RQ2. LD and WC agree on 594 directed queries. The 72 first-run MILP comparisons give median paired ratios of 35.31 against LD and 52.78 against WC.
- RQ3. Base, close-pair and dispersed panels have 101, 104 and 50 eligible instances. The respective stage-2 counts are 17, 16 and 8. Stage 1 and stage 2 may concern different pairs on the same panel. Count their union once. Both final columns in Table 2 condition on a strict recommended order, giving denominators 101, 54 and 50.
- RQ4. The four internal policies meet the target on 65, 65, 100 and 101 eligible base panels under the original budget. At the common minimum-cost cap these counts become 0, 0, 17 and 101. Allowing every additive tie-breaking choice raises the possible count to 18. D039 is the only ambiguous panel.
- Kunshan. The minimum is 184 steps with cost 92/3, and the largest consensus at that cost is 13271/13680. There are 36 distinct score vectors. The smallest lead of X2 is 49/720. X4 versus X3 permits both orders and a tie. X3 versus X1 permits both orders without a tie.

## Fresh experiments

The default dependencies were tested on Linux with Python 3.12.16. To approximate the original Windows 11 measurements, create a separate environment with Python 3.12.6 and install `requirements-reference.txt` instead. The archived environment files record the solver versions and the original machine. SciPy supplies HiGHS. No commercial solver is needed. The plotting scripts prefer Liberation Sans and fall back to available fonts. PDF bytes may vary across installations.

The launcher sets numerical thread limits to one. Avoid concurrent workloads, suspend power-saving changes and record the machine configuration when comparing wall times. The original machine had 15.75 GiB of RAM. Large LD tables and unpruned weight-class runs can require several GiB. CI intentionally excludes full benchmarking. Run one command at a time.

- `rq1` copies the frozen harness into the output directory. Look under `timing/output/RQ1_Fair_*/` for fresh records, ratios and the environment. The smoke output is marked separately and must be excluded from performance comparisons. Plan checks are outside the timed interval. The endpoint move cache is cleared before each EF and EF-trim call.
- `rq2` through `rq4` write to `results/` within the new stage folder. The launcher compares keyed scientific outputs with the release and checks the complete RQ3 and RQ4 witness documents. It does not compare machine times. The original WC-U run for R02_12_p2_1 reached the 180-second limit in repetition 3. Its two successful repetitions do not qualify for the five-run median. WC-U timeouts can differ on another computer. Its successful bounds are checked against LD.
- `case` reads only the initial expert entries for the solve. The launcher then checks five resulting tables against the archive. The case timing files are local diagnostics. Section 6 uses synthetic panels exclusively.
- `design` compares regenerated arrays by key and value. The ZIP container used by NumPy may differ. `validate` includes 108 enumeration tasks, 144 directed bounds, 432 witnesses, eight targeted fixtures and feedback-policy checks.

For DP-to-DP timings, take five-run medians within tasks before computing paired ratios. For a comparison with MILP, use the first run of both methods. The median of paired ratios generally differs from the ratio of medians. Certification times exclude the shared forward solve and include method-specific preprocessing. Limits are 120 seconds for optimization and 180 seconds for one directed certificate. Never pool a local rerun with the archived timing data.

The master manifest covers the distributed tree except itself. The checks detect changes to files relative to the manifest. Record the Git revision separately for provenance. A failed run leaves its partial results in place for diagnosis and does not create a success marker.
