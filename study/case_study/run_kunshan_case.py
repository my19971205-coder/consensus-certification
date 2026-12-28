"""Standalone Section 7 Deep Case Study Module: Kunshan "8·2" Dust Explosion Retrospective EGDM.

Independent of the synthetic panels. Write fresh computations to the requested directory.
- 7.1 & 7.2 Minimum-cost adjustment from the 480 initial anonymous HFLTS evaluations
  (q=20, m=4, n=6, g=3, B=48, GC*=97/100; auto-derived p=1, W=6, M=65, Lambda=27360,
   L=2796, Y*=2798, tau=2, s*=184, C*=92/3, initial GC=742/855, max GC at C*=13271/13680).
- 7.3 Full minimum-cost set X* vs max-gain subset X+ certification across all 12 directed pairs,
  exact discrete score projection (36 distinct score vectors in both X* and X+), and concrete
  verified witnesses for T* (recommended), X3 > X4 reversal, X4 == X3 tie, and X1 > X3 reversal.
- 7.4 Threshold sensitivity, leave-one-expert-out (20 panels of q=19) robustness, and clean
  6-recommended-pair batch timing (per-repetition fresh GB + 6-pair cert in the same environment,
  explicitly reporting branch, dense_state_limit, and allow_suffix_pruning for both WC default
  dense_p1 and WC sparse_pruned alongside LD shared-graph and R-MILP shared-matrix).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import env_guard as _env_guard  # noqa: F401 (enforce 1 thread before numpy/scipy)

import csv
from fractions import Fraction
import gc
from itertools import combinations, permutations, product
import json
import math
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark.env_guard import DEFAULT_CANDIDATE_DIR, DEFAULT_KIT_DIR, collect_and_verify_environment, require_assertions_enabled
from benchmark.milp_runner import run_i_milp_timed, run_r_milp_timed

DEFAULT_KUNSHAN_OUT = ROOT / "results_kunshan"


def _fmt(v: Any) -> Any:
    if isinstance(v, Fraction):
        return f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator)
    return v


def _plan_to_dict(cand_src: Any, h0: np.ndarray, plan: list, mat: np.ndarray, w: list[int], g: int) -> dict[str, Any]:
    plan_cost_exact = cand_src.metrics_and_attribution.plan_cost_exact
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    composite_scores_exact = cand_src.metrics_and_attribution.composite_scores_exact
    replayed = cand_src.apply_plan(h0, plan, g)
    assert np.array_equal(replayed, mat)
    c_ex = plan_cost_exact(plan, g)
    gc_ex = global_consensus_exact(mat, w, g)
    sc = composite_scores_exact(mat, w, g)
    order_str = " > ".join(
        "=".join(f"X{idx+1}" for idx in range(len(sc)) if sc[idx] == val)
        for val in sorted(set(sc), reverse=True)
    )
    return {
        "output_type": "algorithm_computed_witness_plan",
        "steps": int(np.abs(mat - h0).sum()),
        "cost_exact": _fmt(c_ex),
        "cost_float": round(float(c_ex), 6),
        "terminal_gc_exact": _fmt(gc_ex),
        "terminal_gc_float": round(float(gc_ex), 6),
        "n_modified_cells": len(plan),
        "n_modified_experts": len({a.expert for a in plan}),
        "scores_exact": {f"X{i+1}": _fmt(sc[i]) for i in range(len(sc))},
        "scores_float": {f"X{i+1}": round(float(sc[i]), 6) for i in range(len(sc))},
        "ranking_order": order_str,
        "edits": [
            {
                "expert_index": int(a.expert) + 1,
                "alternative": f"X{a.alternative + 1}",
                "attribute": f"C{a.attribute + 1}",
                "initial": [int(a.old_l), int(a.old_r)],
                "revised": [int(a.new_l), int(a.new_r)],
                "step_count": int(a.step_count),
            }
            for a in plan
        ],
    }


def _project_kunshan_score_sets(h0: np.ndarray, w: list[int], g: int, s_star: int, L_req: int, Y_star: int):
    """Independent endpoint-count DP projecting all distinct score vectors in X* and X+."""
    q, m, n, _ = h0.shape
    sd = 2 * g * q * sum(w)
    base = [0] * m
    menus = []
    for i, j, k in product(range(m), range(n), range(2)):
        x = sorted(int(v) for v in h0[:, i, j, k])
        a = int(w[j])
        base[i] += a * sum(x)
        init_disp = sum(abs(u - v) for u, v in combinations(x, 2))
        if not init_disp:
            continue
        opts = []
        for u_cnt in range(q - x.count(g) + 1):
            for d_cnt in range(min(q - u_cnt, q - x.count(0)) + 1):
                y = [v + (e < u_cnt) - (e >= q - d_cnt) for e, v in enumerate(x)]
                new_disp = sum(abs(u - v) for u, v in combinations(y, 2))
                opts.append((u_cnt + d_cnt, (init_disp - new_disp) * a, (u_cnt - d_cnt) * a))
        menus.append((i, opts))

    suff = [{0: 0}]
    for _, opts in reversed(menus):
        row: dict[int, int] = {}
        for t, y in suff[-1].items():
            for c, dy, _ in opts:
                if t + c <= s_star and y + dy > row.get(t + c, -(10**20)):
                    row[t + c] = y + dy
        suff.append(row)
    best = suff.pop()
    assert best[s_star] == Y_star

    states = {(0, tuple(base)): (0, ())}
    for idx_m, (i, opts) in enumerate(menus):
        row_s: dict[tuple[int, tuple[int, ...]], tuple[int, tuple[tuple[int, int], ...]]] = {}
        after = suff.pop()
        for (t, vec), (y, trace_ud) in states.items():
            for opt_ix, (c, dy, v) in enumerate(opts):
                if t + c > s_star or y + dy + after.get(s_star - t - c, -(10**20)) < L_req:
                    continue
                key = (t + c, vec[:i] + (vec[i] + v,) + vec[i + 1 :])
                prev = row_s.get(key)
                if prev is None or y + dy > prev[0]:
                    row_s[key] = (y + dy, trace_ud + ((idx_m, opt_ix),))
        states = row_s

    full_vecs = {vec: info for (t, vec), info in states.items() if t == s_star and info[0] >= L_req}
    plus_vecs = {vec: info for vec, info in full_vecs.items() if info[0] == Y_star}

    # Reconstruct an actual valid HFLTS matrix witness for X4 == X3 tie if attainable
    tie_43_mat = None
    for vec, (_, trace_ud) in full_vecs.items():
        if vec[3] == vec[2]:
            new_arr = h0.copy()
            active_idx = 0
            trace_map = dict(trace_ud)
            for i, j, k in product(range(m), range(n), range(2)):
                col = h0[:, i, j, k]
                if np.all(col == col[0]):
                    continue
                opt_ix = trace_map[active_idx]
                active_idx += 1
                order_e = np.argsort(col, kind="mergesort")
                x_sorted = col[order_e]
                cur = 0
                chosen_y = None
                for u_cnt in range(q - int((x_sorted == g).sum()) + 1):
                    for d_cnt in range(min(q - u_cnt, q - int((x_sorted == 0).sum())) + 1):
                        if cur == opt_ix:
                            chosen_y = np.array(
                                [int(v) + (e < u_cnt) - (e >= q - d_cnt) for e, v in enumerate(x_sorted)],
                                dtype=int,
                            )
                            break
                        cur += 1
                    if chosen_y is not None:
                        break
                assert chosen_y is not None
                new_arr[order_e, i, j, k] = chosen_y
            new_arr.sort(axis=-1)
            tie_43_mat = new_arr
            break

    return sd, full_vecs, plus_vecs, tie_43_mat


def run_kunshan_case_study(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    out_dir: Path = DEFAULT_KUNSHAN_OUT,
    dp_reps: int = 5,
) -> dict[str, Any]:
    """Execute complete Section 7 Kunshan single-case verification, witnesses, robustness, and batch timing."""
    require_assertions_enabled()
    out_dir.mkdir(parents=True, exist_ok=True)
    env_meta = collect_and_verify_environment(candidate_dir, kit_dir, out_json=out_dir / "kunshan_environment.json")

    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    import src as cand_src  # type: ignore[import-not-found]
    from rank_events import summarize  # type: ignore[import-not-found]

    case = cand_src.load_kunshan_case()
    h0 = case["initial"]
    w = [int(x) for x in case["weights_int"]]
    g = int(case["g"])
    B = case["budget"]
    gc_target = case["target"]
    expert_ids = case["expert_ids"]
    assert h0.shape == (20, 4, 6, 2)

    with threadpool_limits(limits=1):
        # -------------------------------------------------------------------
        # 7.2 Minimum-Cost Consensus Adjustment (Auto-derived parameters)
        # -------------------------------------------------------------------
        gb = cand_src.solve_grade_boundary_dp(h0, w, g, B, gc_target)
        ef = cand_src.solve_endpoint_frontier_dp(h0, w, g, B, gc_target)
        cm = run_i_milp_timed(cand_src, h0, w, g, B, gc_target, 120.0)
        assert cm["status"] == "ok"

        p_derived = len(set(gb.a_weights))
        W_derived = int(gb.W)
        assert (gb.q, gb.m, gb.n, gb.g) == (20, 4, 6, 3)
        assert (p_derived, W_derived) == (1, 6), f"Expected p=1, W=6 on Kunshan, got {(p_derived, W_derived)}"
        assert (gb.M, gb.Lambda, gb.L_required, gb.Y_star, gb.tau) == (65, 27360, 2796, 2798, 2)
        assert gb.s_star == ef["s_star"] == cm["steps"] == 184
        assert gb.cost_exact == ef["cost_exact"] == cm["cost_exact"] == Fraction(92, 3)
        assert gb.initial_gc_exact == Fraction(742, 855)
        assert gb.terminal_gc_exact == ef["terminal_gc_exact"] == cm["terminal_gc_exact"] == Fraction(13271, 13680)

        dec = cand_src.decompose_plan_interactions(h0, gb.plan, w, g)
        groups, sil = cand_src.identify_subgroups(h0, w, g)
        units_before = cand_src.multilevel_conflict_decomposition(h0, groups, w, g)
        units_after = cand_src.multilevel_conflict_decomposition(gb.revised_matrix, groups, w, g)
        rec_scores = cand_src.metrics_and_attribution.composite_scores_exact(gb.revised_matrix, w, g)
        init_scores = cand_src.metrics_and_attribution.composite_scores_exact(h0, w, g)

        # Save algorithm-computed recommended adjustments (explicitly marked as model output)
        with (out_dir / "kunshan_recommended_adjustments.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow([
                "expert_id", "alternative", "attribute", "initial_l", "initial_r",
                "model_revised_l", "model_revised_r", "step_count", "source_label",
            ])
            for a in gb.plan:
                wr.writerow([
                    expert_ids[a.expert], f"X{a.alternative+1}", f"C{a.attribute+1}",
                    a.old_l, a.old_r, a.new_l, a.new_r, a.step_count, "algorithm_1_recommended_output",
                ])

        with (out_dir / "kunshan_subgroup_conflicts.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(units_before[0].keys()) + ["stage"])
            wr.writeheader()
            for u in units_before:
                wr.writerow({**u, "stage": "initial"})
            for u in units_after:
                wr.writerow({**u, "stage": "post_recommended"})

        # -------------------------------------------------------------------
        # 7.3 Full Minimum-Cost Set X* vs Max-Gain Subset X+ Certification
        # -------------------------------------------------------------------
        gb_plus = cand_src.solve_grade_boundary_dp(h0, w, g, B, gb.terminal_gc_exact)
        assert gb_plus.s_star == gb.s_star == 184 and gb_plus.tau == 0

        sd, full_vecs, plus_vecs, tie_43_mat = _project_kunshan_score_sets(
            h0, w, g, gb.s_star, gb.L_required, gb.Y_star
        )
        assert len(full_vecs) == 36 and len(plus_vecs) == 36

        full_bounds: dict[tuple[int, int], Fraction] = {}
        plus_bounds: dict[tuple[int, int], Fraction] = {}
        full_certs: dict[tuple[int, int], Any] = {}
        dir_rows = []
        g_ld_full = cand_src.build_backward_loss_graph(gb)
        for i, k in permutations(range(4), 2):
            c_wc_sp = cand_src.certify_pair_weight_class_dp(
                h0, gb, i, k, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
            )
            c_wc_dn = cand_src.certify_pair_weight_class_dp(
                h0, gb, i, k, recover_plan=True, dense_state_limit=250_000, allow_suffix_pruning=False
            )
            c_ld = cand_src.certify_pair_backward_dp(h0, gb, i, k, recover_plan=True, graph=g_ld_full)
            c_plus = cand_src.certify_pair_weight_class_dp(
                h0, gb_plus, i, k, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
            )
            assert c_wc_sp.min_margin_exact == c_wc_dn.min_margin_exact == c_ld.min_margin_exact
            full_bounds[(i, k)] = c_wc_sp.min_margin_exact
            plus_bounds[(i, k)] = c_plus.min_margin_exact
            full_certs[(i, k)] = c_wc_sp
            proj_min = min(Fraction(v[i] - v[k], sd) for v in full_vecs)
            assert proj_min == c_wc_sp.min_margin_exact
            dir_rows.append({
                "i": f"X{i+1}",
                "k": f"X{k+1}",
                "recommended_diff": _fmt(rec_scores[i] - rec_scores[k]),
                "max_gain_lower": _fmt(c_plus.min_margin_exact),
                "full_set_lower": _fmt(c_wc_sp.min_margin_exact),
                "full_set_lower_float": round(float(c_wc_sp.min_margin_exact), 6),
            })

        with (out_dir / "kunshan_12directed_bounds.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(dir_rows[0].keys()))
            wr.writeheader()
            wr.writerows(dir_rows)

        # Verify exact 6 recommended pairs against Section 1.2 audit checklist
        order_alts = sorted(range(4), key=lambda idx: (-rec_scores[idx], idx))
        assert [idx + 1 for idx in order_alts] == [2, 4, 3, 1]
        pairs_6 = list(combinations(order_alts, 2))
        expected_6 = {
            (1, 3): Fraction(49, 720),   # X2 - X4
            (1, 2): Fraction(49, 720),   # X2 - X3
            (1, 0): Fraction(31, 360),   # X2 - X1
            (3, 2): Fraction(-1, 90),    # X4 - X3
            (3, 0): Fraction(1, 144),    # X4 - X1
            (2, 0): Fraction(-1, 240),   # X3 - X1
        }
        pair6_rows = []
        for i, k in pairs_6:
            assert full_bounds[(i, k)] == expected_6[(i, k)]
            vals_full = {Fraction(v[i] - v[k], sd) for v in full_vecs}
            pair6_rows.append({
                "pair": f"X{i+1} - X{k+1}",
                "recommended_diff_exact": _fmt(rec_scores[i] - rec_scores[k]),
                "recommended_diff_float": round(float(rec_scores[i] - rec_scores[k]), 6),
                "max_gain_lower_exact": _fmt(plus_bounds[(i, k)]),
                "max_gain_upper_exact": _fmt(-plus_bounds[(k, i)]),
                "full_lower_exact": _fmt(full_bounds[(i, k)]),
                "full_upper_exact": _fmt(-full_bounds[(k, i)]),
                "full_lower_float": round(float(full_bounds[(i, k)]), 6),
                "full_upper_float": round(float(-full_bounds[(k, i)]), 6),
                "discrete_tie_attainable": int(Fraction(0, 1) in vals_full),
                "status": cand_src.ranking_certification_dp.classify_bounds(
                    full_bounds[(i, k)], -full_bounds[(k, i)]
                ),
            })
        with (out_dir / "kunshan_6pairs_table.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(pair6_rows[0].keys()))
            wr.writeheader()
            wr.writerows(pair6_rows)

        # Export concrete audited witnesses (recommended T*, X3>X4 reversal, X4==X3 tie, X1>X3 reversal)
        extract_plan = cand_src.metrics_and_attribution.extract_plan
        witness_payload: dict[str, Any] = {
            "recommended_plan_T_star": _plan_to_dict(cand_src, h0, gb.plan, gb.revised_matrix, w, g),
            "reversal_X3_over_X4_witness": _plan_to_dict(
                cand_src, h0, full_certs[(3, 2)].attaining_plan, full_certs[(3, 2)].attaining_matrix, w, g
            ),
            "reversal_X1_over_X3_witness": _plan_to_dict(
                cand_src, h0, full_certs[(2, 0)].attaining_plan, full_certs[(2, 0)].attaining_matrix, w, g
            ),
        }
        if tie_43_mat is not None:
            tie_plan = extract_plan(h0, tie_43_mat, g=g)
            witness_payload["exact_tie_X4_eq_X3_witness"] = _plan_to_dict(
                cand_src, h0, tie_plan, tie_43_mat, w, g
            )
            assert (
                witness_payload["exact_tie_X4_eq_X3_witness"]["scores_exact"]["X4"]
                == witness_payload["exact_tie_X4_eq_X3_witness"]["scores_exact"]["X3"]
            )
        (out_dir / "kunshan_reversal_witnesses.json").write_text(
            json.dumps(witness_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # -------------------------------------------------------------------
        # 7.4a Threshold Sensitivity & Leave-One-Expert-Out Robustness
        # -------------------------------------------------------------------
        thr_rows = []
        for thr_str in ("90/100", "92/100", "94/100", "95/100", "96/100", "97/100", "98/100"):
            thr_f = Fraction(thr_str)
            r_t = cand_src.solve_grade_boundary_dp(h0, w, g, B, thr_f)
            if not r_t.target_met:
                thr_rows.append({
                    "gc_target": thr_str,
                    "reachable": 0,
                    "s_star": "",
                    "cost_exact": "",
                    "tau": "",
                    "recommended_winner": "",
                    "full_invariant_winner": "",
                    "full_invariant_order": "",
                })
                continue
            sc_t = cand_src.metrics_and_attribution.composite_scores_exact(r_t.revised_matrix, w, g)
            r_tp = cand_src.solve_grade_boundary_dp(h0, w, g, B, r_t.terminal_gc_exact)
            f_b = {
                (a, b): cand_src.certify_pair_weight_class_dp(
                    h0, r_t, a, b, False, dense_state_limit=0, allow_suffix_pruning=True
                ).min_margin_exact
                for a, b in permutations(range(4), 2)
            }
            p_b = {
                (a, b): cand_src.certify_pair_weight_class_dp(
                    h0, r_tp, a, b, False, dense_state_limit=0, allow_suffix_pruning=True
                ).min_margin_exact
                for a, b in permutations(range(4), 2)
            }
            ev = summarize(sc_t, p_b, f_b)
            win_idx = max(range(4), key=lambda idx: sc_t[idx])
            thr_rows.append({
                "gc_target": thr_str,
                "reachable": 1,
                "s_star": r_t.s_star,
                "cost_exact": _fmt(r_t.cost_exact),
                "tau": r_t.tau,
                "recommended_winner": f"X{win_idx+1}" if ev["rec_unique_winner"] else "tie",
                "full_invariant_winner": int(bool(ev["full_invariant_winner"])),
                "full_invariant_order": int(bool(ev["full_invariant_order"])),
                "full_any_reversal": int(bool(ev["full_any_reversal"])),
            })
        with (out_dir / "kunshan_threshold_sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(thr_rows[0].keys()))
            wr.writeheader()
            wr.writerows(thr_rows)

        loo_rows = []
        for drop_idx in range(20):
            keep_mask = [e for e in range(20) if e != drop_idx]
            h_sub = h0[keep_mask]
            B_sub = Fraction(48 * 19, 20)  # proportional per-expert budget cap
            r_l = cand_src.solve_grade_boundary_dp(h_sub, w, g, B_sub, gc_target)
            assert r_l.target_met
            sc_l = cand_src.metrics_and_attribution.composite_scores_exact(r_l.revised_matrix, w, g)
            r_lp = cand_src.solve_grade_boundary_dp(h_sub, w, g, B_sub, r_l.terminal_gc_exact)
            f_b = {
                (a, b): cand_src.certify_pair_weight_class_dp(
                    h_sub, r_l, a, b, False, dense_state_limit=0, allow_suffix_pruning=True
                ).min_margin_exact
                for a, b in permutations(range(4), 2)
            }
            p_b = {
                (a, b): cand_src.certify_pair_weight_class_dp(
                    h_sub, r_lp, a, b, False, dense_state_limit=0, allow_suffix_pruning=True
                ).min_margin_exact
                for a, b in permutations(range(4), 2)
            }
            ev = summarize(sc_l, p_b, f_b)
            win_idx = max(range(4), key=lambda idx: sc_l[idx])
            loo_rows.append({
                "omitted_expert": expert_ids[drop_idx],
                "q_panel": 19,
                "s_star": r_l.s_star,
                "cost_exact": _fmt(r_l.cost_exact),
                "tau": r_l.tau,
                "recommended_winner": f"X{win_idx+1}" if ev["rec_unique_winner"] else "tie",
                "X2_unique_invariant_winner": int(win_idx == 1 and bool(ev["full_invariant_winner"])),
                "full_invariant_order": int(bool(ev["full_invariant_order"])),
                "full_any_reversal": int(bool(ev["full_any_reversal"])),
            })
        with (out_dir / "kunshan_leave_one_expert_out.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(loo_rows[0].keys()))
            wr.writeheader()
            wr.writerows(loo_rows)

        # -------------------------------------------------------------------
        # 7.4b Clean 6-Recommended-Direction Batch Timing (Per-Rep Fresh GB + Cert)
        # -------------------------------------------------------------------
        # Warmup on Kunshan outside timing
        _ = cand_src.solve_grade_boundary_dp(h0, w, g, B, gc_target)
        _ = cand_src.certify_all_pairs_backward_dp(h0, gb)
        _ = cand_src.certify_all_pairs_weight_class_dp(h0, gb)
        gc.collect()

        rng_b = np.random.Generator(np.random.PCG64(np.random.SeedSequence([660002, 707])))
        methods_r1 = [str(x) for x in rng_b.permutation(["LD", "WC_default_dense", "WC_sparse_pruned", "R-MILP"])]
        dp_ms = [m for m in methods_r1 if m != "R-MILP"]
        rep_records = []

        for rep_i in range(1, dp_reps + 1):
            # Shared GB run for this repetition r (counted ONCE in end-to-end time of rep r)
            gc.collect()
            t_gb0 = perf_counter()
            gb_r = cand_src.solve_grade_boundary_dp(h0, w, g, B, gc_target)
            gb_ms_r = 1000.0 * (perf_counter() - t_gb0)
            rec_r = cand_src.metrics_and_attribution.composite_scores_exact(gb_r.revised_matrix, w, g)
            ord_r = sorted(range(gb_r.m), key=lambda idx: (-rec_r[idx], idx))
            pairs_r = [(ord_r[a], ord_r[b]) for a in range(gb_r.m) for b in range(a + 1, gb_r.m)]

            cur_order = (
                methods_r1
                if rep_i == 1
                else dp_ms[((rep_i - 1) % len(dp_ms)) :] + dp_ms[: ((rep_i - 1) % len(dp_ms))]
            )
            for ord_idx, m in enumerate(cur_order, start=1):
                gc.collect()
                if m == "LD":
                    t0 = perf_counter()
                    g_ld = cand_src.build_backward_loss_graph(gb_r)
                    t1 = perf_counter()
                    cs = [
                        cand_src.certify_pair_backward_dp(h0, gb_r, a, b, recover_plan=True, graph=g_ld)
                        for a, b in pairs_r
                    ]
                    t2 = perf_counter()
                    cert_ms = 1000.0 * (t2 - t0)
                    prep_ms = 1000.0 * (t1 - t0)
                    solve_ms = 1000.0 * (t2 - t1)
                    branch = "shared_loss_graph_int64"
                    d_lim_str, prune_str = "NA", "NA"
                    assert all(cs[ix].min_margin_exact == expected_6[pairs_r[ix]] for ix in range(6))
                elif m == "WC_default_dense":
                    # Default Kunshan branch: (184+1)*(2*184+1) = 68,265 <= 250,000 -> dense_p1
                    t0 = perf_counter()
                    cs = [
                        cand_src.certify_pair_weight_class_dp(
                            h0, gb_r, a, b, recover_plan=True, dense_state_limit=250_000, allow_suffix_pruning=False
                        )
                        for a, b in pairs_r
                    ]
                    cert_ms = 1000.0 * (perf_counter() - t0)
                    prep_ms, solve_ms = 0.0, cert_ms
                    branch = "dense_p1 (68265 <= 250000)"
                    d_lim_str, prune_str = "250000", "False"
                    assert all(cs[ix].min_margin_exact == expected_6[pairs_r[ix]] for ix in range(6))
                elif m == "WC_sparse_pruned":
                    t0 = perf_counter()
                    cs = [
                        cand_src.certify_pair_weight_class_dp(
                            h0, gb_r, a, b, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
                        )
                        for a, b in pairs_r
                    ]
                    cert_ms = 1000.0 * (perf_counter() - t0)
                    prep_ms, solve_ms = 0.0, cert_ms
                    branch = "sparse_pruned"
                    d_lim_str, prune_str = "0", "True"
                    assert all(cs[ix].min_margin_exact == expected_6[pairs_r[ix]] for ix in range(6))
                else:
                    rm_b = run_r_milp_timed(cand_src, h0, w, gb_r.s_star, gc_target, g, pairs_r, 180.0)
                    assert all(pr["status"] == "ok" for pr in rm_b["pairs"])
                    assert all(rm_b["pairs"][ix]["lower_exact"] == expected_6[pairs_r[ix]] for ix in range(6))
                    cert_ms = rm_b["total_wall_ms"]
                    prep_ms = rm_b["prep_ms"]
                    solve_ms = sum(pr["solve_ms"] for pr in rm_b["pairs"])
                    branch = "shared_milp_matrix"
                    d_lim_str, prune_str = "NA", "NA"

                rep_records.append({
                    "rep": rep_i,
                    "order": ord_idx,
                    "method": m,
                    "branch": branch,
                    "dense_state_limit": d_lim_str,
                    "allow_suffix_pruning": prune_str,
                    "directions_certified": 6,
                    "time_gb_ms": round(gb_ms_r, 4),
                    "time_prep_ms": round(prep_ms, 4),
                    "time_solve_ms": round(solve_ms, 4),
                    "time_cert_6pairs_ms": round(cert_ms, 4),
                    "time_end_to_end_ms": round(gb_ms_r + cert_ms, 4),
                })

        with (out_dir / "kunshan_batch_timing_reps.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rep_records[0].keys()))
            wr.writeheader()
            wr.writerows(rep_records)

        # Summarize medians + exact paired per-rep ratios against WC_sparse_pruned and WC_default_dense
        by_m: dict[str, list[dict[str, Any]]] = {}
        for rec in rep_records:
            by_m.setdefault(rec["method"], []).append(rec)
        wc_sp_by_rep = {r["rep"]: r for r in by_m["WC_sparse_pruned"]}
        wc_dn_by_rep = {r["rep"]: r for r in by_m["WC_default_dense"]}

        batch_sum_rows = []
        for m in ["WC_default_dense", "WC_sparse_pruned", "LD", "R-MILP"]:
            recs = sorted(by_m[m], key=lambda x: x["rep"])
            cert_vals = [r["time_cert_6pairs_ms"] for r in recs]
            e2e_vals = [r["time_end_to_end_ms"] for r in recs]
            gb_vals = [r["time_gb_ms"] for r in recs]
            cert_ratios_sp = [r["time_cert_6pairs_ms"] / wc_sp_by_rep[r["rep"]]["time_cert_6pairs_ms"] for r in recs]
            e2e_ratios_sp = [r["time_end_to_end_ms"] / wc_sp_by_rep[r["rep"]]["time_end_to_end_ms"] for r in recs]
            cert_ratios_dn = [r["time_cert_6pairs_ms"] / wc_dn_by_rep[r["rep"]]["time_cert_6pairs_ms"] for r in recs]
            batch_sum_rows.append({
                "method": m,
                "branch": recs[0]["branch"],
                "dense_state_limit": recs[0]["dense_state_limit"],
                "allow_suffix_pruning": recs[0]["allow_suffix_pruning"],
                "reps": len(recs),
                "directions_scope": "6_recommended_directions (shared GB counted once)",
                "median_gb_ms": round(float(median(gb_vals)), 4),
                "median_cert_6pairs_ms": round(float(median(cert_vals)), 4),
                "median_end_to_end_ms": round(float(median(e2e_vals)), 4),
                "paired_cert_ratio_vs_WC_sparse_median": round(float(median(cert_ratios_sp)), 4),
                "paired_e2e_ratio_vs_WC_sparse_median": round(float(median(e2e_ratios_sp)), 4),
                "paired_cert_ratio_vs_WC_dense_median": round(float(median(cert_ratios_dn)), 4),
            })
        with (out_dir / "kunshan_batch_timing_6pairs.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(batch_sum_rows[0].keys()))
            wr.writeheader()
            wr.writerows(batch_sum_rows)

        summary = {
            "case": "Kunshan",
            "environment_id": env_meta["environment_id"],
            "dimensions": {"q": gb.q, "m": gb.m, "n": gb.n, "g": gb.g, "unique_evaluations": 480},
            "derived_weight_parameters": {"a_weights": list(gb.a_weights), "p": p_derived, "W": W_derived},
            "optimization_exact": {
                "R_active_endpoint_vectors": gb.R,
                "M_nontrivial_boundaries": gb.M,
                "Lambda": gb.Lambda,
                "L_required": gb.L_required,
                "Y_star": gb.Y_star,
                "tau": gb.tau,
                "s_star": gb.s_star,
                "min_cost_exact": _fmt(gb.cost_exact),
                "min_cost_float": round(gb.cost, 6),
                "initial_gc_exact": _fmt(gb.initial_gc_exact),
                "initial_gc_float": round(float(gb.initial_gc_exact), 6),
                "terminal_gc_exact": _fmt(gb.terminal_gc_exact),
                "terminal_gc_float": round(float(gb.terminal_gc_exact), 6),
                "standalone_gain_exact": _fmt(dec["standalone_gain_exact"]),
                "interaction_gain_exact": _fmt(dec["interaction_gain_exact"]),
                "n_modified_cells": len(gb.plan),
                "n_modified_experts": len({a.expert for a in gb.plan}),
                "initial_scores_exact": {f"X{i+1}": _fmt(init_scores[i]) for i in range(4)},
                "recommended_scores_exact": {f"X{i+1}": _fmt(rec_scores[i]) for i in range(4)},
                "subgroup_sizes": [int(x) for x in np.bincount(groups) if x > 0],
                "silhouette": round(float(sil), 6),
            },
            "certification_summary": {
                "distinct_score_vectors_X_plus": len(plus_vecs),
                "distinct_score_vectors_X_star": len(full_vecs),
                "invariant_winner": "X2",
                "reversible_pairs": ["X4 - X3 (tie attainable)", "X3 - X1 (reversible without tie)"],
                "leave_one_expert_out_X2_winner_rate": f"{sum(r['X2_unique_invariant_winner'] for r in loo_rows)}/20",
            },
        }
        (out_dir / "kunshan_optimization_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("[KUNSHAN SECTION 7 COMPLETE] All exact parameters, 12 bounds, witnesses, LOO, and batch timings verified!", flush=True)
        return summary


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=ROOT / "reproduced" / "section7")
    output = cli.parse_args().out.resolve()
    if output == DEFAULT_KUNSHAN_OUT.resolve() or (output.exists() and any(output.iterdir())):
        cli.error("Choose a fresh --out directory to preserve existing outputs.")
    run_kunshan_case_study(out_dir=output)
