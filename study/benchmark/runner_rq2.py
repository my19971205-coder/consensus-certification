"""Step 2a RQ2 Driver (Section 6.3): Computational Cost of Ranking Certification (Pure Synthetic).
Executes ONLY synthetic certification tasks (strictly isolated from Section 7 empirical case):
- R block (540 tasks) & Q block (54 tasks) = 594 main certification tasks:
  * Conditioned on a common single-task GB forward solve (T_total = T_GB + T_cert).
  * LD: Algorithm 2 (loss-based backward DP, starting from build_backward_loss_graph, with witness recovery).
  * WC: Proposition 5 (sparse states, dense_state_limit=0, allow_suffix_pruning=True across ALL p).
  * WC-U: Proposition 5 ablation without suffix pruning (18 tasks: first 9 R seeds, p1 & p2 mid slack).
  * WC-D: Proposition 5 equal-weight dense table ablation (9 tasks: first 9 R seeds, p1 mid slack, limit=250000).
  * R-MILP: Single-direction Compact Ranking MILP (72 tasks: first 6 R seeds x p1/p2/p3/p6 x 3 slacks, 180s limit).
"""
from __future__ import annotations

from . import env_guard as _env_guard  # noqa: F401 (enforce 1 thread before numpy/scipy)

import csv
from fractions import Fraction
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .diagnostics import call_with_wall_timeout, measure_peak_mib, profile_ld_cert, profile_wc_cert
from .env_guard import (
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_KIT_DIR,
    DEFAULT_RESULTS_DIR,
    collect_and_verify_environment,
    require_assertions_enabled,
)
from .milp_runner import run_r_milp_timed
from .schema_io import RunLogger, fmt_val, load_protocol_tasks, parse_task_inputs


def _max_person_cost(plan: list, g: int) -> Fraction:
    if not plan:
        return Fraction(0, 1)
    by_exp: dict[int, int] = {}
    for a in plan:
        by_exp[a.expert] = by_exp.get(a.expert, 0) + a.step_count
    return Fraction(max(by_exp.values()), 2 * g)


def _verify_cert_witness(cand_src: Any, h: np.ndarray, gb_res: Any, gc_target: Fraction, i0: int, k0: int, plan: list, mat: np.ndarray, lower_exact: Fraction) -> bool:
    apply_plan = cand_src.apply_plan
    plan_cost_exact = cand_src.metrics_and_attribution.plan_cost_exact
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    composite_scores_exact = cand_src.metrics_and_attribution.composite_scores_exact

    replayed = apply_plan(h, plan, gb_res.g)
    if not np.array_equal(replayed, mat):
        return False
    if plan_cost_exact(plan, gb_res.g) != gb_res.cost_exact:
        return False
    if global_consensus_exact(replayed, gb_res.a_weights, gb_res.g) < gc_target:
        return False
    scores = composite_scores_exact(replayed, gb_res.a_weights, gb_res.g)
    return (scores[i0] - scores[k0]) == lower_exact


def _warmup_rq2(cand_src: Any, kit_dir: Path) -> None:
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from make_design import sample  # type: ignore[import-not-found]

    h_w = sample(660998, 12, 4, 6, 1).astype(int)
    w_w = [16, 17, 19, 21, 23, 24]
    gb = cand_src.solve_grade_boundary_dp(h_w, w_w, 3, Fraction(144, 5), Fraction(96, 100))
    if gb.target_met and gb.s_star > 0:
        g_ld = cand_src.ranking_certification_dp.build_backward_loss_graph(gb)
        cand_src.ranking_certification_dp.certify_pair_backward_dp(h_w, gb, 0, 1, True, g_ld)
        cand_src.ranking_certification_dp.certify_pair_weight_class_dp(
            h_w, gb, 0, 1, True, dense_state_limit=0, allow_suffix_pruning=True
        )
        run_r_milp_timed(cand_src, h_w, w_w, gb.s_star, Fraction(96, 100), 3, [(0, 1)], 30.0)
    cand_src.reference_endpoint_dp._move_counts.cache_clear()
    gc.collect()


def run_rq2_experiments(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    dp_reps: int = 5,
) -> dict[str, Any]:
    """Execute all 594 R+Q ranking certification tasks, WC ablations and R-MILP."""
    require_assertions_enabled()
    env_meta = collect_and_verify_environment(candidate_dir, kit_dir)
    env_id = env_meta["environment_id"]

    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    import src as cand_src  # type: ignore[import-not-found]

    logger = RunLogger(results_dir / "runs_rq2.jsonl", results_dir / "runs_rq2.csv")
    diag_csv_path = results_dir / "rq2_diagnostics.csv"
    diag_rows: list[dict[str, Any]] = []
    if diag_csv_path.exists():
        with diag_csv_path.open("r", encoding="utf-8") as f:
            diag_rows = list(csv.DictReader(f))
    done_diag = {(r["task_id"], r["method"]) for r in diag_rows}

    rows, tensors = load_protocol_tasks(kit_dir, blocks=["R", "Q"])
    assert len(rows) == 594
    # Sort by primary key id, then shuffle deterministically with seed 660002 (channel 2 for RQ2)
    rows_sorted = sorted(rows, key=lambda r: r["id"])
    sched_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([660002, 2])))
    task_perm = sched_rng.permutation(len(rows_sorted))
    scheduled_rows = [rows_sorted[int(ix)] for ix in task_perm]

    # Pre-generate deterministic per-task method permutations so resumed runs preserve exact schedule
    method_schedules: dict[str, list[str]] = {}
    for row in scheduled_rows:
        ms = row["methods"].split("|")
        p_idx = sched_rng.permutation(len(ms))
        method_schedules[row["id"]] = [ms[int(ix)] for ix in p_idx]

    with threadpool_limits(limits=1):
        print("[RQ2] Running independent warmup instance (seed=660998)...", flush=True)
        _warmup_rq2(cand_src, kit_dir)

        for idx_task, row in enumerate(scheduled_rows, start=1):
            tid = row["id"]
            methods_rep1 = method_schedules[tid]
            dp_methods_order = [m for m in methods_rep1 if m != "R-MILP"]

            expected_rids = [f"RQ2_{tid}_GB_parent"]
            for m in methods_rep1:
                reps_m = 1 if m == "R-MILP" else dp_reps
                for rep_i in range(1, reps_m + 1):
                    expected_rids.append(f"RQ2_{tid}_{m}_r{rep_i}")
            if all(logger.has_run(rid) for rid in expected_rids) and all(
                (tid, m) in done_diag or (logger.get_run(f"RQ2_{tid}_{m}_r1") or {}).get("status") != "ok"
                for m in methods_rep1
            ):
                continue

            kw = parse_task_inputs(row, tensors)
            h, w, g, B, gc_target = kw["h"], kw["weights"], kw["g"], kw["budget"], kw["gc_star"]
            i_1based, k_1based = int(row["i"]), int(row["k"])
            i0, k0 = i_1based - 1, k_1based - 1

            # 1. Shared GB forward solve (5 reps -> median time_gb_ms)
            gb_times = []
            gb_res = None
            for _ in range(dp_reps):
                t0 = perf_counter()
                gb_res = cand_src.solve_grade_boundary_dp(h, w, g, B, gc_target)
                gb_times.append(1000.0 * (perf_counter() - t0))
            assert gb_res is not None and gb_res.target_met and gb_res.s_star > 0
            med_gb_ms = float(median(gb_times))

            rec_scores = cand_src.metrics_and_attribution.composite_scores_exact(gb_res.revised_matrix, w, g)
            rec_diff = rec_scores[i0] - rec_scores[k0]
            p_pair = len({b.weight_int for b in gb_res.boundaries if b.alternative in (i0, k0)})
            dec_gb = cand_src.decompose_plan_interactions(h, gb_res.plan, w, g)
            parent_rid = f"RQ2_{tid}_GB_parent"

            if not logger.has_run(parent_rid):
                logger.log({
                    "run_id": parent_rid,
                    "environment_id": env_id,
                    "task_id": tid,
                    "method": "GB",
                    "stage": "opt",
                    "scope": "single",
                    "parent_id": "",
                    "solution_set": "recommended",
                    "rep": 1,
                    "order": 0,
                    "status": "ok",
                    "target_status": "reachable",
                    "target_met": True,
                    "branch": "int64_dp" if gb_res.Lambda < 10**15 else "pyint_dp",
                    "budget": B,
                    "gc_target": gc_target,
                    "initial_gc": gb_res.initial_gc_exact,
                    "terminal_gc": gb_res.terminal_gc_exact,
                    "steps": gb_res.s_star,
                    "cost": gb_res.cost_exact,
                    "s_star": gb_res.s_star,
                    "best_gc": gb_res.terminal_gc_exact,
                    "M": gb_res.M,
                    "P": gb_res.P,
                    "Y_star": gb_res.Y_star,
                    "L": gb_res.L_required,
                    "tau": gb_res.tau,
                    "n_actions": len(gb_res.plan),
                    "n_experts": len({a.expert for a in gb_res.plan}),
                    "max_person_cost": _max_person_cost(gb_res.plan, g),
                    "real_gain": gb_res.gain_exact,
                    "independent_gain": dec_gb["standalone_gain_exact"],
                    "interaction_gain": dec_gb["interaction_gain_exact"],
                    "recommended_diff": rec_diff,
                    "checks_passed": True,
                    "time_wall_ms": med_gb_ms,
                    "time_total_ms": med_gb_ms,
                    "time_limit_s": 120,
                    "p_pair": p_pair,
                    "solver_calls": 1,
                    "plan_id": f"{tid}_GB",
                    "metric_scope": "positive",
                })

            # 2. Pre-profile diagnostics once per DP method (untimed, separate from rep 1..5)
            method_diag: dict[str, dict[str, Any]] = {}
            failed_methods: set[str] = set()
            exact_lowers: dict[str, Fraction] = {}

            # 3. Formal timed repetitions (rep 1 includes R-MILP; reps 2..5 cyclically shift DP order)
            for rep_i in range(1, dp_reps + 1):
                if rep_i == 1:
                    rep_order = methods_rep1
                else:
                    shift = (rep_i - 1) % len(dp_methods_order)
                    rolled = dp_methods_order[shift:] + dp_methods_order[:shift]
                    rep_order = [m for m in rolled if m not in failed_methods]

                for ord_idx, m in enumerate(rep_order, start=1):
                    rid = f"RQ2_{tid}_{m}_r{rep_i}"
                    if logger.has_run(rid):
                        prev_rec = logger.get_run(rid)
                        if prev_rec and prev_rec["status"] != "ok":
                            failed_methods.add(m)
                        elif prev_rec and prev_rec["lower"] != "":
                            exact_lowers[m] = Fraction(str(prev_rec["lower"]))
                        continue

                    gc.collect()
                    if m == "LD":
                        wide = (int(gb_res.s_star) * int(max(gb_res.a_weights))) >= 10**17
                        branch_ld = "pyint_loss_dp" if wide else "int64_loss_dp"

                        def _run_ld():
                            t0_ld = perf_counter()
                            g_obj = cand_src.ranking_certification_dp.build_backward_loss_graph(gb_res)
                            t1_ld = perf_counter()
                            c_obj = cand_src.ranking_certification_dp.certify_pair_backward_dp(
                                h, gb_res, i0, k0, recover_plan=True, graph=g_obj
                            )
                            t2_ld = perf_counter()
                            return c_obj, 1000.0 * (t1_ld - t0_ld), 1000.0 * (t2_ld - t1_ld)

                        try:
                            (cert, prep_ms, solve_ms), wall_ms = call_with_wall_timeout(180.0, _run_ld)
                            low_ex = cert.min_margin_exact
                            w_plan = cert.attaining_plan
                            w_mat = cert.attaining_matrix
                            del cert
                            ok_chk = _verify_cert_witness(cand_src, h, gb_res, gc_target, i0, k0, w_plan, w_mat, low_ex)
                            if not ok_chk:
                                raise RuntimeError(f"Witness verification failed on {tid} {m}")
                            exact_lowers[m] = low_ex
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "ok",
                                "target_status": "reachable",
                                "target_met": True,
                                "branch": branch_ld,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "terminal_gc": cand_src.metrics_and_attribution.global_consensus_exact(w_mat, w, g),
                                "steps": gb_res.s_star,
                                "cost": gb_res.cost_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "n_actions": len(w_plan),
                                "n_experts": len({a.expert for a in w_plan}),
                                "max_person_cost": _max_person_cost(w_plan, g),
                                "recommended_diff": rec_diff,
                                "lower": low_ex,
                                "zero_witness": True if low_ex == 0 else "",
                                "checks_passed": ok_chk,
                                "time_gb_ms": med_gb_ms,
                                "time_prep_ms": prep_ms,
                                "time_solve_ms": solve_ms,
                                "time_wall_ms": wall_ms,
                                "time_total_ms": med_gb_ms + wall_ms,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "plan_id": f"{tid}_{m}_witness",
                                "metric_scope": "positive",
                            }
                            del w_plan, w_mat
                        except TimeoutError as te:
                            failed_methods.add(m)
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "timeout",
                                "target_status": "reachable",
                                "branch": branch_ld,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "recommended_diff": rec_diff,
                                "time_gb_ms": med_gb_ms,
                                "time_wall_ms": 180000.0,
                                "time_total_ms": med_gb_ms + 180000.0,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "metric_scope": "positive",
                                "error_log": str(te) or "Timeout 180s exceeded",
                            }
                        except MemoryError as me:
                            failed_methods.add(m)
                            msg = str(me)
                            is_guard = ("Large loss table" in msg) or ("Large witness trace" in msg)
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "guard" if is_guard else "memory",
                                "target_status": "reachable",
                                "branch": "guard_limit" if is_guard else branch_ld,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "recommended_diff": rec_diff,
                                "time_gb_ms": med_gb_ms,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "metric_scope": "positive",
                                "error_log": msg,
                            }
                        gc.collect()
                        logger.log(rec_dict)

                    elif m in ("WC", "WC-U", "WC-D"):
                        if m == "WC":
                            d_lim, prune, br_name = 0, True, "sparse_pruned"
                        elif m == "WC-U":
                            d_lim, prune, br_name = 0, False, "sparse_unpruned"
                        else:
                            d_lim, prune, br_name = 250_000, False, "dense_p1"
                            # Confirm dense branch eligibility explicitly (Page 5)
                            assert len(set(gb_res.a_weights)) == 1
                            h0_bnd = min(gb_res.s_star, 4 * gb_res.q * gb_res.n)
                            assert (gb_res.s_star + 1) * (2 * h0_bnd + 1) <= 250_000

                        try:
                            cert, wall_ms = call_with_wall_timeout(
                                180.0,
                                cand_src.ranking_certification_dp.certify_pair_weight_class_dp,
                                h,
                                gb_res,
                                i0,
                                k0,
                                recover_plan=True,
                                dense_state_limit=d_lim,
                                allow_suffix_pruning=prune,
                            )
                            low_ex = cert.min_margin_exact
                            w_plan = cert.attaining_plan
                            w_mat = cert.attaining_matrix
                            del cert
                            ok_chk = _verify_cert_witness(cand_src, h, gb_res, gc_target, i0, k0, w_plan, w_mat, low_ex)
                            if not ok_chk:
                                raise RuntimeError(f"Witness verification failed on {tid} {m}")
                            exact_lowers[m] = low_ex
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "ok",
                                "target_status": "reachable",
                                "target_met": True,
                                "branch": br_name,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "terminal_gc": cand_src.metrics_and_attribution.global_consensus_exact(w_mat, w, g),
                                "steps": gb_res.s_star,
                                "cost": gb_res.cost_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "n_actions": len(w_plan),
                                "n_experts": len({a.expert for a in w_plan}),
                                "max_person_cost": _max_person_cost(w_plan, g),
                                "recommended_diff": rec_diff,
                                "lower": low_ex,
                                "zero_witness": True if low_ex == 0 else "",
                                "checks_passed": ok_chk,
                                "time_gb_ms": med_gb_ms,
                                "time_wall_ms": wall_ms,
                                "time_total_ms": med_gb_ms + wall_ms,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "plan_id": f"{tid}_{m}_witness",
                                "metric_scope": "positive",
                            }
                            del w_plan, w_mat
                        except TimeoutError as te:
                            failed_methods.add(m)
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "timeout",
                                "target_status": "reachable",
                                "branch": br_name,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "recommended_diff": rec_diff,
                                "time_gb_ms": med_gb_ms,
                                "time_wall_ms": 180000.0,
                                "time_total_ms": med_gb_ms + 180000.0,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "metric_scope": "positive",
                                "error_log": str(te) or "Timeout 180s exceeded",
                            }
                        except MemoryError as me:
                            failed_methods.add(m)
                            rec_dict = {
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": rep_i,
                                "order": ord_idx,
                                "status": "memory",
                                "target_status": "reachable",
                                "branch": br_name,
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "recommended_diff": rec_diff,
                                "time_gb_ms": med_gb_ms,
                                "time_limit_s": 180,
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "metric_scope": "positive",
                                "error_log": str(me),
                            }
                        gc.collect()
                        logger.log(rec_dict)

                    elif m == "R-MILP":
                        # Pure single timed run without tracemalloc overhead; never retry on timeout/failure
                        rm_timed = run_r_milp_timed(
                            cand_src, h, w, gb_res.s_star, gc_target, g, [(i0, k0)], 180.0
                        )
                        pr = rm_timed["pairs"][0]
                        if pr["status"] == "ok":
                            low_ex = pr["lower_exact"]
                            w_plan = pr["witness_plan"]
                            w_mat = pr["witness_matrix"]
                            ok_chk = _verify_cert_witness(cand_src, h, gb_res, gc_target, i0, k0, w_plan, w_mat, low_ex)
                            if not ok_chk:
                                raise RuntimeError(f"R-MILP witness check failed on {tid}")
                            exact_lowers[m] = low_ex
                            logger.log({
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": 1,
                                "order": ord_idx,
                                "status": "ok",
                                "target_status": "reachable",
                                "target_met": True,
                                "branch": "single_dir_milp",
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "terminal_gc": cand_src.metrics_and_attribution.global_consensus_exact(w_mat, w, g),
                                "steps": gb_res.s_star,
                                "cost": gb_res.cost_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "n_actions": len(w_plan),
                                "n_experts": len({a.expert for a in w_plan}),
                                "max_person_cost": _max_person_cost(w_plan, g),
                                "recommended_diff": rec_diff,
                                "lower": low_ex,
                                "zero_witness": True if low_ex == 0 else "",
                                "checks_passed": ok_chk,
                                "time_gb_ms": med_gb_ms,
                                "time_prep_ms": rm_timed["prep_ms"],
                                "time_solve_ms": pr["solve_ms"],
                                "time_recover_ms": pr["recover_ms"],
                                "time_wall_ms": rm_timed["total_wall_ms"],
                                "time_total_ms": med_gb_ms + rm_timed["total_wall_ms"],
                                "time_limit_s": 180,
                                "states": rm_timed["states"],
                                "arcs": rm_timed["arcs"],
                                "allocated_cells": rm_timed["allocated_cells"],
                                "milp_status": pr["milp_status"],
                                "milp_gap": pr["milp_gap"],
                                "milp_bound": pr["milp_bound"],
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "plan_id": f"{tid}_RMILP_witness",
                                "metric_scope": "positive",
                            })
                        else:
                            failed_methods.add(m)
                            logger.log({
                                "run_id": rid,
                                "environment_id": env_id,
                                "task_id": tid,
                                "method": m,
                                "stage": "cert",
                                "scope": "single",
                                "parent_id": parent_rid,
                                "solution_set": "full",
                                "i": i_1based,
                                "k": k_1based,
                                "rep": 1,
                                "order": ord_idx,
                                "status": pr["status"],
                                "target_status": "reachable",
                                "branch": "single_dir_milp",
                                "budget": B,
                                "gc_target": gc_target,
                                "initial_gc": gb_res.initial_gc_exact,
                                "s_star": gb_res.s_star,
                                "best_gc": gb_res.terminal_gc_exact,
                                "M": gb_res.M,
                                "P": gb_res.P,
                                "Y_star": gb_res.Y_star,
                                "L": gb_res.L_required,
                                "tau": gb_res.tau,
                                "recommended_diff": rec_diff,
                                "time_gb_ms": med_gb_ms,
                                "time_prep_ms": rm_timed["prep_ms"],
                                "time_solve_ms": pr["solve_ms"],
                                "time_wall_ms": rm_timed["total_wall_ms"],
                                "time_total_ms": med_gb_ms + rm_timed["total_wall_ms"],
                                "time_limit_s": 180,
                                "states": rm_timed["states"],
                                "arcs": rm_timed["arcs"],
                                "allocated_cells": rm_timed["allocated_cells"],
                                "milp_status": pr["milp_status"],
                                "milp_gap": pr["milp_gap"],
                                "milp_bound": pr["milp_bound"],
                                "p_pair": p_pair,
                                "solver_calls": 1,
                                "metric_scope": "positive",
                                "error_log": pr["error_log"],
                            })

            # Theorem consistency assertion across all completed methods on this task
            if len(set(exact_lowers.values())) > 1:
                raise RuntimeError(f"THEOREM INCONSISTENCY on {tid}: {exact_lowers}")

            # 4. Separate untimed diagnostic pass for states, arcs, theoretical bounds & peak memory
            for m in methods_rep1:
                if m in failed_methods or (tid, m) in done_diag:
                    continue
                if m == "LD":
                    d_info = profile_ld_cert(cand_src, h, gb_res, i0, k0)
                elif m == "WC":
                    d_info = profile_wc_cert(cand_src, h, gb_res, i0, k0, 0, True)
                elif m == "WC-U":
                    d_info = profile_wc_cert(cand_src, h, gb_res, i0, k0, 0, False)
                elif m == "WC-D":
                    d_info = profile_wc_cert(cand_src, h, gb_res, i0, k0, 250_000, False)
                else:
                    rm_diag, rm_peak_mib, rm_delta_mib = measure_peak_mib(
                        run_r_milp_timed, cand_src, h, w, gb_res.s_star, gc_target, g, [(i0, k0)], 180.0
                    )
                    pr_d = rm_diag["pairs"][0]
                    d_info = {
                        "states": rm_diag["states"],
                        "arcs": rm_diag["arcs"],
                        "allocated_cells": rm_diag["allocated_cells"],
                        "theoretical_layer_cells": rm_diag["allocated_cells"],
                        "peak_rss_mib": rm_peak_mib,
                        "rss_delta_mib": rm_delta_mib,
                        "time_prep_ms": rm_diag["prep_ms"],
                        "time_solve_ms": pr_d["solve_ms"],
                        "time_recover_ms": pr_d["recover_ms"],
                    }

                diag_entry = {
                    "task_id": tid,
                    "block": row["block"],
                    "seed": row["seed"],
                    "profile": row["profile"],
                    "variant": row["variant"],
                    "slack_level": row["slack_level"],
                    "q": gb_res.q,
                    "p": len(set(gb_res.a_weights)),
                    "p_pair": p_pair,
                    "W": gb_res.W,
                    "a_max": max(gb_res.a_weights),
                    "weight_bit_length": gb_res.W.bit_length(),
                    "s_star": gb_res.s_star,
                    "M": gb_res.M,
                    "tau": gb_res.tau,
                    "method": m,
                    "states": d_info["states"],
                    "arcs": d_info["arcs"],
                    "allocated_cells": d_info["allocated_cells"],
                    "theoretical_layer_cells": d_info["theoretical_layer_cells"],
                    "peak_rss_mib": d_info["peak_rss_mib"],
                    "rss_delta_mib": d_info["rss_delta_mib"],
                    "diag_prep_ms": round(d_info["time_prep_ms"], 4),
                    "diag_solve_ms": round(d_info["time_solve_ms"], 4),
                    "diag_recover_ms": round(d_info["time_recover_ms"], 4),
                }
                diag_rows.append(diag_entry)
                done_diag.add((tid, m))

                # Update rep=1 record with structural state/arc/memory metrics
                r1_id = f"RQ2_{tid}_{m}_r1"
                r1_rec = logger.get_run(r1_id)
                if r1_rec is not None and r1_rec["status"] == "ok":
                    updated = dict(r1_rec)
                    updated.update(
                        states=d_info["states"],
                        arcs=d_info["arcs"],
                        allocated_cells=d_info["allocated_cells"],
                        peak_rss_mib=d_info["peak_rss_mib"],
                    )
                    if m in ("WC", "WC-U", "WC-D"):
                        updated.update(
                            time_prep_ms=d_info["time_prep_ms"],
                            time_solve_ms=d_info["time_solve_ms"],
                            time_recover_ms=d_info["time_recover_ms"],
                        )
                    logger.log(updated)

            if idx_task % 50 == 0 or idx_task == len(scheduled_rows):
                print(f"[RQ2] Completed {idx_task}/{len(scheduled_rows)} certification tasks...", flush=True)

    if diag_rows:
        with diag_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
            writer.writeheader()
            writer.writerows(diag_rows)
    csv_out = logger.export_csv()
    print(f"[RQ2 DONE] Exported {len(logger.records)} records to {csv_out}", flush=True)
    return {"total_records": len(logger.records), "diagnostics_rows": len(diag_rows)}
