"""Step 4a RQ4 Driver (Section 6.5): Interaction Effects, Matched-Budget Diagnostics & External Baselines.

Executes all 150 synthetic tasks of block D (D000..D149; pure synthetic, zero empirical case dependency):
1. Reads block D from protocol/benchmark.csv and inputs/matrices.npz. GB determines eligibility.
2. Panel 1 (Main Single-Round Comparison, stage = 'policy', B = 60, GC* = 97/100):
   - Runs all 9 single-round methods in randomized per-task order (PCG64([660002, 4])):
     Internal ablations: GB (Strategy D), A (Static greedy), B (Dynamic greedy), C (Additive MCKP)
     Appendix B.4 adaptations: CSS, MCC, Zhang, Guo, Dong
   - Logs 150 x 9 = 1,350 strict 61-column records.
3. Panel 2 (Matched-Cost-Cap Diagnostic, stage = 'matched_budget', dynamically triggered when live GB
   has target_met and s* > 0 -> 101 positive-cost reachable tasks):
   - Sets common budget cap to C* = s*/(2g) of live GB and disables early target stopping.
   - Runs GB (Strategy D), A, B, and C in randomized per-task order.
   - Logs 101 x 4 = 404 strict 61-column records.
4. Serializes all 1,754 executed plans (edits, exact costs, exact GC, standalone/interaction/proxy gains,
   and composite scores) into results/witnesses_rq4/{tid}.json (150 files) for independent disk replay.
"""
from __future__ import annotations

from . import env_guard as _env_guard  # noqa: F401 (enforce 1 thread before numpy/scipy)

from fractions import Fraction
import gc
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .diagnostics import call_with_wall_timeout
from .env_guard import (
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_KIT_DIR,
    DEFAULT_RESULTS_DIR,
    collect_and_verify_environment,
    require_assertions_enabled,
)
from .rq4_policies import PolicyRunResult, dispatch_rq4_policy
from .solution_checks import _check_partial_moves_le_1
from .schema_io import RunLogger, fmt_val, load_protocol_tasks, parse_task_inputs

POLICY_METHODS: tuple[str, ...] = ("GB", "A", "B", "C", "CSS", "MCC", "Zhang", "Guo", "Dong")
MATCHED_METHODS: tuple[str, ...] = ("GB", "A", "B", "C")


def _warmup_rq4(cand_src: Any, kit_dir: Path) -> None:
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from make_design import sample  # type: ignore[import-not-found]

    h_w = sample(660995, 25, 4, 6, 1).astype(int)
    w_w = [16, 17, 19, 21, 23, 24]
    b_w = Fraction(60, 1)
    t_w = Fraction(97, 100)
    res_gb = dispatch_rq4_policy(cand_src, "GB", h_w, w_w, 3, b_w, t_w, stage="policy")
    for m in POLICY_METHODS:
        if m != "GB":
            dispatch_rq4_policy(cand_src, m, h_w, w_w, 3, b_w, t_w, stage="policy")
    if res_gb.target_met and res_gb.steps > 0:
        for m in MATCHED_METHODS:
            dispatch_rq4_policy(cand_src, m, h_w, w_w, 3, res_gb.cost_exact, t_w, stage="matched_budget")
    gc.collect()


def _serialize_policy_plan(
    cand_src: Any,
    tid: str,
    key_tag: str,
    res: PolicyRunResult,
    w_int: list[int],
    g: int,
) -> dict[str, Any]:
    sc = cand_src.metrics_and_attribution.composite_scores_exact(res.revised_matrix, w_int, g)
    return {
        "plan_id": f"{tid}_{key_tag}",
        "method": res.method,
        "stage": res.stage,
        "branch": res.branch,
        "steps": res.steps,
        "cost_exact": fmt_val(res.cost_exact),
        "initial_gc_exact": fmt_val(res.initial_gc_exact),
        "terminal_gc_exact": fmt_val(res.terminal_gc_exact),
        "target_met": int(res.target_met),
        "real_gain_exact": fmt_val(res.real_gain_exact),
        "independent_gain_exact": fmt_val(res.independent_gain_exact),
        "interaction_gain_exact": fmt_val(res.interaction_gain_exact),
        "proxy_gain_exact": fmt_val(res.proxy_gain_exact) if res.proxy_gain_exact is not None else "",
        "proxy_target_met": fmt_val(res.proxy_target_met) if res.proxy_target_met is not None else "",
        "n_actions": res.n_actions,
        "n_experts": res.n_experts,
        "max_person_cost_exact": fmt_val(res.max_person_cost_exact),
        "scores_exact": [fmt_val(s) for s in sc],
        "edits": [
            [
                int(a.expert),
                int(a.alternative),
                int(a.attribute),
                int(a.old_l),
                int(a.old_r),
                int(a.new_l),
                int(a.new_r),
            ]
            for a in res.plan
        ],
    }


def run_rq4_experiments(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    time_limit_s: float = 120.0,
) -> dict[str, Any]:
    """Execute all 150 D-block main policy comparisons (9 methods) and 101 matched-budget comparisons (4 methods)."""
    require_assertions_enabled()
    env_meta = collect_and_verify_environment(candidate_dir, kit_dir)
    env_id = env_meta["environment_id"]

    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    import src as cand_src  # type: ignore[import-not-found]

    witness_dir = results_dir / "witnesses_rq4"
    witness_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(results_dir / "runs_rq4.jsonl", results_dir / "runs_rq4.csv")

    rows, tensors = load_protocol_tasks(kit_dir, blocks=["D"])
    assert len(rows) == 150, f"Expected 150 D-block tasks, got {len(rows)}"

    rows_sorted = sorted(rows, key=lambda r: r["id"])
    sched_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([660002, 4])))
    perm = sched_rng.permutation(len(rows_sorted))
    scheduled_rows = [rows_sorted[int(ix)] for ix in perm]

    policy_schedules: dict[str, list[str]] = {}
    matched_schedules: dict[str, list[str]] = {}
    for row in scheduled_rows:
        row_methods = [m for m in row["methods"].split("|") if m != "WC"]
        assert set(row_methods) == set(POLICY_METHODS), f"Unexpected methods on {row['id']}: {row_methods}"
        p1 = sched_rng.permutation(len(POLICY_METHODS))
        policy_schedules[row["id"]] = [POLICY_METHODS[int(ix)] for ix in p1]
        p2 = sched_rng.permutation(len(MATCHED_METHODS))
        matched_schedules[row["id"]] = [MATCHED_METHODS[int(ix)] for ix in p2]

    with threadpool_limits(limits=1):
        print("[RQ4] Running independent warmup instance (seed=660995) across all 9 methods...", flush=True)
        _warmup_rq4(cand_src, kit_dir)

        for idx_task, row in enumerate(scheduled_rows, start=1):
            tid = row["id"]
            kw = parse_task_inputs(row, tensors)
            h, w, g, B, gc_target = kw["h"], kw["weights"], kw["g"], kw["budget"], kw["gc_star"]
            a_int, _, _ = cand_src.data_loader.normalize_rational_weights(w)

            # ---------------------------------------------------------------
            # Panel 1: Main Single-Round Policy & External Baseline Comparison
            # ---------------------------------------------------------------
            pol_order_list = policy_schedules[tid]
            pol_results: dict[str, PolicyRunResult | None] = {}
            pol_status: dict[str, str] = {}
            pol_err: dict[str, str] = {}
            pol_ord_map: dict[str, int] = {}

            for ord_i, m in enumerate(pol_order_list, start=1):
                pol_ord_map[m] = ord_i
                gc.collect()
                try:
                    res_m, dt_ms = call_with_wall_timeout(
                        time_limit_s,
                        dispatch_rq4_policy,
                        cand_src,
                        m,
                        h,
                        w,
                        g,
                        B,
                        gc_target,
                        "policy",
                    )
                    res_m.time_wall_ms = dt_ms
                    pol_results[m] = res_m
                    pol_status[m] = "ok"
                    pol_err[m] = ""
                except TimeoutError as exc:
                    pol_results[m] = None
                    pol_status[m] = "timeout"
                    pol_err[m] = str(exc)
                except MemoryError as exc:
                    pol_results[m] = None
                    pol_status[m] = "memory"
                    pol_err[m] = str(exc)

            res_gb = pol_results["GB"]
            assert res_gb is not None and pol_status["GB"] == "ok", f"Exact GB failed on {tid}: {pol_err['GB']}"
            assert _check_partial_moves_le_1(h, res_gb.revised_matrix), f"Corollary 1 check failed on GB {tid}"

            if res_gb.target_met and res_gb.steps == 0:
                t_status = "initial_met"
                m_scope = "initial_met"
                s_star_ref: int | None = 0
            elif res_gb.target_met and res_gb.steps > 0:
                t_status = "reachable"
                m_scope = "positive"
                s_star_ref = res_gb.steps
            else:
                t_status = "unreachable"
                m_scope = "unreachable"
                s_star_ref = None

            # Verify live exact dominance of GB over all other 8 methods
            for m in POLICY_METHODS:
                rm = pol_results[m]
                if rm is None:
                    continue
                if rm.target_met:
                    assert res_gb.target_met and rm.steps >= res_gb.steps, (
                        f"Optimality violation on {tid}: {m} compliant in {rm.steps} < GB {res_gb.steps}"
                    )
                if not res_gb.target_met:
                    assert (not rm.target_met) and (rm.terminal_gc_exact <= res_gb.terminal_gc_exact), (
                        f"Unreachable max-gain violation on {tid}: {m} GC {rm.terminal_gc_exact} > GB {res_gb.terminal_gc_exact}"
                    )

            plans_bundle: dict[str, dict[str, Any]] = {}
            batch_records: list[dict[str, Any]] = []
            w_rel = f"witnesses_rq4/{tid}.json"
            rid_gb_pol = f"RQ4_{tid}_policy_GB_r1"

            # Log in deterministic canonical method order while recording actual execution `order`
            for m in POLICY_METHODS:
                rid = f"RQ4_{tid}_policy_{m}_r1"
                rm = pol_results[m]
                st = pol_status[m]
                parent_id = "" if m == "GB" else rid_gb_pol
                if st == "ok" and rm is not None:
                    k_tag = f"policy_{m}"
                    plans_bundle[k_tag] = _serialize_policy_plan(cand_src, tid, k_tag, rm, a_int, g)
                    batch_records.append({
                        "run_id": rid,
                        "environment_id": env_id,
                        "task_id": tid,
                        "method": m,
                        "stage": "policy",
                        "scope": "single",
                        "parent_id": parent_id,
                        "solution_set": "recommended",
                        "rep": 1,
                        "order": pol_ord_map[m],
                        "status": "ok",
                        "target_status": t_status,
                        "target_met": rm.target_met,
                        "branch": rm.branch,
                        "budget": B,
                        "gc_target": gc_target,
                        "initial_gc": rm.initial_gc_exact,
                        "terminal_gc": rm.terminal_gc_exact,
                        "steps": rm.steps,
                        "cost": rm.cost_exact,
                        "s_star": s_star_ref,
                        "best_gc": res_gb.terminal_gc_exact,
                        "n_actions": rm.n_actions,
                        "n_experts": rm.n_experts,
                        "max_person_cost": rm.max_person_cost_exact,
                        "proxy_gain": rm.proxy_gain_exact,
                        "real_gain": rm.real_gain_exact,
                        "independent_gain": rm.independent_gain_exact,
                        "interaction_gain": rm.interaction_gain_exact,
                        "witness_path": f"{w_rel}#{k_tag}",
                        "checks_passed": True,
                        "time_prep_ms": rm.time_prep_ms,
                        "time_solve_ms": rm.time_solve_ms,
                        "time_recover_ms": rm.time_recover_ms,
                        "time_wall_ms": rm.time_wall_ms,
                        "time_total_ms": rm.time_wall_ms,
                        "time_limit_s": int(time_limit_s),
                        "states": rm.states,
                        "arcs": rm.arcs,
                        "allocated_cells": rm.allocated_cells,
                        "solver_calls": rm.solver_calls,
                        "plan_id": f"{tid}_{k_tag}",
                        "metric_scope": m_scope,
                        "error_log": "",
                    })
                else:
                    batch_records.append({
                        "run_id": rid,
                        "environment_id": env_id,
                        "task_id": tid,
                        "method": m,
                        "stage": "policy",
                        "scope": "single",
                        "parent_id": parent_id,
                        "solution_set": "recommended",
                        "rep": 1,
                        "order": pol_ord_map[m],
                        "status": st,
                        "target_status": t_status,
                        "budget": B,
                        "gc_target": gc_target,
                        "initial_gc": res_gb.initial_gc_exact,
                        "s_star": s_star_ref,
                        "best_gc": res_gb.terminal_gc_exact,
                        "checks_passed": False,
                        "time_wall_ms": time_limit_s * 1000.0 if st == "timeout" else 0.0,
                        "time_total_ms": time_limit_s * 1000.0 if st == "timeout" else 0.0,
                        "time_limit_s": int(time_limit_s),
                        "solver_calls": 1,
                        "metric_scope": m_scope,
                        "error_log": pol_err[m],
                    })

            # ---------------------------------------------------------------
            # Panel 2: Matched-Cost-Cap Diagnostic (101 positive tasks, A..D)
            # ---------------------------------------------------------------
            if t_status == "reachable" and s_star_ref is not None and s_star_ref > 0:
                cap_b = res_gb.cost_exact
                mb_order_list = matched_schedules[tid]
                mb_results: dict[str, PolicyRunResult | None] = {}
                mb_status: dict[str, str] = {}
                mb_err: dict[str, str] = {}
                mb_ord_map: dict[str, int] = {}

                for ord_i, m in enumerate(mb_order_list, start=1):
                    mb_ord_map[m] = ord_i
                    gc.collect()
                    try:
                        res_mb, dt_ms = call_with_wall_timeout(
                            time_limit_s,
                            dispatch_rq4_policy,
                            cand_src,
                            m,
                            h,
                            w,
                            g,
                            cap_b,
                            gc_target,
                            "matched_budget",
                        )
                        res_mb.time_wall_ms = dt_ms
                        mb_results[m] = res_mb
                        mb_status[m] = "ok"
                        mb_err[m] = ""
                    except TimeoutError as exc:
                        mb_results[m] = None
                        mb_status[m] = "timeout"
                        mb_err[m] = str(exc)

                res_gb_mb = mb_results["GB"]
                assert res_gb_mb is not None and mb_status["GB"] == "ok"
                assert res_gb_mb.steps == s_star_ref
                assert res_gb_mb.terminal_gc_exact == res_gb.terminal_gc_exact

                for m in MATCHED_METHODS:
                    rm = mb_results[m]
                    st = mb_status[m]
                    rid_mb = f"RQ4_{tid}_matched_{m}_r1"
                    if st == "ok" and rm is not None:
                        assert rm.steps <= s_star_ref
                        assert rm.terminal_gc_exact <= res_gb_mb.terminal_gc_exact, (
                            f"Matched-budget max-gain violation on {tid}: {m} GC {rm.terminal_gc_exact} > GB {res_gb_mb.terminal_gc_exact}"
                        )
                        k_tag = f"matched_{m}"
                        plans_bundle[k_tag] = _serialize_policy_plan(cand_src, tid, k_tag, rm, a_int, g)
                        batch_records.append({
                            "run_id": rid_mb,
                            "environment_id": env_id,
                            "task_id": tid,
                            "method": m,
                            "stage": "matched_budget",
                            "scope": "single",
                            "parent_id": rid_gb_pol,
                            "solution_set": "recommended",
                            "rep": 1,
                            "order": mb_ord_map[m],
                            "status": "ok",
                            "target_status": "reachable",
                            "target_met": rm.target_met,
                            "branch": rm.branch,
                            "budget": cap_b,
                            "gc_target": gc_target,
                            "initial_gc": rm.initial_gc_exact,
                            "terminal_gc": rm.terminal_gc_exact,
                            "steps": rm.steps,
                            "cost": rm.cost_exact,
                            "s_star": s_star_ref,
                            "best_gc": res_gb_mb.terminal_gc_exact,
                            "n_actions": rm.n_actions,
                            "n_experts": rm.n_experts,
                            "max_person_cost": rm.max_person_cost_exact,
                            "proxy_gain": rm.proxy_gain_exact,
                            "real_gain": rm.real_gain_exact,
                            "independent_gain": rm.independent_gain_exact,
                            "interaction_gain": rm.interaction_gain_exact,
                            "witness_path": f"{w_rel}#{k_tag}",
                            "checks_passed": True,
                            "time_prep_ms": rm.time_prep_ms,
                            "time_solve_ms": rm.time_solve_ms,
                            "time_recover_ms": rm.time_recover_ms,
                            "time_wall_ms": rm.time_wall_ms,
                            "time_total_ms": rm.time_wall_ms,
                            "time_limit_s": int(time_limit_s),
                            "states": rm.states,
                            "arcs": rm.arcs,
                            "allocated_cells": rm.allocated_cells,
                            "solver_calls": rm.solver_calls,
                            "plan_id": f"{tid}_{k_tag}",
                            "metric_scope": "positive",
                            "error_log": "",
                        })
                    else:
                        batch_records.append({
                            "run_id": rid_mb,
                            "environment_id": env_id,
                            "task_id": tid,
                            "method": m,
                            "stage": "matched_budget",
                            "scope": "single",
                            "parent_id": rid_gb_pol,
                            "solution_set": "recommended",
                            "rep": 1,
                            "order": mb_ord_map[m],
                            "status": st,
                            "target_status": "reachable",
                            "budget": cap_b,
                            "gc_target": gc_target,
                            "initial_gc": res_gb.initial_gc_exact,
                            "s_star": s_star_ref,
                            "best_gc": res_gb.terminal_gc_exact,
                            "checks_passed": False,
                            "time_wall_ms": time_limit_s * 1000.0 if st == "timeout" else 0.0,
                            "time_total_ms": time_limit_s * 1000.0 if st == "timeout" else 0.0,
                            "time_limit_s": int(time_limit_s),
                            "solver_calls": 1,
                            "metric_scope": "positive",
                            "error_log": mb_err[m],
                        })

            doc = {
                "task_id": tid,
                "block": "D",
                "seed": int(row["seed"]),
                "profile": int(row["profile"]),
                "target_status": t_status,
                "s_star": s_star_ref if s_star_ref is not None else "",
                "plans": plans_bundle,
            }
            (witness_dir / f"{tid}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.log_many(batch_records)

            if idx_task % 25 == 0 or idx_task == len(scheduled_rows):
                print(
                    f"[RQ4] {idx_task}/{len(scheduled_rows)} D-tasks completed "
                    f"(last: {tid}, {t_status}, plans_saved={len(plans_bundle)}).",
                    flush=True,
                )

    csv_out = logger.export_csv()
    print(f"[RQ4] Exported {len(logger.records)} records to {csv_out}.", flush=True)
    return {"total_logged_records": len(logger.records), "csv_path": str(csv_out)}
