"""Step 3a RQ3 Driver (Section 6.4): Ranking Stability Across Minimum-Cost Plans (Pure Synthetic).

Executes all 350 synthetic tasks across blocks D (150 general), N (150 close_X1_X2), and
H (50 dispersed wide-budget B=200), strictly isolated from empirical case directories:
1. Reads ONLY protocol/benchmark.csv and inputs/matrices.npz (never peeks at eligibility_DNH.csv
   to decide whether to certify; target_status is determined dynamically by GB).
2. Tier 1 (Single Recommendation T*):
   - Runs GB under original (B, GC_target) with 120s wall-clock cap.
   - Verifies exact replay, cost, GC, 2-additive interaction identity, and Corollary 1 (<= 1 partial group).
3. Tier 2 (Maximum-Gain Subset X+, for all positive tasks with target_met and s* > 0):
   - Re-runs GB with exact Fraction target gc_plus = gb_full.terminal_gc_exact (never rounded),
     verifying s*_plus == s*_full and tau_plus == 0.
   - Certifies all 12 ordered pairs (i, k) via Proposition 5 WC (dense_state_limit=0,
     allow_suffix_pruning=True, recover_plan=True, 180s per-pair cap), replaying all 12 witnesses.
4. Tier 3 (Full Minimum-Cost Set X*, for all positive tasks):
   - Certifies all 12 ordered pairs (i, k) under original threshold via WC (dense_state_limit=0,
     allow_suffix_pruning=True, recover_plan=True, 180s per-pair cap), replaying all 12 witnesses.
5. Exact Discrete Zero-Difference Tie Verification (zero_witness):
   - Inspects complete reachable class-displacement vectors in Proposition 5 for each unordered pair
     {i, k} across both X+ and X*, recovering and replay-verifying an explicit zero-difference
     witness plan (Q_i == Q_k) whenever 0 is discretely attainable, and proving non-attainability
     when discrete scores jump across 0 (validated first on both_orders_with_tie / both_orders_no_tie).
"""
from __future__ import annotations

from . import env_guard as _env_guard  # noqa: F401 (enforce 1 thread before numpy/scipy)

import csv
from fractions import Fraction
import gc
from itertools import combinations, permutations
import json
from math import prod
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from .diagnostics import call_with_wall_timeout, profile_gb_opt
from .env_guard import (
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_KIT_DIR,
    DEFAULT_RESULTS_DIR,
    collect_and_verify_environment,
    require_assertions_enabled,
)
from .solution_checks import _max_person_cost, _verify_opt_solution
from .schema_io import RunLogger, fmt_val, load_protocol_tasks, parse_task_inputs


def _verify_cert_witness_strict(
    cand_src: Any,
    h: np.ndarray,
    gb_res: Any,
    gc_req: Fraction,
    i0: int,
    k0: int,
    plan: list,
    mat: np.ndarray,
    expected_diff: Fraction,
) -> bool:
    """Replay and verify a certification or zero-tie witness plan in X* / X+."""
    apply_plan = cand_src.apply_plan
    plan_cost_exact = cand_src.metrics_and_attribution.plan_cost_exact
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    composite_scores_exact = cand_src.metrics_and_attribution.composite_scores_exact

    replayed = apply_plan(h, plan, gb_res.g)
    if not np.array_equal(replayed, mat):
        return False
    # Check valid HFLTS bounds & single-step neighborhood & unanimous cell preservation
    if np.any(replayed[..., 0] < 0) or np.any(replayed[..., 1] > gb_res.g):
        return False
    if np.any(replayed[..., 0] > replayed[..., 1]):
        return False
    if int(np.max(np.abs(replayed - h))) > 1:
        return False
    unanimous_mask = np.all(h == h[:1], axis=(0, 3))
    if np.any(unanimous_mask) and not np.array_equal(replayed[:, unanimous_mask], h[:, unanimous_mask]):
        return False
    if plan_cost_exact(plan, gb_res.g) != gb_res.cost_exact:
        return False
    if int(np.abs(replayed - h).sum()) != gb_res.s_star:
        return False
    if global_consensus_exact(replayed, gb_res.a_weights, gb_res.g) < gc_req:
        return False
    scores = composite_scores_exact(replayed, gb_res.a_weights, gb_res.g)
    return (scores[i0] - scores[k0]) == expected_diff


def inspect_unordered_pair_wc(
    cand_src: Any,
    h: np.ndarray,
    gb_res: Any,
    gc_req: Fraction,
    i0: int,
    k0: int,
    cert_ik: Any | None,
    cert_ki: Any | None,
) -> dict[str, Any]:
    """Untimed Proposition 5 sparse-pruned structural & exact zero-difference witness pass for {i0, k0} (i0 < k0).

    Returns:
      - states, arcs, allocated_cells (identical for (i0, k0) and (k0, i0) by sign symmetry)
      - p_pair (distinct weight classes among nontrivial boundaries of i0 and k0)
      - zero_attainable: bool (True iff an explicit plan T in the solution set satisfies Q[i0] == Q[k0])
      - zero_z, zero_plan, zero_matrix (explicit replay-verified zero-difference witness when zero_attainable is True)
    """
    assert 0 <= i0 < k0 < gb_res.m
    composite_scores_exact = cand_src.metrics_and_attribution.composite_scores_exact
    recover = cand_src.grade_boundary_dp.recover_plan_from_boundary_choices

    init_scores = composite_scores_exact(h, gb_res.a_weights, gb_res.g)
    rec_scores = composite_scores_exact(gb_res.revised_matrix, gb_res.a_weights, gb_res.g)
    init_diff = init_scores[i0] - init_scores[k0]
    rec_diff = rec_scores[i0] - rec_scores[k0]

    p_pair = len({b.weight_int for b in gb_res.boundaries if b.alternative in (i0, k0)})
    s_star = gb_res.s_star
    M = gb_res.M
    L = gb_res.L_required
    denom = 2 * gb_res.g * gb_res.q * gb_res.W
    init_scaled = int(init_diff * denom)
    assert Fraction(init_scaled, denom) == init_diff

    if s_star == 0 or M == 0:
        is_zero = (init_diff == 0)
        return {
            "states": 1,
            "arcs": 0,
            "allocated_cells": 1,
            "p_pair": p_pair,
            "zero_attainable": is_zero,
            "zero_z": [] if is_zero else None,
            "zero_plan": [] if is_zero else None,
            "zero_matrix": h.copy() if is_zero else None,
        }

    alphas = sorted(set(gb_res.a_weights))
    p = len(alphas)
    class_of_attr = [alphas.index(aj) for aj in gb_res.a_weights]
    n_u = [sum(1 for u in class_of_attr if u == cls_idx) for cls_idx in range(p)]
    H_u = [min(s_star, 4 * gb_res.q * nu) for nu in n_u]
    widths = [2 * hu + 1 for hu in H_u]
    theoretical_layer_ub = (s_star + 1) * prod(widths)

    neg_inf = -(10**18)
    wide_u = gb_res.Lambda >= 10**15
    U = np.full((M + 1, s_star + 1), neg_inf, dtype=object if wide_u else np.int64)
    U[M, 0] = 0
    for idx in range(M - 1, -1, -1):
        bnd = gb_res.boundaries[idx]
        nxt, cur = U[idx + 1], U[idx]
        for z in bnd.choices:
            step = abs(z)
            if step > s_star:
                continue
            sub = nxt[: s_star + 1 - step]
            valid = sub > (neg_inf // 2)
            if np.any(valid):
                np.maximum(cur[step:], np.where(valid, sub + bnd.y_values[z], neg_inf), out=cur[step:])

    zero_h = (0,) * p
    layer: dict[tuple[int, tuple[int, ...]], int] = {(0, zero_h): 0}
    back_ptrs: list[dict[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]]] = []
    states = 1
    arcs = 0

    for idx, bnd in enumerate(gb_res.boundaries):
        sig = int(bnd.alternative == i0) - int(bnd.alternative == k0)
        u_cls = class_of_attr[bnd.attribute]
        U_rem = U[idx + 1]
        nxt_layer: dict[tuple[int, tuple[int, ...]], int] = {}
        ptrs_b: dict[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]] = {}
        for (s_val, h_vec), gain in layer.items():
            for z in bnd.choices:
                t_val = s_val + abs(z)
                if t_val > s_star:
                    continue
                arcs += 1
                new_gain = gain + bnd.y_values[z]
                rem_max = int(U_rem[s_star - t_val])
                if rem_max <= (neg_inf // 2) or new_gain + rem_max < L:
                    continue
                if sig == 0 or z == 0:
                    h_new = h_vec
                else:
                    hv = h_vec[u_cls] + sig * z
                    assert abs(hv) <= H_u[u_cls]
                    h_list = list(h_vec)
                    h_list[u_cls] = hv
                    h_new = tuple(h_list)
                key = (t_val, h_new)
                prev_g = nxt_layer.get(key)
                if prev_g is None or new_gain > prev_g:
                    nxt_layer[key] = new_gain
                    ptrs_b[key] = (z, h_vec)
        back_ptrs.append(ptrs_b)
        layer = nxt_layer
        states += len(layer)

    alloc_cells = states + (M + 1) * (s_star + 1)

    # Map weighted_h -> best (gain, h_vec)
    weighted_map: dict[int, tuple[int, tuple[int, ...]]] = {}
    for (s_val, h_vec), gain in layer.items():
        if s_val == s_star and gain >= L:
            wh = sum(alphas[u] * h_vec[u] for u in range(p))
            prev = weighted_map.get(wh)
            if prev is None or gain > prev[0]:
                weighted_map[wh] = (gain, h_vec)
    assert len(weighted_map) > 0

    min_wh = min(weighted_map)
    max_wh = max(weighted_map)
    if cert_ik is not None:
        assert init_diff + Fraction(min_wh, denom) == cert_ik.min_margin_exact
    if cert_ki is not None:
        assert (-init_diff) + Fraction(-max_wh, denom) == cert_ki.min_margin_exact

    target_wh = -init_scaled
    if target_wh not in weighted_map:
        return {
            "states": states,
            "arcs": arcs,
            "allocated_cells": alloc_cells,
            "theoretical_layer_ub": theoretical_layer_ub,
            "p_pair": p_pair,
            "zero_attainable": False,
            "zero_z": None,
            "zero_plan": None,
            "zero_matrix": None,
        }

    # Zero score difference IS discretely attainable -> obtain & strictly verify explicit witness
    if rec_diff == 0:
        zero_z = list(gb_res.boundary_choices)
        zero_plan = list(gb_res.plan)
        zero_mat = gb_res.revised_matrix.copy()
    elif cert_ik is not None and cert_ik.min_margin_exact == 0:
        zero_z = list(cert_ik.attaining_boundary_choices)
        zero_plan = list(cert_ik.attaining_plan)
        zero_mat = cert_ik.attaining_matrix.copy()
    elif cert_ki is not None and cert_ki.min_margin_exact == 0:
        zero_z = list(cert_ki.attaining_boundary_choices)
        zero_plan = list(cert_ki.attaining_plan)
        zero_mat = cert_ki.attaining_matrix.copy()
    else:
        _, tie_h_vec = weighted_map[target_wh]
        cur_s, cur_h = s_star, tie_h_vec
        z_rev: list[int] = []
        for b_idx in range(M - 1, -1, -1):
            zb, prev_h = back_ptrs[b_idx][(cur_s, cur_h)]
            z_rev.append(zb)
            cur_s -= abs(zb)
            cur_h = prev_h
        assert cur_s == 0 and cur_h == zero_h
        zero_z = list(reversed(z_rev))
        zero_plan, zero_mat, _ = recover(h, gb_res.boundaries, zero_z, gb_res.g)

    ok_tie = _verify_cert_witness_strict(
        cand_src, h, gb_res, gc_req, i0, k0, zero_plan, zero_mat, Fraction(0, 1)
    )
    assert ok_tie, f"Zero-difference witness verification failed on pair ({i0}, {k0})"
    return {
        "states": states,
        "arcs": arcs,
        "allocated_cells": alloc_cells,
        "theoretical_layer_ub": theoretical_layer_ub,
        "p_pair": p_pair,
        "zero_attainable": True,
        "zero_z": zero_z,
        "zero_plan": zero_plan,
        "zero_matrix": zero_mat,
    }


def verify_zero_tie_operator_on_fixtures(cand_src: Any, kit_dir: Path) -> None:
    """Validate inspect_unordered_pair_wc against deterministic fixtures before RQ3 runs."""
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from audit_fixtures import make_cases  # type: ignore[import-not-found]

    expected_ties = {
        "split_reversal": False,
        "strict_to_tie": True,
        "stable_smaller_margin": False,
        "zero_slack": False,
        "both_orders_with_tie": True,
        "both_orders_no_tie": False,
    }
    checked = 0
    for name, kw in make_cases():
        if name not in expected_ties:
            continue
        gb = cand_src.solve_grade_boundary_dp(**kw)
        c01 = cand_src.certify_pair_weight_class_dp(
            kw["h"], gb, 0, 1, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
        )
        c10 = cand_src.certify_pair_weight_class_dp(
            kw["h"], gb, 1, 0, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
        )
        info = inspect_unordered_pair_wc(cand_src, kw["h"], gb, kw["gc_star"], 0, 1, c01, c10)
        assert info["zero_attainable"] == expected_ties[name], (
            f"Fixture {name}: got zero_attainable={info['zero_attainable']}, expected {expected_ties[name]}"
        )
        checked += 1
    assert checked == 6


def _warmup_rq3(cand_src: Any, kit_dir: Path) -> None:
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from make_design import sample  # type: ignore[import-not-found]

    h_w = sample(660997, 25, 4, 6, 1).astype(int)
    w_w = [16, 17, 19, 21, 23, 24]
    gb = cand_src.solve_grade_boundary_dp(h_w, w_w, 3, Fraction(60, 1), Fraction(97, 100))
    if gb.target_met and gb.s_star > 0:
        gb_p = cand_src.solve_grade_boundary_dp(h_w, w_w, 3, Fraction(60, 1), gb.terminal_gc_exact)
        for t_res in (gb, gb_p):
            cand_src.certify_pair_weight_class_dp(
                h_w, t_res, 0, 1, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
            )
    gc.collect()


def _register_witness_plan(
    cand_src: Any,
    plans_store: dict[str, dict[str, Any]],
    z_to_key: dict[tuple[int, ...], str],
    tid: str,
    z_choices: list[int] | None,
    plan: list,
    mat: np.ndarray,
    w: list[int],
    g: int,
) -> str:
    """Deduplicate and serialize a verified plan within a task's witness bundle."""
    z_tup = tuple(int(x) for x in z_choices) if z_choices is not None else tuple()
    if z_choices is not None and z_tup in z_to_key:
        return z_to_key[z_tup]

    plan_cost_exact = cand_src.metrics_and_attribution.plan_cost_exact
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    composite_scores_exact = cand_src.metrics_and_attribution.composite_scores_exact

    pkey = f"p{len(plans_store)}"
    sc = composite_scores_exact(mat, w, g)
    plans_store[pkey] = {
        "plan_id": f"{tid}_{pkey}",
        "z_choices": [int(x) for x in z_choices] if z_choices is not None else [],
        "steps": sum(int(a.step_count) for a in plan),
        "cost_exact": fmt_val(plan_cost_exact(plan, g)),
        "terminal_gc_exact": fmt_val(global_consensus_exact(mat, w, g)),
        "scores_exact": [fmt_val(s) for s in sc],
        "n_actions": len(plan),
        "n_experts": len({int(a.expert) for a in plan}),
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
            for a in plan
        ],
    }
    if z_choices is not None:
        z_to_key[z_tup] = pkey
    return pkey


def run_rq3_experiments(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    opt_limit_s: float = 120.0,
    cert_limit_s: float = 180.0,
) -> dict[str, Any]:
    """Execute all 350 synthetic RQ3 tasks (D: 150, N: 150, H: 50)."""
    require_assertions_enabled()
    env_meta = collect_and_verify_environment(candidate_dir, kit_dir)
    env_id = env_meta["environment_id"]

    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    import src as cand_src  # type: ignore[import-not-found]
    from rank_events import summarize  # type: ignore[import-not-found]

    witness_dir = results_dir / "witnesses_rq3"
    witness_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(results_dir / "runs_rq3.jsonl", results_dir / "runs_rq3.csv")

    rows, tensors = load_protocol_tasks(kit_dir, blocks=["D", "N", "H"])
    assert len(rows) == 350, f"Expected 350 D+N+H tasks, got {len(rows)}"

    # Pre-schedule deterministically by sorting primary key id and shuffling with PCG64([660002, 3])
    rows_sorted = sorted(rows, key=lambda r: r["id"])
    sched_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([660002, 3])))
    perm = sched_rng.permutation(len(rows_sorted))
    scheduled_rows = [rows_sorted[int(ix)] for ix in perm]

    all_12_pairs = list(permutations(range(4), 2))
    all_6_unordered = list(combinations(range(4), 2))

    with threadpool_limits(limits=1):
        print("[RQ3] Validating exact zero-difference witness recovery on 6 deterministic fixtures...", flush=True)
        verify_zero_tie_operator_on_fixtures(cand_src, kit_dir)
        print("[RQ3] Running independent warmup instance (seed=660997)...", flush=True)
        _warmup_rq3(cand_src, kit_dir)

        for idx_task, row in enumerate(scheduled_rows, start=1):
            tid = row["id"]
            w_json_path = witness_dir / f"{tid}.json"
            rid_gb_full = f"RQ3_{tid}_GB_full"

            # Check resumability: if GB_full is logged and witness JSON exists (plus all 25 downstream rows if positive)
            if logger.has_run(rid_gb_full) and w_json_path.exists():
                rec0 = logger.get_run(rid_gb_full) or {}
                t_stat = rec0.get("target_status")
                if t_stat in ("initial_met", "unreachable"):
                    continue
                if t_stat == "reachable":
                    needed = [f"RQ3_{tid}_GB_plus"]
                    for a0, b0 in all_12_pairs:
                        needed.append(f"RQ3_{tid}_WC_plus_{a0+1}_{b0+1}")
                        needed.append(f"RQ3_{tid}_WC_full_{a0+1}_{b0+1}")
                    if all(logger.has_run(r_id) for r_id in needed):
                        continue

            kw = parse_task_inputs(row, tensors)
            h, w, g, B, gc_target = kw["h"], kw["weights"], kw["g"], kw["budget"], kw["gc_star"]
            assert h.shape[1] == 4, f"Expected m=4 in RQ3 task {tid}, got {h.shape}"

            # ---------------------------------------------------------------
            # Tier 1: Single Recommended Plan T* under original (B, gc_target)
            # ---------------------------------------------------------------
            gc.collect()
            try:
                gb_full, gb_full_ms = call_with_wall_timeout(
                    opt_limit_s, cand_src.solve_grade_boundary_dp, h, w, g, B, gc_target
                )
            except TimeoutError as exc:
                logger.log({
                    "run_id": rid_gb_full,
                    "environment_id": env_id,
                    "task_id": tid,
                    "method": "GB",
                    "stage": "opt",
                    "scope": "single",
                    "solution_set": "recommended",
                    "rep": 1,
                    "order": 1,
                    "status": "timeout",
                    "target_status": "unknown",
                    "budget": B,
                    "gc_target": gc_target,
                    "time_wall_ms": opt_limit_s * 1000.0,
                    "time_total_ms": opt_limit_s * 1000.0,
                    "time_limit_s": int(opt_limit_s),
                    "solver_calls": 1,
                    "metric_scope": "full_sample",
                    "error_log": str(exc),
                })
                continue

            ok_gb, dec_gb = _verify_opt_solution(
                cand_src,
                h,
                w,
                g,
                B,
                gc_target,
                gb_full.plan,
                gb_full.revised_matrix,
                gb_full.s_star,
                gb_full.terminal_gc_exact,
                gb_full.target_met,
                check_corollary1=True,
            )
            assert ok_gb, f"GB optimization replay/Corollary-1 check failed on {tid}"

            prof_full = profile_gb_opt(cand_src, h, w, g, B, gc_target)
            init_scores = cand_src.metrics_and_attribution.composite_scores_exact(h, gb_full.a_weights, g)
            rec_scores = cand_src.metrics_and_attribution.composite_scores_exact(
                gb_full.revised_matrix, gb_full.a_weights, g
            )

            if gb_full.target_met and gb_full.s_star == 0:
                t_status = "initial_met"
                m_scope = "initial_met"
            elif gb_full.target_met and gb_full.s_star > 0:
                t_status = "reachable"
                m_scope = "positive"
            else:
                t_status = "unreachable"
                m_scope = "unreachable"

            plans_store: dict[str, dict[str, Any]] = {}
            z_to_key: dict[tuple[int, ...], str] = {}
            witness_map: dict[str, str] = {}

            pkey_rec = _register_witness_plan(
                cand_src, plans_store, z_to_key, tid, gb_full.boundary_choices, gb_full.plan, gb_full.revised_matrix, gb_full.a_weights, g
            )
            witness_map["recommended_T_star"] = pkey_rec
            w_rel_base = f"witnesses_rq3/{tid}.json"

            batch_records: list[dict[str, Any]] = [
                {
                    "run_id": rid_gb_full,
                    "environment_id": env_id,
                    "task_id": tid,
                    "method": "GB",
                    "stage": "opt",
                    "scope": "single",
                    "parent_id": "",
                    "solution_set": "recommended",
                    "rep": 1,
                    "order": 1,
                    "status": "ok",
                    "target_status": t_status,
                    "target_met": gb_full.target_met,
                    "branch": prof_full["branch"],
                    "budget": B,
                    "gc_target": gc_target,
                    "initial_gc": gb_full.initial_gc_exact,
                    "terminal_gc": gb_full.terminal_gc_exact,
                    "steps": gb_full.s_star,
                    "cost": gb_full.cost_exact if gb_full.target_met else Fraction(gb_full.s_star, 2 * g),
                    "s_star": gb_full.s_star if gb_full.target_met else None,
                    "best_gc": gb_full.terminal_gc_exact,
                    "M": gb_full.M,
                    "P": gb_full.P,
                    "Y_star": gb_full.Y_star,
                    "L": gb_full.L_required if gb_full.target_met else None,
                    "tau": gb_full.tau if gb_full.target_met else None,
                    "n_actions": len(gb_full.plan),
                    "n_experts": len({int(a.expert) for a in gb_full.plan}),
                    "max_person_cost": _max_person_cost(gb_full.plan, g),
                    "real_gain": gb_full.gain_exact,
                    "independent_gain": dec_gb["standalone_gain_exact"],
                    "interaction_gain": dec_gb["interaction_gain_exact"],
                    "witness_path": f"{w_rel_base}#recommended_T_star",
                    "checks_passed": True,
                    "time_prep_ms": prof_full["time_prep_ms"],
                    "time_solve_ms": prof_full["time_solve_ms"],
                    "time_recover_ms": prof_full["time_recover_ms"],
                    "time_wall_ms": gb_full_ms,
                    "time_total_ms": gb_full_ms,
                    "peak_rss_mib": prof_full["peak_rss_mib"],
                    "time_limit_s": int(opt_limit_s),
                    "states": prof_full["states"],
                    "arcs": prof_full["arcs"],
                    "allocated_cells": prof_full["allocated_cells"],
                    "solver_calls": 1,
                    "plan_id": f"{tid}_{pkey_rec}",
                    "metric_scope": m_scope,
                    "error_log": "",
                }
            ]

            if t_status != "reachable":
                # Save witness bundle for initial_met / unreachable task and log GB_full
                bundle = {
                    "task_id": tid,
                    "block": row["block"],
                    "seed": int(row["seed"]),
                    "profile": int(row["profile"]),
                    "target_status": t_status,
                    "initial_scores_exact": [fmt_val(s) for s in init_scores],
                    "recommended_scores_exact": [fmt_val(s) for s in rec_scores],
                    "witness_map": witness_map,
                    "plans": plans_store,
                }
                w_json_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.log_many(batch_records)
                if idx_task % 25 == 0 or idx_task == len(scheduled_rows):
                    print(f"[RQ3] {idx_task}/{len(scheduled_rows)} tasks completed (last: {tid}, {t_status}).", flush=True)
                continue

            # ---------------------------------------------------------------
            # Tier 2: Maximum-Gain Subset X+ (exact target = gb_full.terminal_gc_exact)
            # ---------------------------------------------------------------
            gc_plus = gb_full.terminal_gc_exact
            assert isinstance(gc_plus, Fraction), "gc_plus must be an exact Fraction (never rounded)"
            rid_gb_plus = f"RQ3_{tid}_GB_plus"

            gc.collect()
            gb_plus, gb_plus_ms = call_with_wall_timeout(
                opt_limit_s, cand_src.solve_grade_boundary_dp, h, w, g, B, gc_plus
            )
            assert gb_plus.target_met
            assert gb_plus.s_star == gb_full.s_star
            assert gb_plus.cost_exact == gb_full.cost_exact
            assert gb_plus.terminal_gc_exact == gb_full.terminal_gc_exact
            assert gb_plus.tau == 0, f"Expected tau == 0 on X+ for {tid}, got {gb_plus.tau}"

            ok_gb_p, dec_gb_p = _verify_opt_solution(
                cand_src,
                h,
                w,
                g,
                B,
                gc_plus,
                gb_plus.plan,
                gb_plus.revised_matrix,
                gb_plus.s_star,
                gb_plus.terminal_gc_exact,
                gb_plus.target_met,
                check_corollary1=True,
            )
            assert ok_gb_p
            prof_plus = profile_gb_opt(cand_src, h, w, g, B, gc_plus)
            pkey_plus_rec = _register_witness_plan(
                cand_src, plans_store, z_to_key, tid, gb_plus.boundary_choices, gb_plus.plan, gb_plus.revised_matrix, gb_plus.a_weights, g
            )
            witness_map["max_gain_GB_plan"] = pkey_plus_rec

            batch_records.append({
                "run_id": rid_gb_plus,
                "environment_id": env_id,
                "task_id": tid,
                "method": "GB",
                "stage": "opt",
                "scope": "single",
                "parent_id": rid_gb_full,
                "solution_set": "max_gain",
                "rep": 1,
                "order": 1,
                "status": "ok",
                "target_status": "reachable",
                "target_met": True,
                "branch": prof_plus["branch"],
                "budget": B,
                "gc_target": gc_plus,
                "initial_gc": gb_plus.initial_gc_exact,
                "terminal_gc": gb_plus.terminal_gc_exact,
                "steps": gb_plus.s_star,
                "cost": gb_plus.cost_exact,
                "s_star": gb_plus.s_star,
                "best_gc": gb_plus.terminal_gc_exact,
                "M": gb_plus.M,
                "P": gb_plus.P,
                "Y_star": gb_plus.Y_star,
                "L": gb_plus.L_required,
                "tau": gb_plus.tau,
                "n_actions": len(gb_plus.plan),
                "n_experts": len({int(a.expert) for a in gb_plus.plan}),
                "max_person_cost": _max_person_cost(gb_plus.plan, g),
                "real_gain": gb_plus.gain_exact,
                "independent_gain": dec_gb_p["standalone_gain_exact"],
                "interaction_gain": dec_gb_p["interaction_gain_exact"],
                "witness_path": f"{w_rel_base}#max_gain_GB_plan",
                "checks_passed": True,
                "time_prep_ms": prof_plus["time_prep_ms"],
                "time_solve_ms": prof_plus["time_solve_ms"],
                "time_recover_ms": prof_plus["time_recover_ms"],
                "time_wall_ms": gb_plus_ms,
                "time_total_ms": gb_plus_ms,
                "peak_rss_mib": prof_plus["peak_rss_mib"],
                "time_limit_s": int(opt_limit_s),
                "states": prof_plus["states"],
                "arcs": prof_plus["arcs"],
                "allocated_cells": prof_plus["allocated_cells"],
                "solver_calls": 1,
                "plan_id": f"{tid}_{pkey_plus_rec}",
                "metric_scope": "positive",
                "error_log": "",
            })

            # ---------------------------------------------------------------
            # Certify all 12 directed pairs on BOTH X+ (max_gain) and X* (full)
            # ---------------------------------------------------------------
            set_configs = [
                ("max_gain", "plus", gb_plus, gb_plus_ms, gc_plus, rid_gb_plus),
                ("full", "full", gb_full, gb_full_ms, gc_target, rid_gb_full),
            ]
            certs_by_set: dict[str, dict[tuple[int, int], Any]] = {"max_gain": {}, "full": {}}
            times_by_set: dict[str, dict[tuple[int, int], float]] = {"max_gain": {}, "full": {}}
            status_by_set: dict[str, dict[tuple[int, int], str]] = {"max_gain": {}, "full": {}}
            err_by_set: dict[str, dict[tuple[int, int], str]] = {"max_gain": {}, "full": {}}
            struct_by_set: dict[str, dict[tuple[int, int], dict[str, Any]]] = {"max_gain": {}, "full": {}}

            for sol_set, tag_short, gb_ref, parent_gb_ms, gc_req_set, parent_rid in set_configs:
                for ord_pair, (i0, k0) in enumerate(all_12_pairs, start=1):
                    gc.collect()
                    try:
                        cert_obj, c_ms = call_with_wall_timeout(
                            cert_limit_s,
                            cand_src.certify_pair_weight_class_dp,
                            h,
                            gb_ref,
                            i0,
                            k0,
                            True,
                            0,
                            True,
                        )
                        ok_w = _verify_cert_witness_strict(
                            cand_src,
                            h,
                            gb_ref,
                            gc_req_set,
                            i0,
                            k0,
                            cert_obj.attaining_plan,
                            cert_obj.attaining_matrix,
                            cert_obj.min_margin_exact,
                        )
                        assert ok_w, f"Witness replay failed on {tid} {sol_set} ({i0},{k0})"
                        certs_by_set[sol_set][(i0, k0)] = cert_obj
                        times_by_set[sol_set][(i0, k0)] = c_ms
                        status_by_set[sol_set][(i0, k0)] = "ok"
                        err_by_set[sol_set][(i0, k0)] = ""
                    except MemoryError as exc:
                        certs_by_set[sol_set][(i0, k0)] = None
                        times_by_set[sol_set][(i0, k0)] = 0.0
                        status_by_set[sol_set][(i0, k0)] = "guard" if "Large" in str(exc) else "memory"
                        err_by_set[sol_set][(i0, k0)] = str(exc)
                    except TimeoutError as exc:
                        certs_by_set[sol_set][(i0, k0)] = None
                        times_by_set[sol_set][(i0, k0)] = cert_limit_s * 1000.0
                        status_by_set[sol_set][(i0, k0)] = "timeout"
                        err_by_set[sol_set][(i0, k0)] = str(exc)

                # Untimed structural + exact zero-difference witness pass for each of the 6 unordered pairs
                for i0, k0 in all_6_unordered:
                    c_ik = certs_by_set[sol_set].get((i0, k0))
                    c_ki = certs_by_set[sol_set].get((k0, i0))
                    if c_ik is not None and c_ki is not None:
                        u_info = inspect_unordered_pair_wc(
                            cand_src, h, gb_ref, gc_req_set, i0, k0, c_ik, c_ki
                        )
                        if u_info["zero_attainable"]:
                            pk_z = _register_witness_plan(
                                cand_src,
                                plans_store,
                                z_to_key,
                                tid,
                                u_info["zero_z"],
                                u_info["zero_plan"],
                                u_info["zero_matrix"],
                                gb_ref.a_weights,
                                g,
                            )
                            witness_map[f"{tag_short}_zero_{i0+1}_{k0+1}"] = pk_z
                            witness_map[f"{tag_short}_zero_{k0+1}_{i0+1}"] = pk_z
                        struct_by_set[sol_set][(i0, k0)] = u_info
                        struct_by_set[sol_set][(k0, i0)] = u_info
                    else:
                        p_pair_fb = len({b.weight_int for b in gb_ref.boundaries if b.alternative in (i0, k0)})
                        fb = {
                            "states": None,
                            "arcs": None,
                            "allocated_cells": None,
                            "p_pair": p_pair_fb,
                            "zero_attainable": None,
                        }
                        struct_by_set[sol_set][(i0, k0)] = fb
                        struct_by_set[sol_set][(k0, i0)] = fb

            # ---------------------------------------------------------------
            # Mandatory Theoretical Invariant Checks Across All 12 Pairs
            # ---------------------------------------------------------------
            plus_lows: dict[tuple[int, int], Fraction | None] = {}
            full_lows: dict[tuple[int, int], Fraction | None] = {}
            for i0, k0 in all_12_pairs:
                cp = certs_by_set["max_gain"].get((i0, k0))
                cf = certs_by_set["full"].get((i0, k0))
                cp_rev = certs_by_set["max_gain"].get((k0, i0))
                cf_rev = certs_by_set["full"].get((k0, i0))
                d_ik = rec_scores[i0] - rec_scores[k0]

                lp = cp.min_margin_exact if cp is not None else None
                lf = cf.min_margin_exact if cf is not None else None
                up = (-cp_rev.min_margin_exact) if cp_rev is not None else None
                uf = (-cf_rev.min_margin_exact) if cf_rev is not None else None

                plus_lows[(i0, k0)] = lp
                full_lows[(i0, k0)] = lf

                if lp is not None and lf is not None and up is not None and uf is not None:
                    assert lf <= lp <= d_ik <= up <= uf, (
                        f"Nested bound violation on {tid} ({i0},{k0}): "
                        f"L_full={lf}, L_plus={lp}, d={d_ik}, U_plus={up}, U_full={uf}"
                    )
                    if gb_full.tau == 0:
                        assert lf == lp and uf == up, (
                            f"Zero-slack identity violated on {tid} ({i0},{k0}): "
                            f"plus=[{lp},{up}] vs full=[{lf},{uf}]"
                        )

            # Verify kit/rank_events.py summarize runs cleanly on exact fractions
            ev_check = summarize(rec_scores, plus_lows, full_lows)

            # Build 24 strict 61-column certification records (12 max_gain + 12 full)
            for sol_set, tag_short, gb_ref, parent_gb_ms, gc_req_set, parent_rid in set_configs:
                for ord_pair, (i0, k0) in enumerate(all_12_pairs, start=1):
                    i1, k1 = i0 + 1, k0 + 1
                    rid_c = f"RQ3_{tid}_WC_{tag_short}_{i1}_{k1}"
                    st_c = status_by_set[sol_set][(i0, k0)]
                    c_obj = certs_by_set[sol_set][(i0, k0)]
                    c_rev = certs_by_set[sol_set][(k0, i0)]
                    c_ms = times_by_set[sol_set][(i0, k0)]
                    u_info = struct_by_set[sol_set][(i0, k0)]
                    d_ik = rec_scores[i0] - rec_scores[k0]

                    if st_c == "ok" and c_obj is not None:
                        w_mat = c_obj.attaining_matrix
                        w_plan = c_obj.attaining_plan
                        pk_w = _register_witness_plan(
                            cand_src,
                            plans_store,
                            z_to_key,
                            tid,
                            c_obj.attaining_boundary_choices,
                            w_plan,
                            w_mat,
                            gb_ref.a_weights,
                            g,
                        )
                        w_tag = f"{tag_short}_min_{i1}_{k1}"
                        witness_map[w_tag] = pk_w
                        term_gc_w = cand_src.metrics_and_attribution.global_consensus_exact(
                            w_mat, gb_ref.a_weights, g
                        )
                        upper_val = (-c_rev.min_margin_exact) if c_rev is not None else None
                        batch_records.append({
                            "run_id": rid_c,
                            "environment_id": env_id,
                            "task_id": tid,
                            "method": "WC",
                            "stage": "cert",
                            "scope": "single",
                            "parent_id": parent_rid,
                            "solution_set": sol_set,
                            "i": i1,
                            "k": k1,
                            "rep": 1,
                            "order": ord_pair,
                            "status": "ok",
                            "target_status": "reachable",
                            "target_met": True,
                            "branch": "sparse_pruned",
                            "budget": B,
                            "gc_target": gc_req_set,
                            "initial_gc": gb_ref.initial_gc_exact,
                            "terminal_gc": term_gc_w,
                            "steps": gb_ref.s_star,
                            "cost": gb_ref.cost_exact,
                            "s_star": gb_ref.s_star,
                            "best_gc": gb_ref.terminal_gc_exact,
                            "M": gb_ref.M,
                            "P": gb_ref.P,
                            "Y_star": gb_ref.Y_star,
                            "L": gb_ref.L_required,
                            "tau": gb_ref.tau,
                            "n_actions": len(w_plan),
                            "n_experts": len({int(a.expert) for a in w_plan}),
                            "max_person_cost": _max_person_cost(w_plan, g),
                            "recommended_diff": d_ik,
                            "lower": c_obj.min_margin_exact,
                            "upper": upper_val,
                            "zero_witness": u_info["zero_attainable"],
                            "witness_path": f"{w_rel_base}#{w_tag}",
                            "checks_passed": True,
                            "time_gb_ms": parent_gb_ms,
                            "time_wall_ms": c_ms,
                            "time_total_ms": parent_gb_ms + c_ms,
                            "time_limit_s": int(cert_limit_s),
                            "states": u_info["states"],
                            "arcs": u_info["arcs"],
                            "allocated_cells": u_info["allocated_cells"],
                            "p_pair": u_info["p_pair"],
                            "solver_calls": 1,
                            "plan_id": f"{tid}_{pk_w}",
                            "metric_scope": "positive",
                            "error_log": "",
                        })
                    else:
                        batch_records.append({
                            "run_id": rid_c,
                            "environment_id": env_id,
                            "task_id": tid,
                            "method": "WC",
                            "stage": "cert",
                            "scope": "single",
                            "parent_id": parent_rid,
                            "solution_set": sol_set,
                            "i": i1,
                            "k": k1,
                            "rep": 1,
                            "order": ord_pair,
                            "status": st_c,
                            "target_status": "reachable",
                            "branch": "sparse_pruned",
                            "budget": B,
                            "gc_target": gc_req_set,
                            "initial_gc": gb_ref.initial_gc_exact,
                            "s_star": gb_ref.s_star,
                            "best_gc": gb_ref.terminal_gc_exact,
                            "M": gb_ref.M,
                            "P": gb_ref.P,
                            "Y_star": gb_ref.Y_star,
                            "L": gb_ref.L_required,
                            "tau": gb_ref.tau,
                            "recommended_diff": d_ik,
                            "checks_passed": False,
                            "time_gb_ms": parent_gb_ms,
                            "time_wall_ms": c_ms,
                            "time_total_ms": parent_gb_ms + c_ms,
                            "time_limit_s": int(cert_limit_s),
                            "p_pair": u_info["p_pair"],
                            "solver_calls": 1,
                            "metric_scope": "positive",
                            "error_log": err_by_set[sol_set][(i0, k0)],
                        })

            bundle = {
                "task_id": tid,
                "block": row["block"],
                "seed": int(row["seed"]),
                "profile": int(row["profile"]),
                "target_status": "reachable",
                "s_star": gb_full.s_star,
                "cost_exact": fmt_val(gb_full.cost_exact),
                "initial_gc_exact": fmt_val(gb_full.initial_gc_exact),
                "terminal_gc_exact": fmt_val(gb_full.terminal_gc_exact),
                "tau": gb_full.tau,
                "initial_scores_exact": [fmt_val(s) for s in init_scores],
                "recommended_scores_exact": [fmt_val(s) for s in rec_scores],
                "events": {k: (None if v is None else bool(v)) for k, v in ev_check.items()},
                "witness_map": witness_map,
                "plans": plans_store,
            }
            w_json_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.log_many(batch_records)

            if idx_task % 25 == 0 or idx_task == len(scheduled_rows):
                print(
                    f"[RQ3] {idx_task}/{len(scheduled_rows)} tasks completed "
                    f"(last: {tid}, reachable, s*={gb_full.s_star}, tau={gb_full.tau}, unique_plans={len(plans_store)}).",
                    flush=True,
                )

    csv_out = logger.export_csv()
    print(f"[RQ3] Exported {len(logger.records)} records to {csv_out}.", flush=True)
    return {"total_logged_records": len(logger.records), "csv_path": str(csv_out)}
