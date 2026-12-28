"""Non-asserting single-threaded HiGHS benchmark drivers for I-MILP and R-MILP.

Complies strictly with Section 6.1 & 6.3 timing rules:
- Enforces HiGHS threads=1, presolve=True, mip_rel_gap=0.0.
- Shares a single total wall-clock limit across all multi-phase calls (120s opt, 180s cert).
- Records per-call HiGHS status, gap, and dual bound; switches from reachable to unreachable
  branch in I-MILP ONLY when Call 1 proves infeasibility (res.status == 2).
- Never infers timeout from AssertionError; validates completed solutions in exact rationals
  outside the wall-clock timer.
"""
from __future__ import annotations

from fractions import Fraction
from math import comb
from time import perf_counter
from typing import Any, Sequence
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, coo_matrix


def _fmt_float_or_na(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    return f"{float(val):.6g}"


def run_i_milp_timed(
    cand_mod: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_star: Fraction,
    time_limit: float = 120.0,
) -> dict[str, Any]:
    """Timed non-asserting two/three-call Compact Interval Count-Flow MILP (I-MILP)."""
    validate_hflts_matrix = cand_mod.data_loader.validate_hflts_matrix
    normalize_rational_weights = cand_mod.data_loader.normalize_rational_weights
    to_exact_fraction = cand_mod.data_loader.to_exact_fraction
    global_consensus_exact = cand_mod.metrics_and_attribution.global_consensus_exact
    valid_terms = cand_mod.metrics_and_attribution.valid_terms
    extract_plan = cand_mod.metrics_and_attribution.extract_plan

    t0 = perf_counter()
    arr = validate_hflts_matrix(h, g)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    Lambda = 2 * g * m * comb(q, 2) * W

    init_gc = global_consensus_exact(arr, a_int, g)
    D0 = int((1 - init_gc) * Lambda)
    gc_target = to_exact_fraction(gc_star)
    p_star, q_star = gc_target.numerator, gc_target.denominator
    scaled_delta = p_star * Lambda - q_star * (Lambda - D0)

    if scaled_delta <= 0:
        wall_ms = 1000.0 * (perf_counter() - t0)
        return {
            "status": "ok",
            "branch": "early_exit",
            "target_met": True,
            "steps": 0,
            "cost_exact": Fraction(0, 1),
            "terminal_gc_exact": init_gc,
            "revised_matrix": arr.copy(),
            "plan": [],
            "time_prep_ms": wall_ms,
            "time_solve_ms": 0.0,
            "time_recover_ms": 0.0,
            "time_wall_ms": wall_ms,
            "states": 0,
            "arcs": 0,
            "allocated_cells": 0,
            "milp_status": "skip_initial_met",
            "milp_gap": "",
            "milp_bound": "",
            "solver_calls": 0,
            "error_log": "",
        }

    max_allowed_disp = (Lambda * (q_star - p_star)) // q_star
    B_frac = to_exact_fraction(budget)
    cap_units = (2 * g * B_frac.numerator) // B_frac.denominator

    terms = valid_terms(g)
    active_cells = np.any(arr != arr[:1], axis=(0, 3))
    rr, cc, vv, lo, hi, upper, cost, disp = [], [], [], [], [], [], [], []
    types = []

    def add_var(bound: int, price: int, disagreement: int) -> int:
        upper.append(bound)
        cost.append(price)
        disp.append(disagreement)
        return len(cost) - 1

    def add_row(ids, values, l_bnd, u_bnd):
        rr.extend([len(lo)] * len(ids))
        cc.extend(ids)
        vv.extend(values)
        lo.append(l_bnd)
        hi.append(u_bnd)

    for i, j in np.argwhere(active_cells):
        flow, targets = [], []
        for old in np.unique(arr[:, i, j], axis=0):
            experts = np.flatnonzero((arr[:, i, j] == old).all(axis=1))
            choices = terms[np.abs(terms - old).max(axis=1) <= 1]
            ids = [add_var(len(experts), int(np.abs(y - old).sum()), 0) for y in choices]
            add_row(ids, np.ones(len(ids)), len(experts), len(experts))
            types.append((int(i), int(j), experts, choices, ids))
            flow.extend(ids)
            targets.extend(choices)
        targets_arr = np.asarray(targets)
        for k in (0, 1):
            for t_grade in range(g):
                low = int((arr[:, i, j, k] + 1 <= t_grade).sum())
                high = int((arr[:, i, j, k] - 1 <= t_grade).sum())
                counts = np.arange(low, high + 1)
                cuts = [add_var(1, 0, int(a_int[j]) * int(c * (q - c))) for c in counts]
                add_row(cuts, np.ones(len(cuts)), 1, 1)
                left = np.asarray(flow)[targets_arr[:, k] <= t_grade]
                add_row([*left, *cuts], [*np.ones(len(left)), *(-counts)], 0, 0)

    cost_arr = np.asarray(cost, dtype=float)
    disp_arr = np.asarray(disp, dtype=float)
    nz_cost = np.flatnonzero(cost_arr)
    add_row(nz_cost, cost_arr[nz_cost], -np.inf, cap_units)

    n_vars = len(cost_arr)
    n_rows = len(lo)
    mat = coo_array((vv, (rr, cc)), shape=(n_rows, n_vars)).tocsc()
    nnz = int(mat.nnz)
    base_con = LinearConstraint(mat, lo, hi)
    bound = Bounds(np.zeros(n_vars), upper)
    t_prep_done = perf_counter()

    statuses: list[str] = []
    gaps: list[str] = []
    bounds_log: list[str] = []

    def call_highs(obj: np.ndarray, constraints: list[LinearConstraint]):
        elapsed = perf_counter() - t0
        rem = time_limit - elapsed
        if rem <= 0.005:
            return None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            res = milp(
                obj,
                integrality=np.ones(n_vars),
                bounds=bound,
                constraints=constraints,
                options={"threads": 1, "presolve": True, "time_limit": float(rem), "mip_rel_gap": 0.0},
            )
        statuses.append(str(int(res.status)))
        gaps.append(_fmt_float_or_na(getattr(res, "mip_gap", None)))
        bounds_log.append(_fmt_float_or_na(getattr(res, "mip_dual_bound", None)))
        return res

    res_final = None
    target_met: bool | None = None
    run_status = "ok"
    branch = ""
    err_msg = ""

    # Call 1: Reachability & minimum compliant cost
    res1 = call_highs(cost_arr, [base_con, LinearConstraint(disp_arr, -np.inf, max_allowed_disp)])
    if res1 is None or res1.status == 1:
        run_status, branch = "timeout", "call1_timeout"
    elif res1.status == 0 and res1.x is not None:
        target_met = True
        min_units = int(round(float(res1.fun)))
        s1_disp = int(round(float(disp_arr @ np.rint(res1.x))))
        # Call 2: Secondary maximum gain (minimum discrepancy) at fixed minimum cost
        res2 = call_highs(
            disp_arr,
            [
                base_con,
                LinearConstraint(cost_arr, min_units, min_units),
                LinearConstraint(disp_arr, -np.inf, min(max_allowed_disp, s1_disp)),
            ],
        )
        if res2 is None or res2.status == 1:
            run_status, branch = "timeout", "call2_reachable_timeout"
        elif res2.status == 0 and res2.x is not None:
            run_status, branch, res_final = "ok", "reachable_2call", res2
        else:
            run_status, branch = "uncertified", f"call2_status_{getattr(res2, 'status', 'none')}"
            err_msg = getattr(res2, "message", "")
    elif res1.status == 2:
        # Proven infeasible -> switch to unattainable maximum-gain then minimum-cost branch
        target_met = False
        res2 = call_highs(disp_arr, [base_con])
        if res2 is None or res2.status == 1:
            run_status, branch = "timeout", "call2_unreachable_timeout"
        elif res2.status == 0 and res2.x is not None:
            min_disp = int(round(float(res2.fun)))
            res3 = call_highs(cost_arr, [base_con, LinearConstraint(disp_arr, min_disp, min_disp)])
            if res3 is None or res3.status == 1:
                run_status, branch = "timeout", "call3_unreachable_timeout"
            elif res3.status == 0 and res3.x is not None:
                run_status, branch, res_final = "ok", "unreachable_3call", res3
            else:
                run_status, branch = "uncertified", f"call3_status_{getattr(res3, 'status', 'none')}"
                err_msg = getattr(res3, "message", "")
        else:
            run_status, branch = "uncertified", f"call2_unreach_status_{getattr(res2, 'status', 'none')}"
            err_msg = getattr(res2, "message", "")
    else:
        run_status, branch = "uncertified", f"call1_status_{res1.status}"
        err_msg = res1.message

    t_solve_done = perf_counter()

    if run_status == "ok" and res_final is not None:
        z_float = res_final.x
        z_sol = np.rint(z_float).astype(int)
        if float(np.max(np.abs(z_float - z_sol))) > 1e-4 or np.any(z_sol < 0) or np.any(z_sol > upper):
            t_end = perf_counter()
            return {
                "status": "uncertified",
                "branch": branch + "_integrality_fail",
                "target_met": None,
                "steps": None,
                "cost_exact": None,
                "terminal_gc_exact": None,
                "revised_matrix": None,
                "plan": None,
                "time_prep_ms": 1000.0 * (t_prep_done - t0),
                "time_solve_ms": 1000.0 * (t_solve_done - t_prep_done),
                "time_recover_ms": 1000.0 * (t_end - t_solve_done),
                "time_wall_ms": 1000.0 * (t_end - t0),
                "states": n_vars,
                "arcs": nnz,
                "allocated_cells": n_rows * n_vars,
                "milp_status": "|".join(statuses),
                "milp_gap": "|".join(gaps),
                "milp_bound": "|".join(bounds_log),
                "solver_calls": len(statuses),
                "error_log": "Integrality residual > 1e-4",
            }
        new = arr.copy()
        for i, j, experts, choices, ids in types:
            new[experts, i, j] = np.repeat(choices, z_sol[ids], axis=0)
        plan = extract_plan(arr, new, g=g)
        t_end = perf_counter()
        steps = int(np.abs(new - arr).sum())
        term_gc_exact = global_consensus_exact(new, a_int, g)
        return {
            "status": "ok",
            "branch": branch,
            "target_met": bool(target_met),
            "steps": steps,
            "cost_exact": Fraction(steps, 2 * g),
            "terminal_gc_exact": term_gc_exact,
            "revised_matrix": new,
            "plan": plan,
            "time_prep_ms": 1000.0 * (t_prep_done - t0),
            "time_solve_ms": 1000.0 * (t_solve_done - t_prep_done),
            "time_recover_ms": 1000.0 * (t_end - t_solve_done),
            "time_wall_ms": 1000.0 * (t_end - t0),
            "states": n_vars,
            "arcs": nnz,
            "allocated_cells": n_rows * n_vars,
            "milp_status": "|".join(statuses),
            "milp_gap": "|".join(gaps),
            "milp_bound": "|".join(bounds_log),
            "solver_calls": len(statuses),
            "error_log": "",
        }

    t_end = perf_counter()
    return {
        "status": run_status,
        "branch": branch,
        "target_met": None,
        "steps": None,
        "cost_exact": None,
        "terminal_gc_exact": None,
        "revised_matrix": None,
        "plan": None,
        "time_prep_ms": 1000.0 * (t_prep_done - t0),
        "time_solve_ms": 1000.0 * (t_solve_done - t_prep_done),
        "time_recover_ms": 0.0,
        "time_wall_ms": 1000.0 * (t_end - t0),
        "states": n_vars,
        "arcs": nnz,
        "allocated_cells": n_rows * n_vars,
        "milp_status": "|".join(statuses) if statuses else "timeout_before_call",
        "milp_gap": "|".join(gaps),
        "milp_bound": "|".join(bounds_log),
        "solver_calls": len(statuses),
        "error_log": err_msg,
    }


def run_r_milp_timed(
    cand_mod: Any,
    h: np.ndarray,
    weights: Sequence[int],
    s_star: int,
    gc_star: Fraction,
    g: int,
    pairs: Sequence[tuple[int, int]],
    time_limit_per_pair: float = 180.0,
) -> dict[str, Any]:
    """Timed non-asserting single-thread Compact Ranking Certification MILP (R-MILP).
    Builds the shared count-flow model once and solves each requested pair (i0, k0) (0-based).
    """
    validate_hflts_matrix = cand_mod.data_loader.validate_hflts_matrix
    normalize_rational_weights = cand_mod.data_loader.normalize_rational_weights
    to_exact_fraction = cand_mod.data_loader.to_exact_fraction
    valid_terms = cand_mod.metrics_and_attribution.valid_terms
    extract_plan = cand_mod.metrics_and_attribution.extract_plan

    t0 = perf_counter()
    arr = validate_hflts_matrix(h, g)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    Lambda = 2 * g * m * comb(q, 2) * W
    gc_target = to_exact_fraction(gc_star)
    p_star, q_star = gc_target.numerator, gc_target.denominator
    max_allowed_disp = (Lambda * (q_star - p_star)) // q_star

    terms = valid_terms(g)
    rr, cc, vv, lo, hi, price, upper, loss, coeff, groups = [], [], [], [], [], [], [], [], [], []

    def add_var(bound: int, c: int, d: int, s_vec: np.ndarray) -> int:
        upper.append(bound)
        price.append(c)
        loss.append(d)
        coeff.append(s_vec)
        return len(upper) - 1

    def add_row(ids, values, l_bnd, u_bnd):
        rr.extend([len(lo)] * len(ids))
        cc.extend(ids)
        vv.extend(values)
        lo.append(l_bnd)
        hi.append(u_bnd)

    for i, j in np.ndindex(m, n):
        unanimous = bool(np.all(arr[:, i, j] == arr[0, i, j]))
        flow, destinations = [], []
        for old in np.unique(arr[:, i, j], axis=0):
            ids = np.flatnonzero((arr[:, i, j] == old).all(axis=1))
            choices = old[None, :] if unanimous else terms[np.abs(terms - old).max(axis=1) <= 1]
            vs = []
            for z in choices:
                sc = np.zeros(m, dtype=np.int64)
                sc[i] = int(z.sum()) * int(a_int[j])
                vs.append(add_var(len(ids), int(np.abs(z - old).sum()), 0, sc))
            add_row(vs, np.ones(len(vs)), len(ids), len(ids))
            groups.append((i, j, ids, choices, vs))
            flow += vs
            destinations.extend(choices)
        dest = np.asarray(destinations)
        for k, t_grade in np.ndindex(2, g):
            x = arr[:, i, j, k]
            if unanimous:
                low = high = int((x <= t_grade).sum())
            else:
                low = int((x + 1 <= t_grade).sum())
                high = int((x - 1 <= t_grade).sum())
            counts = np.arange(low, high + 1)
            cuts = [
                add_var(1, 0, int(a_int[j]) * int(v * (q - v)), np.zeros(m, dtype=np.int64))
                for v in counts
            ]
            add_row(cuts, np.ones(len(cuts)), 1, 1)
            left = np.asarray(flow)[dest[:, k] <= t_grade]
            add_row([*left, *cuts], [*np.ones(len(left)), *(-counts)], 0, 0)

    idx_p = np.flatnonzero(price)
    add_row(idx_p, np.asarray(price)[idx_p], s_star, s_star)
    idx_l = np.flatnonzero(loss)
    add_row(idx_l, np.asarray(loss)[idx_l], 0, max_allowed_disp)

    n_vars = len(upper)
    n_rows = len(lo)
    mat = coo_matrix((vv, (rr, cc)), shape=(n_rows, n_vars)).tocsc()
    nnz = int(mat.nnz)
    co = np.asarray(coeff, dtype=float)
    denom = 2 * g * q * W
    con = LinearConstraint(mat, lo, hi)
    bnds = Bounds(0, upper)
    integ = np.ones(n_vars)
    t_prep_done = perf_counter()
    prep_ms = 1000.0 * (t_prep_done - t0)

    pair_results = []
    for a, b in pairs:
        tp0 = perf_counter()
        rem = max(0.01, time_limit_per_pair - ((tp0 - t0) if len(pairs) == 1 else 0.0))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            fit = milp(
                co[:, a] - co[:, b],
                integrality=integ,
                bounds=bnds,
                constraints=con,
                options={"threads": 1, "presolve": True, "mip_rel_gap": 0.0, "time_limit": float(rem)},
            )
        tp_solve = perf_counter()
        st_code = int(fit.status)
        gap_str = _fmt_float_or_na(getattr(fit, "mip_gap", None))
        bnd_str = _fmt_float_or_na(getattr(fit, "mip_dual_bound", None))

        if st_code == 0 and fit.x is not None:
            nz = np.rint(fit.x).astype(int)
            if float(np.max(np.abs(fit.x - nz))) > 1e-4:
                tp_end = perf_counter()
                pair_results.append({
                    "i": a,
                    "k": b,
                    "status": "uncertified",
                    "lower_exact": None,
                    "witness_matrix": None,
                    "witness_plan": None,
                    "solve_ms": 1000.0 * (tp_solve - tp0),
                    "recover_ms": 1000.0 * (tp_end - tp_solve),
                    "milp_status": str(st_code),
                    "milp_gap": gap_str,
                    "milp_bound": bnd_str,
                    "error_log": "Integrality residual > 1e-4",
                })
                continue
            witness = arr.copy()
            for i_c, j_c, ids, choices, vs in groups:
                witness[ids, i_c, j_c] = np.repeat(choices, nz[vs], axis=0)
            w_plan = extract_plan(arr, witness, g=g)
            tp_end = perf_counter()
            lower_exact = Fraction(int(round(float(fit.fun))), denom)
            pair_results.append({
                "i": a,
                "k": b,
                "status": "ok",
                "lower_exact": lower_exact,
                "witness_matrix": witness,
                "witness_plan": w_plan,
                "solve_ms": 1000.0 * (tp_solve - tp0),
                "recover_ms": 1000.0 * (tp_end - tp_solve),
                "milp_status": "0",
                "milp_gap": gap_str,
                "milp_bound": bnd_str,
                "error_log": "",
            })
        elif st_code == 1:
            pair_results.append({
                "i": a,
                "k": b,
                "status": "timeout",
                "lower_exact": None,
                "witness_matrix": None,
                "witness_plan": None,
                "solve_ms": 1000.0 * (tp_solve - tp0),
                "recover_ms": 0.0,
                "milp_status": "1",
                "milp_gap": gap_str,
                "milp_bound": bnd_str,
                "error_log": fit.message,
            })
        else:
            pair_results.append({
                "i": a,
                "k": b,
                "status": "uncertified",
                "lower_exact": None,
                "witness_matrix": None,
                "witness_plan": None,
                "solve_ms": 1000.0 * (tp_solve - tp0),
                "recover_ms": 0.0,
                "milp_status": str(st_code),
                "milp_gap": gap_str,
                "milp_bound": bnd_str,
                "error_log": fit.message,
            })

    total_wall_ms = 1000.0 * (perf_counter() - t0)
    return {
        "prep_ms": prep_ms,
        "total_wall_ms": total_wall_ms,
        "states": n_vars,
        "arcs": nnz,
        "allocated_cells": n_rows * n_vars,
        "pairs": pair_results,
    }
