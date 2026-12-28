"""Retained Independent Control Algorithm 2: Compact Interval Count-Flow MILP
and Explicit Binary Action-Interaction MILP (Appendix A.2).

Provides:
1. Two-phase lexicographic Compact Interval Count-Flow MILP for joint feedback optimization
   (Phase 1: minimize cost C(T) s.t. F(T) >= delta; Phase 2: maximize F(T) at C(T) = C^*;
    or when unattainable, Phase 1: maximize F(T) s.t. C(T) <= B; Phase 2: minimize C(T) at F^max).
2. Zero-gap Compact Interval Count-Flow MILP for exact ranking certification over all X^*.
3. Explicit binary Glover-Fortet MILP over quadratic action gains (Appendix A.2, Eq. A.8)
   for small-scale exhaustive cross-checking.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import comb
from time import perf_counter
from typing import Sequence
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array, coo_matrix

from .data_loader import normalize_rational_weights, to_exact_fraction, validate_hflts_matrix
from .metrics_and_attribution import (
    composite_scores,
    composite_scores_exact,
    extract_plan,
    global_consensus,
    global_consensus_exact,
    valid_terms,
)


def solve_compact_interval_milp(
    h: np.ndarray,
    weights: Sequence[int | float | str | Fraction],
    g: int,
    budget: int | float | str | Fraction,
    gc_star: int | float | str | Fraction,
    time_limit: float = 120.0,
) -> dict:
    """Solve single-round joint feedback via two-phase lexicographic Compact Interval MILP."""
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
        return {
            "s_star": 0,
            "cost": 0.0,
            "cost_exact": Fraction(0, 1),
            "gain": 0.0,
            "gain_exact": Fraction(0, 1),
            "terminal_gc": float(init_gc),
            "terminal_gc_exact": init_gc,
            "target_met": True,
            "revised_matrix": arr.copy(),
            "plan": [],
            "runtime_ms": 1000.0 * (perf_counter() - t0),
        }

    # F(T) >= delta <=> final scaled discrepancy <= (Lambda * (q_star - p_star)) // q_star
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

    mat = coo_array((vv, (rr, cc)), shape=(len(lo), len(cost_arr))).tocsc()
    base_con = LinearConstraint(mat, lo, hi)
    bound = Bounds(np.zeros(len(cost_arr)), upper)

    def _call(obj, constraints):
        rem = max(0.01, time_limit - (perf_counter() - t0))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            return milp(
                obj,
                integrality=np.ones(len(cost_arr)),
                bounds=bound,
                constraints=constraints,
                options={"presolve": True, "time_limit": rem, "mip_rel_gap": 0.0},
            )

    # Attainable regime (Eq. 9): min cost s.t. disp <= max_allowed_disp, then min disp at cost == C^*
    res1 = _call(cost_arr, [base_con, LinearConstraint(disp_arr, -np.inf, max_allowed_disp)])
    target_met = res1.status == 0
    if target_met:
        min_units = int(round(float(res1.fun)))
        s1_disp = int(round(float(disp_arr @ np.rint(res1.x))))
        res_final = _call(
            disp_arr,
            [
                base_con,
                LinearConstraint(cost_arr, min_units, min_units),
                LinearConstraint(disp_arr, -np.inf, min(max_allowed_disp, s1_disp)),
            ],
        )
        assert res_final.status == 0
    else:
        # Unattainable regime (Eq. 10): min disp s.t. cost <= B, then min cost at min disp
        assert res1.status == 2, f"Unexpected MILP status {res1.status}: {res1.message}"
        res_gain = _call(disp_arr, [base_con])
        assert res_gain.status == 0
        min_disp = int(round(float(res_gain.fun)))
        res_final = _call(
            cost_arr,
            [base_con, LinearConstraint(disp_arr, min_disp, min_disp)],
        )
        assert res_final.status == 0
        min_units = int(round(float(res_final.fun)))

    z_sol = np.rint(res_final.x).astype(int)
    new = arr.copy()
    for i, j, experts, choices, ids in types:
        new[experts, i, j] = np.repeat(choices, z_sol[ids], axis=0)
    assert int(np.abs(new - arr).sum()) == min_units

    plan = extract_plan(arr, new, g=g)
    term_gc_exact = global_consensus_exact(new, a_int, g)
    gain_exact = term_gc_exact - init_gc

    return {
        "s_star": min_units,
        "cost": min_units / (2.0 * g),
        "cost_exact": Fraction(min_units, 2 * g),
        "gain": float(gain_exact),
        "gain_exact": gain_exact,
        "terminal_gc": global_consensus(new, a_int, g),
        "terminal_gc_exact": term_gc_exact,
        "target_met": target_met,
        "revised_matrix": new,
        "plan": plan,
        "runtime_ms": 1000.0 * (perf_counter() - t0),
    }


def certify_rankings_compact_milp(
    h: np.ndarray,
    h_recommended: np.ndarray,
    weights: Sequence[int | float | str | Fraction],
    s_star: int,
    gc_star: int | float | str | Fraction = Fraction(97, 100),
    g: int = 3,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> list[dict]:
    """Zero-gap Compact Interval Count-Flow MILP ranking certification over all T in X^*."""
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

    mat = coo_matrix((vv, (rr, cc)), shape=(len(lo), len(upper))).tocsc()
    co = np.asarray(coeff, dtype=float)
    denom = 2 * g * q * W
    rec_scores = composite_scores_exact(h_recommended, a_int, g)

    if pairs is None:
        order = sorted(range(m), key=lambda idx: (-rec_scores[idx], idx))
        pairs = [(order[a], order[b]) for a in range(m) for b in range(a + 1, m)]

    results = []
    for a, b in pairs:
        t0 = perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            fit = milp(
                co[:, a] - co[:, b],
                integrality=np.ones(len(upper)),
                bounds=Bounds(0, upper),
                constraints=LinearConstraint(mat, lo, hi),
                options={"presolve": True, "mip_rel_gap": 0.0, "time_limit": 180.0},
            )
        assert fit.status == 0 and fit.x is not None
        nz = np.rint(fit.x).astype(int)
        witness = arr.copy()
        for i, j, ids, choices, vs in groups:
            witness[ids, i, j] = np.repeat(choices, nz[vs], axis=0)
        assert int(np.abs(witness - arr).sum()) == s_star
        assert global_consensus_exact(witness, a_int, g) >= gc_target

        w_scores = composite_scores_exact(witness, a_int, g)
        min_exact = w_scores[a] - w_scores[b]
        assert min_exact == Fraction(int(round(float(fit.fun))), denom)

        results.append({
            "i": a,
            "k": b,
            "pair_label": f"Q{a+1} - Q{b+1}",
            "recommended_diff_exact": rec_scores[a] - rec_scores[b],
            "min_margin_exact": min_exact,
            "min_margin": float(min_exact),
            "witness_matrix": witness,
            "runtime_ms": 1000.0 * (perf_counter() - t0),
        })
    return results


def solve_explicit_binary_milp(
    h: np.ndarray,
    weights: Sequence[int | float | str | Fraction],
    g: int,
    budget: int | float | str | Fraction,
    gc_star: int | float | str | Fraction,
) -> dict:
    """Appendix A.2 (Eqs. A.6-A.8): Direct binary action-pair MILP for small-scale verification."""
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
        return {"s_star": 0, "gain_exact": Fraction(0, 1), "target_met": True}
    L_req = (scaled_delta + q_star - 1) // q_star
    B_frac = to_exact_fraction(budget)
    cap_steps = (2 * g * B_frac.numerator) // B_frac.denominator

    terms = valid_terms(g)
    active_cells = np.any(arr != arr[:1], axis=(0, 3))
    actions = []
    costs = []
    deltas = []

    for i, j in np.argwhere(active_cells):
        aj = a_int[int(j)]
        for e in range(q):
            old = arr[e, i, j]
            peers = arr[np.arange(q) != e, i, j]
            for dest in terms:
                if int(np.max(np.abs(dest - old))) == 1:
                    actions.append((e, int(i), int(j), int(dest[0]), int(dest[1])))
                    costs.append(int(np.abs(dest - old).sum()))
                    d_l1 = int(np.abs(peers - old).sum() - np.abs(peers - dest).sum())
                    deltas.append(aj * d_l1)

    edges: dict[tuple[int, int], int] = {}
    for idx_a, idx_b in combinations(range(len(actions)), 2):
        e1, i1, j1, l1, r1 = actions[idx_a]
        e2, i2, j2, l2, r2 = actions[idx_b]
        if e1 == e2 or (i1, j1) != (i2, j2):
            continue
        he, hf = arr[e1, i1, j1], arr[e2, i2, j2]
        hne, hnf = np.array([l1, r1]), np.array([l2, r2])
        inter = a_int[j1] * int(
            np.abs(hne - hf).sum() + np.abs(he - hnf).sum()
            - np.abs(hne - hnf).sum() - np.abs(he - hf).sum()
        )
        if inter != 0:
            edges[(idx_a, idx_b)] = inter

    n_act = len(actions)
    gain_vec = np.array([*deltas, *edges.values()], dtype=float)
    cost_vec = np.array([*costs, *([0] * len(edges))], dtype=float)
    rows: list[tuple[dict[int, float], float]] = [(dict(enumerate(costs)), float(cap_steps))]
    by_pos: dict[tuple[int, int, int], dict[int, float]] = {}
    for idx_a, act in enumerate(actions):
        by_pos.setdefault(act[:3], {})[idx_a] = 1.0
    rows.extend((r_map, 1.0) for r_map in by_pos.values())
    for z_idx, (idx_a, idx_b) in enumerate(edges, start=n_act):
        rows.extend([
            ({z_idx: 1.0, idx_a: -1.0}, 0.0),
            ({z_idx: 1.0, idx_b: -1.0}, 0.0),
            ({idx_a: 1.0, idx_b: 1.0, z_idx: -1.0}, 1.0),
        ])

    def _run(obj_v, extra_rows):
        rr, cc, vv, ub = [], [], [], []
        for r_i, (r_map, bnd_v) in enumerate(rows + extra_rows):
            ub.append(bnd_v)
            for c_i, val in r_map.items():
                rr.append(r_i)
                cc.append(c_i)
                vv.append(val)
        mat = coo_matrix((vv, (rr, cc)), shape=(len(ub), len(obj_v))).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            return milp(
                obj_v,
                integrality=np.r_[np.ones(n_act), np.zeros(len(edges))],
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(mat, -np.inf, ub),
                options={"presolve": True, "mip_rel_gap": 0.0},
            )

    res1 = _run(cost_vec, [(dict(enumerate(-gain_vec)), float(-L_req))])
    target_met = res1.status == 0
    if target_met:
        s_star = int(round(float(res1.fun)))
        res2 = _run(
            -gain_vec,
            [
                (dict(enumerate(cost_vec)), float(s_star)),
                ({k: -v for k, v in enumerate(cost_vec)}, float(-s_star)),
            ],
        )
        assert res2.status == 0
        best_gain = int(round(float(-res2.fun)))
    else:
        res_g = _run(-gain_vec, [])
        assert res_g.status == 0
        best_gain = int(round(float(-res_g.fun)))
        res_c = _run(cost_vec, [(dict(enumerate(-gain_vec)), float(-best_gain))])
        assert res_c.status == 0
        s_star = int(round(float(res_c.fun)))

    return {
        "s_star": s_star,
        "gain_exact": Fraction(best_gain, Lambda),
        "target_met": target_met,
    }
