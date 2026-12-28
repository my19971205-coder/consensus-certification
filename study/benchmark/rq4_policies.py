"""Section 6.5 (RQ4): Internal Interaction/Optimization Ablation Policies (A, B, C, D/GB),
Matched-budget comparisons and one-round external feedback policies from Appendix B.4
(CSS, MCC, Zhang, Guo, Dong).

Section 6.5 protocol
- Common domain: single synchronous round, single-step Chebyshev neighborhood max(|l'-l|, |r'-r|) <= 1
  with 0 <= l' <= r' <= g, at most one revision per (e, i, j), initially unanimous cells fixed,
  no individual retention caps.
- Strategy A (Static greedy): ranks admissible actions at non-unanimous cells by initial standalone
  gain-to-cost ratio (exact integer key 2*gain // step_cost), selects feasible positive-gain actions
  sequentially, breaking ties by ascending (e, i, j, new_l, new_r). Stops immediately when exact
  realized GC >= gc_target in policy mode (early_stop=True); continues up to cap_steps in matched_budget mode.
- Strategy B (Dynamic greedy): identical to A except remaining actions at the modified cell (i, j)
  refresh their conditional marginal gain after each accepted edit.
- Strategy C (Additive joint MCKP): exact multiple-choice knapsack over all (e, i, j) cells (each
  including the unchanged 0-step option) using the sum of initial standalone single-action gains as
  surrogate objective:
    * policy mode (early_stop=True): if max surrogate gain >= L_required, minimize step cost first
      and maximize surrogate gain second; otherwise maximize surrogate gain first and minimize step
      cost second. Does NOT apply post-hoc repair if surrogate predicts compliance while realized GC < gc_target.
    * matched_budget mode (early_stop=False, cap_steps = s*_D): maximize surrogate gain within cap_steps
      first and minimize step cost second.
    * Tie-breaking in both modes: exact globally lexicographically smallest flattened terminal endpoint
      sequence ordered by ascending (e, i, j, new_l, new_r), guaranteed via backward exact-cost DP
      followed by forward lexicographic reconstruction.
- Strategy D (GB): exact joint optimization via Algorithm 1 (solve_grade_boundary_dp).
- External adaptations (one round, common budget, no personal retention caps):
  CSS (beta = 0.97), MCC (initial sample median), Zhang (minimax LP center + uniform radius sweep),
  Guo (initial group mean + per-expert & shared-budget cost-proximity DP), Dong (two-stage Jaccard
  0.97 term-edit target + dynamic marginal gain-to-cost prefix selection).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, comb
from time import perf_counter
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass
class PolicyRunResult:
    """Standardized single-round feedback output evaluated in exact rational arithmetic."""
    method: str
    stage: str                       # "policy" or "matched_budget"
    branch: str
    revised_matrix: np.ndarray
    plan: list[Any]
    steps: int
    cost_exact: Fraction
    initial_gc_exact: Fraction
    terminal_gc_exact: Fraction
    target_met: bool
    real_gain_exact: Fraction
    independent_gain_exact: Fraction
    interaction_gain_exact: Fraction
    proxy_gain_exact: Fraction | None
    proxy_target_met: bool | None
    n_actions: int
    n_experts: int
    max_person_cost_exact: Fraction
    time_prep_ms: float
    time_solve_ms: float
    time_recover_ms: float
    time_wall_ms: float
    states: int | None
    arcs: int | None
    allocated_cells: int | None
    solver_calls: int


def _max_person_cost_from_plan(plan: list[Any], g: int) -> Fraction:
    if not plan:
        return Fraction(0, 1)
    by_exp: dict[int, int] = {}
    for a in plan:
        by_exp[int(a.expert)] = by_exp.get(int(a.expert), 0) + int(a.step_count)
    return Fraction(max(by_exp.values()), 2 * g)


def _finalize_policy_result(
    cand_src: Any,
    method: str,
    stage: str,
    branch: str,
    h0: np.ndarray,
    new_mat: np.ndarray,
    a_int: list[int],
    W: int,
    g: int,
    cap_steps: int,
    gc_target: Fraction,
    t_prep_ms: float,
    t_solve_ms: float,
    t_rec_ms: float,
    t_wall_ms: float,
    proxy_gain_exact: Fraction | None = None,
    proxy_target_met: bool | None = None,
    states: int | None = None,
    arcs: int | None = None,
    allocated_cells: int | None = None,
    solver_calls: int = 1,
    precomputed_plan: list[Any] | None = None,
) -> PolicyRunResult:
    """Validate single-round domain rules and compute exact rational metrics uniformly."""
    extract_plan = cand_src.metrics_and_attribution.extract_plan
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    decompose = cand_src.decompose_plan_interactions

    assert new_mat.shape == h0.shape
    assert np.all((new_mat[..., 0] >= 0) & (new_mat[..., 0] <= new_mat[..., 1]) & (new_mat[..., 1] <= g))
    assert int(np.max(np.abs(new_mat - h0))) <= 1
    unanimous = np.all(h0 == h0[:1], axis=(0, 3))
    if np.any(unanimous):
        assert np.array_equal(new_mat[:, unanimous], h0[:, unanimous]), (
            f"Method {method} modified an initially unanimous entry!"
        )

    steps = int(np.abs(new_mat - h0).sum())
    assert 0 <= steps <= cap_steps, f"Method {method} exceeded step budget: {steps} > {cap_steps}"
    plan = precomputed_plan if precomputed_plan is not None else extract_plan(h0, new_mat, g=g)
    assert sum(int(a.step_count) for a in plan) == steps

    init_gc = global_consensus_exact(h0, a_int, g)
    term_gc = global_consensus_exact(new_mat, a_int, g)
    dec = decompose(h0, plan, a_int, g)
    real_gain = term_gc - init_gc
    indep_gain = dec["standalone_gain_exact"]
    inter_gain = dec["interaction_gain_exact"]
    assert real_gain == indep_gain + inter_gain

    if proxy_gain_exact is not None:
        assert proxy_gain_exact == indep_gain, (
            f"Additive proxy gain {proxy_gain_exact} != standalone sum {indep_gain}"
        )
        assert (real_gain - proxy_gain_exact) == inter_gain

    return PolicyRunResult(
        method=method,
        stage=stage,
        branch=branch,
        revised_matrix=new_mat,
        plan=plan,
        steps=steps,
        cost_exact=Fraction(steps, 2 * g),
        initial_gc_exact=init_gc,
        terminal_gc_exact=term_gc,
        target_met=bool(term_gc >= gc_target),
        real_gain_exact=real_gain,
        independent_gain_exact=indep_gain,
        interaction_gain_exact=inter_gain,
        proxy_gain_exact=proxy_gain_exact,
        proxy_target_met=proxy_target_met,
        n_actions=len(plan),
        n_experts=len({int(a.expert) for a in plan}),
        max_person_cost_exact=_max_person_cost_from_plan(plan, g),
        time_prep_ms=t_prep_ms,
        time_solve_ms=t_solve_ms,
        time_recover_ms=t_rec_ms,
        time_wall_ms=t_wall_ms,
        states=states,
        arcs=arcs,
        allocated_cells=allocated_cells,
        solver_calls=solver_calls,
    )


def _scaled_threshold_info(
    h0: np.ndarray, a_int: list[int], W: int, g: int, budget: Fraction, gc_target: Fraction
) -> tuple[int, int, int, int]:
    """Return (Lambda, D0, L_required, cap_steps) in exact integers."""
    q, m, _, _ = h0.shape
    Lambda = 2 * g * m * comb(q, 2) * W
    e_idx, f_idx = np.triu_indices(q, 1)
    cell_disp = np.abs(h0[e_idx] - h0[f_idx]).sum(axis=(0, 3))  # shape (m, n)
    D0 = int((cell_disp @ np.asarray(a_int, dtype=np.int64)).sum())
    scaled_delta = gc_target.numerator * Lambda - gc_target.denominator * (Lambda - D0)
    L_req = 0 if scaled_delta <= 0 else (scaled_delta + gc_target.denominator - 1) // gc_target.denominator
    cap_steps = (2 * g * budget.numerator) // budget.denominator
    return Lambda, D0, L_req, cap_steps


# ===========================================================================
# 1. Internal Ablation Strategies A (Static Greedy) & B (Dynamic Greedy)
# ===========================================================================
def run_greedy_ablation(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    dynamic: bool,
    early_stop: bool = True,
    stage: str = "policy",
) -> PolicyRunResult:
    """Sequential greedy selection (A: dynamic=False; B: dynamic=True).

    Candidate actions at initially non-unanimous entries are ordered in ascending
    (e, i, j, new_l, new_r), so np.argmax on exact integer ratio_key = (2 * gain_scaled) // step_cost
    breaks all ties strictly by ascending (e, i, j, new_l, new_r) as required by Section 6.5.
    """
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    Lambda, D0, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)
    q, m, n, _ = arr.shape
    terms = cand_src.metrics_and_attribution.valid_terms(g)  # sorted ascending by (l, r)

    # Enumerate admissible actions in strictly ascending (e, i, j, new_l, new_r) order
    non_unanimous = np.any(arr != arr[:1], axis=(0, 3))
    cheb = np.max(np.abs(arr[..., None, :] - terms), axis=-1)
    mask = (cheb >= 1) & (cheb <= 1) & non_unanimous[None, :, :, None]
    e_arr, i_arr, j_arr, t_arr = np.nonzero(mask)
    n_cand = len(e_arr)
    w_np = np.asarray(a_int, dtype=np.int64)

    if n_cand > 0:
        dest = terms[t_arr]
        old = arr[e_arr, i_arr, j_arr]
        step_costs = np.abs(dest - old).sum(axis=1).astype(np.int64)
        peers0 = arr[:, i_arr, j_arr].transpose(1, 0, 2)
        raw_gains = (
            (np.abs(old[:, None] - peers0) - np.abs(dest[:, None] - peers0)).sum(axis=(1, 2))
            + step_costs
        ).astype(np.int64)
        gains = raw_gains * w_np[j_arr]
    else:
        dest = np.empty((0, 2), dtype=int)
        old = np.empty((0, 2), dtype=int)
        step_costs = np.empty(0, dtype=np.int64)
        gains = np.empty(0, dtype=np.int64)

    t_prep = perf_counter()

    state = arr.copy()
    spent = 0
    realized_scaled_gain = 0
    active = np.ones(n_cand, dtype=bool)
    eval_arcs = 0
    steps_taken = 0

    if not (early_stop and L_req <= 0):
        while spent < cap_steps and n_cand > 0:
            feas = active & (step_costs <= (cap_steps - spent)) & (gains > 0)
            ids = np.flatnonzero(feas)
            if len(ids) == 0:
                break
            eval_arcs += int(len(ids))
            # Exact ratio comparison: gain / step_cost where step_cost in {1, 2}
            # <=> (2 * gain) // step_cost (exact integer without remainder!)
            ratio_keys = (2 * gains[ids]) // step_costs[ids]
            pick = int(ids[int(np.argmax(ratio_keys))])

            ep = int(e_arr[pick])
            ip = int(i_arr[pick])
            jp = int(j_arr[pick])
            v_new = dest[pick]
            v_old = state[ep, ip, jp].copy()
            sc = int(step_costs[pick])

            # Update exact realized scaled consensus gain against current peers
            peers_cur = state[:, ip, jp]
            delta_real = int(w_np[jp]) * int(
                np.abs(peers_cur - v_old).sum() - np.abs(peers_cur - v_new).sum() + sc
            )
            realized_scaled_gain += delta_real
            state[ep, ip, jp] = v_new
            spent += sc
            steps_taken += 1

            # Disable all actions of this modified entry (ep, ip, jp)
            same_cell = (i_arr == ip) & (j_arr == jp)
            active[same_cell & (e_arr == ep)] = False

            if dynamic:
                rem_ids = np.flatnonzero(same_cell & active)
                if len(rem_ids) > 0:
                    inter = (
                        np.abs(dest[rem_ids] - v_old)
                        + np.abs(old[rem_ids] - v_new)
                        - np.abs(dest[rem_ids] - v_new)
                        - np.abs(old[rem_ids] - v_old)
                    ).sum(axis=1).astype(np.int64)
                    gains[rem_ids] += int(w_np[jp]) * inter

            if early_stop and realized_scaled_gain >= L_req:
                break

    t_solve = perf_counter()
    plan = cand_src.metrics_and_attribution.extract_plan(arr, state, g=g)
    t_end = perf_counter()

    m_code = "B" if dynamic else "A"
    b_name = ("dynamic_greedy" if dynamic else "static_greedy") + ("_earlystop" if early_stop else "_matchedcap")
    return _finalize_policy_result(
        cand_src=cand_src,
        method=m_code,
        stage=stage,
        branch=b_name,
        h0=arr,
        new_mat=state,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        states=steps_taken + 1,
        arcs=eval_arcs,
        allocated_cells=n_cand,
        solver_calls=1,
        precomputed_plan=plan,
    )


# ===========================================================================
# 2. Internal Ablation Strategy C (Exact Additive Multiple-Choice Knapsack)
# ===========================================================================
def run_additive_mckp_c(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    early_stop: bool = True,
    stage: str = "policy",
) -> PolicyRunResult:
    """Exact Multiple-Choice Knapsack over valid single-step HFLTS intervals at non-unanimous (e, i, j)
    maximizing/targeting the additive surrogate sum of initial standalone gains, with exact global
    lexicographic tie-breaking on the flattened (e, i, j, l, r) sequence.
    """
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    Lambda, D0, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)
    q, m, n, _ = arr.shape
    terms = cand_src.metrics_and_attribution.valid_terms(g)  # sorted ascending by (l, r)
    non_unanimous = np.any(arr != arr[:1], axis=(0, 3))

    # Build item menus in strictly ascending (e, i, j) order for active entries;
    # unanimous entries have only the fixed 0-cost option and need not enter the DP table.
    items: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    max_possible_steps = 0
    for e in range(q):
        for i in range(m):
            for j in range(n):
                if not non_unanimous[i, j]:
                    continue
                orig = arr[e, i, j]
                opts = terms[np.max(np.abs(terms - orig), axis=1) <= 1]  # already sorted by (l, r)!
                sc = np.abs(opts - orig).sum(axis=1).astype(np.int64)
                peers = arr[:, i, j]
                base_disp = int(np.abs(peers - orig).sum())
                # For each option z: sum_{f != e} (|orig - peer_f| - |z - peer_f|)
                # = sum_f (|orig - peer_f| - |z - peer_f|) + |z - orig|
                new_disp = np.abs(opts[:, None, :] - peers[None, :, :]).sum(axis=(1, 2))
                raw_g = (base_disp - new_disp + sc).astype(np.int64)
                scaled_g = raw_g * int(a_int[j])
                items.append((e, i, j, opts, sc, scaled_g))
                max_possible_steps += int(sc.max())

    P_eff = min(int(cap_steps), max_possible_steps)
    K = len(items)
    t_prep = perf_counter()

    neg_inf = -(10**18)
    # Backward exact-step DP table G[t, s] for t = 0..K, s = 0..P_eff
    G = np.full((K + 1, P_eff + 1), neg_inf, dtype=np.int64)
    G[K, 0] = 0
    arcs = 0

    for t in range(K - 1, -1, -1):
        _, _, _, opts, sc, scaled_g = items[t]
        nxt = G[t + 1]
        cur = G[t]
        for opt_idx in range(len(opts)):
            c = int(sc[opt_idx])
            if c > P_eff:
                continue
            val_g = int(scaled_g[opt_idx])
            sub = nxt[: P_eff + 1 - c]
            valid = sub > (neg_inf // 2)
            cnt = int(valid.sum())
            if cnt:
                arcs += cnt
                cand = np.where(valid, sub + val_g, neg_inf)
                np.maximum(cur[: P_eff + 1 - c] if c == 0 else cur[c:], cand, out=cur[c:])

    G0 = G[0]
    states = int((G > (neg_inf // 2)).sum())

    if early_stop:
        if L_req <= 0:
            s_chosen = 0
            proxy_met = True
            branch_name = "mckp_initial_met"
        else:
            hits = np.flatnonzero(G0 >= L_req)
            if len(hits) > 0:
                s_chosen = int(hits[0])  # min cost attaining proxy >= L_req; G0[s_chosen] is max proxy at s_chosen
                proxy_met = True
                branch_name = "mckp_proxy_reachable"
            else:
                best_proxy = int(G0.max())
                s_chosen = int(np.flatnonzero(G0 == best_proxy)[0])  # max proxy, tie-break min cost
                proxy_met = False
                branch_name = "mckp_proxy_unreachable"
    else:
        # Matched-cost-cap diagnostic: disable early threshold stopping, maximize proxy gain, tie-break min cost
        best_proxy = int(G0.max())
        s_chosen = int(np.flatnonzero(G0 == best_proxy)[0])
        proxy_met = bool(best_proxy >= L_req)
        branch_name = "mckp_matchedcap_maxproxy"

    chosen_proxy_scaled = int(G0[s_chosen])
    assert chosen_proxy_scaled > (neg_inf // 2)
    t_solve = perf_counter()

    # Forward reconstruction in ascending (e, i, j) and ascending (new_l, new_r) -> global lexicographic minimum
    new_mat = arr.copy()
    s_rem = s_chosen
    for t in range(K):
        e, i, j, opts, sc, scaled_g = items[t]
        target_val = int(G[t, s_rem])
        picked = False
        for opt_idx in range(len(opts)):  # opts already sorted ascending by (new_l, new_r)
            c = int(sc[opt_idx])
            if c <= s_rem and G[t + 1, s_rem - c] > (neg_inf // 2):
                if int(scaled_g[opt_idx]) + int(G[t + 1, s_rem - c]) == target_val:
                    new_mat[e, i, j] = opts[opt_idx]
                    s_rem -= c
                    picked = True
                    break
        assert picked, f"MCKP forward lexicographic recovery failed at item {t}, s_rem={s_rem}"
    assert s_rem == 0

    plan = cand_src.metrics_and_attribution.extract_plan(arr, new_mat, g=g)
    t_end = perf_counter()

    proxy_gain_ex = Fraction(chosen_proxy_scaled, Lambda)
    return _finalize_policy_result(
        cand_src=cand_src,
        method="C",
        stage=stage,
        branch=branch_name,
        h0=arr,
        new_mat=new_mat,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        proxy_gain_exact=proxy_gain_ex,
        proxy_target_met=proxy_met,
        states=states,
        arcs=arcs,
        allocated_cells=(K + 1) * (P_eff + 1),
        solver_calls=1,
        precomputed_plan=plan,
    )


# ===========================================================================
# 3. Strategy D (GB — Algorithm 1 Exact Joint Optimization)
# ===========================================================================
def run_exact_gb_d(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    early_stop: bool = True,
    stage: str = "policy",
) -> PolicyRunResult:
    """Exact Strategy D via Algorithm 1 (solve_grade_boundary_dp).
    In matched_budget mode (early_stop=False, budget = C^*), maximizes true joint consensus gain
    within budget C^* (breaking ties by minimum cost) by setting threshold to 1 (unless GC_0 == 1).
    """
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    _, _, _, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)

    eff_target = gc_t if early_stop else Fraction(1, 1)
    gb_res = cand_src.solve_grade_boundary_dp(arr, a_int, g, b_f, eff_target)
    t_end = perf_counter()

    neg_inf = gb_res.unreachable_sentinel
    if isinstance(gb_res.V_table, np.ndarray) and neg_inf is not None:
        states = int((gb_res.V_table > (neg_inf // 2)).sum())
    else:
        states = None
    alloc = (gb_res.M + 1) * (gb_res.P + 1)
    b_name = ("int64_dp" if gb_res.Lambda < 10**15 else "pyint_dp") + ("" if early_stop else "_matchedcap")

    return _finalize_policy_result(
        cand_src=cand_src,
        method="GB",
        stage=stage,
        branch=b_name,
        h0=arr,
        new_mat=gb_res.revised_matrix,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=0.0,
        t_solve_ms=1000.0 * (t_end - t0),
        t_rec_ms=0.0,
        t_wall_ms=1000.0 * (t_end - t0),
        states=states,
        arcs=None,
        allocated_cells=alloc,
        solver_calls=1,
        precomputed_plan=gb_res.plan,
    )


# ===========================================================================
# 4. Five single-round adaptations (Appendix B.4)
# ===========================================================================
def run_css_or_mcc_single_round(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    method: str,
) -> PolicyRunResult:
    """Single synchronous round of CSS (Herrera-Viedma et al., 2005; beta = 0.97)
    or MCC (Ben-Arieh & Easton, 2007; initial sample median target).
    """
    assert method in ("CSS", "MCC")
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    Lambda, D0, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)

    q, m, n, _ = arr.shape
    w = np.asarray(a_int, dtype=np.int64)
    target_float = float(gc_t)
    non_unanimous = np.any(arr != arr[:1], axis=(0, 3))

    center = np.median(arr, axis=0).astype(int) if method == "MCC" else arr.mean(axis=0)
    discrepancy = np.abs(arr - center).sum(axis=-1) / (2.0 * g)
    eligible = np.broadcast_to(non_unanimous[None, :, :], discrepancy.shape).copy()

    if method == "CSS":
        e_idx, f_idx = np.triu_indices(q, 1)
        prox_loss = (discrepancy @ w).mean(axis=1)
        experts = np.argsort(-prox_loss, kind="stable")[: ceil(q * 0.5)]
        cell_disp = np.abs(arr[e_idx] - arr[f_idx]).sum(axis=-1).mean(axis=0) / (2.0 * g)
        alternatives = 1.0 - cell_disp @ (w / float(W)) < target_float - 1e-12
        beta = 0.97  # Fixed at 0.97 per Section 6.5 and Appendix B.4
        eligible &= np.isin(np.arange(q), experts)[:, None, None]
        eligible &= alternatives[None, :, None] & (1.0 - discrepancy < beta - 1e-12)

    reference = np.floor(center + 0.5).astype(int)
    proposals = arr + np.clip(reference - arr, -1, 1)
    eligible &= (proposals != arr).any(axis=-1)
    ids = np.argwhere(eligible)
    t_prep = perf_counter()

    new_mat = arr.copy()
    spent = 0
    gain_scaled = 0
    arcs = int(len(ids))

    if len(ids) > 0 and L_req > 0 and cap_steps > 0:
        priority = discrepancy[tuple(ids.T)] * w[ids[:, 2]]
        order = ids[np.argsort(-priority, kind="stable")]
        for exp_idx, i, j in order:
            v = proposals[exp_idx, i, j].copy()
            old = arr[exp_idx, i, j]
            price = int(np.abs(v - old).sum())
            if price > cap_steps - spent:
                partials = [np.array([v[0], old[1]]), np.array([old[0], v[1]])]
                legal = [a for a in partials if a[0] <= a[1] and int(np.abs(a - old).sum()) == 1]
                if not legal:
                    continue
                v = min(legal, key=lambda a: float(np.abs(a - center[i, j]).sum()))
                price = 1
            peers = new_mat[:, i, j]
            gain_scaled += int(w[j]) * int(np.abs(peers - old).sum() - np.abs(peers - v).sum() + price)
            new_mat[exp_idx, i, j] = v
            spent += price
            if gain_scaled >= L_req or spent == cap_steps:
                break

    t_solve = perf_counter()
    plan = cand_src.metrics_and_attribution.extract_plan(arr, new_mat, g=g)
    t_end = perf_counter()

    return _finalize_policy_result(
        cand_src=cand_src,
        method=method,
        stage="policy",
        branch="css_beta097_rule" if method == "CSS" else "mcc_median_rule",
        h0=arr,
        new_mat=new_mat,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        states=len(plan) + 1,
        arcs=arcs,
        allocated_cells=q * m * n,
        solver_calls=1,
        precomputed_plan=plan,
    )


def _minimax_center_lp(arr: np.ndarray, a_int: list[int], W: int, g: int) -> np.ndarray:
    q, m, n, _ = arr.shape
    w = np.asarray(a_int, dtype=float)
    old = arr.reshape(q, -1)
    k = old.shape[1]
    weights_vec = np.tile(np.repeat(w, 2), m) / (2.0 * g * m * float(W))
    rows, cols, values, rhs = [], [], [], []

    def add_bound(idx, coeff, limit):
        rows.extend([len(rhs)] * len(idx))
        cols.extend(idx)
        values.extend(coeff)
        rhs.append(limit)

    radius = k + q * k
    for e in range(q):
        residual = k + e * k + np.arange(k)
        for d, y in enumerate(old[e]):
            add_bound([d, int(residual[d])], [1.0, -1.0], float(y))
            add_bound([d, int(residual[d])], [-1.0, -1.0], float(-y))
        add_bound([*residual.tolist(), radius], [*weights_vec.tolist(), -1.0], 0.0)
    for d in range(0, k, 2):
        add_bound([d, d + 1], [1.0, -1.0], 0.0)

    matrix = coo_matrix((values, (rows, cols)), shape=(len(rhs), radius + 1)).tocsr()
    bounds = list(zip(old.min(axis=0), old.max(axis=0))) + [(0, None)] * (q * k + 1)
    obj = np.zeros(radius + 1)
    obj[-1] = 1.0
    sol = linprog(obj, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs-ds")
    if not sol.success:
        raise RuntimeError(f"Zhang minimax center LP failed: {sol.message}")
    return sol.x[:k].reshape(m, n, 2)


def _person_proximity_front(
    terms: np.ndarray,
    person: np.ndarray,
    center: np.ndarray,
    a_int: list[int],
    active: np.ndarray,
    toward: np.ndarray | None = None,
) -> list[tuple[int, float, np.ndarray]]:
    m, n, _ = person.shape
    w = np.asarray(a_int, dtype=float)
    maxcost = 2 * m * n
    loss = np.full(maxcost + 1, np.inf)
    loss[0] = 0.0
    stages = []

    for i, j in np.ndindex(m, n):
        original = person[i, j]
        options = terms[np.abs(terms - original).max(axis=1) <= 1] if active[i, j] else original[None, :]
        if toward is not None:
            lo = np.minimum(original, toward[i, j])
            hi = np.maximum(original, toward[i, j])
            options = options[((lo <= options) & (options <= hi)).all(axis=1)]
        costs = np.abs(options - original).sum(axis=1)
        deviations = np.abs(options - center[i, j]).sum(axis=1) * w[j]
        nxt = np.full_like(loss, np.inf)
        pointers = np.full(len(loss), -1, dtype=int)
        for c in np.unique(costs):
            subset = np.flatnonzero(costs == c)
            idx = int(subset[int(np.argmin(deviations[subset]))])
            candidate = loss[: len(loss) - c] + deviations[idx]
            take = candidate < nxt[c:] - 1e-9
            nxt[c:][take] = candidate[take]
            pointers[c:][take] = idx
        loss = nxt
        stages.append((options, costs, pointers))

    frontier: list[tuple[int, float, np.ndarray]] = []
    best = np.inf
    for cost, value in enumerate(loss):
        if value >= best - 1e-8:
            continue
        state = person.copy()
        left = cost
        for d in reversed(range(len(stages))):
            opts, costs, ptr = stages[d]
            idx = int(ptr[left])
            assert idx >= 0
            state.reshape(-1, 2)[d] = opts[idx]
            left -= int(costs[idx])
        assert left == 0 and int(np.abs(state - person).sum()) == cost
        frontier.append((cost, float(value), state))
        best = float(value)
    return frontier


def run_zhang_single_round(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
) -> PolicyRunResult:
    """Single synchronous round of Zhang et al. (2018) minimax center + uniform radius sweep."""
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    _, _, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    terms = cand_src.metrics_and_attribution.valid_terms(g)

    center = _minimax_center_lp(arr, a_int, W, g)
    active = np.any(arr != arr[:1], axis=(0, 3))
    fronts = [_person_proximity_front(terms, x, center, a_int, active) for x in arr]
    radii = sorted({v for front in fronts for _, v, _ in front}, reverse=True)
    t_prep = perf_counter()

    best_mat = arr.copy()
    if L_req > 0 and cap_steps > 0:
        current = arr.copy()
        cost = 0
        pointers = [0] * len(arr)
        exhausted = False
        for radius in radii:
            changed = False
            for e, front in enumerate(fronts):
                k = pointers[e]
                while front[k][1] > radius + 1e-8:
                    if k + 1 == len(front):
                        exhausted = True
                        break
                    cost += front[k + 1][0] - front[k][0]
                    k += 1
                    changed = True
                if exhausted:
                    break
                pointers[e] = k
                current[e] = front[k][2]
            if exhausted or cost > cap_steps:
                break
            if changed:
                best_mat = current.copy()
                if global_consensus_exact(best_mat, a_int, g) >= gc_t:
                    break

    t_solve = perf_counter()
    plan = cand_src.metrics_and_attribution.extract_plan(arr, best_mat, g=g)
    t_end = perf_counter()

    return _finalize_policy_result(
        cand_src=cand_src,
        method="Zhang",
        stage="policy",
        branch="minimax_lp_radius_sweep",
        h0=arr,
        new_mat=best_mat,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        states=sum(len(f) for f in fronts),
        arcs=len(radii),
        allocated_cells=len(arr) * (2 * arr.shape[1] * arr.shape[2] + 1),
        solver_calls=1,
        precomputed_plan=plan,
    )


def run_guo_single_round(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
) -> PolicyRunResult:
    """Single synchronous round of Guo et al. (2025) unconstrained shared-budget cost-proximity DP."""
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    _, _, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    terms = cand_src.metrics_and_attribution.valid_terms(g)

    q, m, n, _ = arr.shape
    center = arr.mean(axis=0)
    nearest = np.floor(center + 0.5).astype(int)
    active = np.any(arr != arr[:1], axis=(0, 3))

    fronts = [
        [p for p in _person_proximity_front(terms, person, center, a_int, active, toward=nearest) if p[0] <= cap_steps]
        for person in arr
    ]
    t_prep = perf_counter()

    best_mat = arr.copy()
    visited_states = 1
    eval_arcs = 0

    if L_req > 0 and cap_steps > 0:
        gain = np.full(cap_steps + 1, -1, dtype=np.int64)
        gain[0] = 0
        pointers = []
        for front in fronts:
            updated = np.full_like(gain, -1)
            ptr = np.full(cap_steps + 1, -1, dtype=int)
            for index, (cost, loss, _) in enumerate(front):
                prev = gain[: cap_steps + 1 - cost]
                valid = prev >= 0
                cnt = int(valid.sum())
                if cnt:
                    eval_arcs += cnt
                    value = prev + round(q * (front[0][1] - loss))
                    take = valid & (value > updated[cost:])
                    updated[cost:][take] = value[take]
                    ptr[cost:][take] = index
            gain = updated
            visited_states += int((gain >= 0).sum())
            pointers.append(ptr)

        best_prox = -1
        for cost, value in enumerate(gain):
            if value <= best_prox:
                continue
            best_prox = int(value)
            left = cost
            state = np.empty_like(arr)
            for e in reversed(range(q)):
                idx = int(pointers[e][left])
                assert idx >= 0
                price, _, state[e] = fronts[e][idx]
                left -= price
            assert left == 0 and int(np.abs(state - arr).sum()) == cost
            best_mat = state
            if global_consensus_exact(best_mat, a_int, g) >= gc_t:
                break

    t_solve = perf_counter()
    plan = cand_src.metrics_and_attribution.extract_plan(arr, best_mat, g=g)
    t_end = perf_counter()

    return _finalize_policy_result(
        cand_src=cand_src,
        method="Guo",
        stage="policy",
        branch="fixed_mean_cost_proximity_dp",
        h0=arr,
        new_mat=best_mat,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        states=visited_states,
        arcs=eval_arcs,
        allocated_cells=q * (cap_steps + 1),
        solver_calls=1,
        precomputed_plan=plan,
    )


def _dong_two_stage_targets(terms: np.ndarray, cell: np.ndarray, jaccard_pct: int, g: int) -> np.ndarray:
    levels = np.arange(g + 1)
    members = (terms[:, :1] <= levels) & (levels <= terms[:, 1:])
    old = (cell[:, :1] <= levels) & (levels <= cell[:, 1:])
    edits = (old[:, None] != members).sum(axis=2)
    drift = np.abs(cell[:, None] - terms).sum(axis=2)
    best = None
    chosen = cell.copy()
    max_drift_plus_1 = 2 * g + 1
    rows = np.arange(len(cell))
    for mask in members:
        if int(mask.sum()) > 3:
            continue
        feasible = np.flatnonzero(
            100 * (members & mask).sum(axis=1) >= jaccard_pct * (members | mask).sum(axis=1)
        )
        idx = feasible[(max_drift_plus_1 * edits[:, feasible] + drift[:, feasible]).argmin(axis=1)]
        score = (int(edits[rows, idx].sum()), int(drift[rows, idx].sum()))
        if best is None or score < best:
            best, chosen = score, terms[idx]
    return chosen


def run_dong_single_round(
    cand_src: Any,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    jaccard_pct: int = 97,
) -> PolicyRunResult:
    """Single synchronous round of Dong et al. (2015) two-stage Jaccard term-edit target + dynamic selection."""
    t0 = perf_counter()
    arr = cand_src.data_loader.validate_hflts_matrix(h, g)
    a_int, W, _ = cand_src.data_loader.normalize_rational_weights(weights)
    gc_t = cand_src.data_loader.to_exact_fraction(gc_target)
    b_f = cand_src.data_loader.to_exact_fraction(budget)
    _, _, L_req, cap_steps = _scaled_threshold_info(arr, a_int, W, g, b_f, gc_t)
    terms = cand_src.metrics_and_attribution.valid_terms(g)
    w = np.asarray(a_int, dtype=np.int64)

    goals = arr.copy()
    for i, j in np.ndindex(arr.shape[1:3]):
        cell = arr[:, i, j]
        if np.any(cell != cell[0]):
            goals[:, i, j] = _dong_two_stage_targets(terms, cell, jaccard_pct, g)
    proposals = arr + np.clip(goals - arr, -1, 1)
    e_arr, i_arr, j_arr = np.nonzero((proposals != arr).any(axis=-1))
    old = arr[e_arr, i_arr, j_arr]
    new = proposals[e_arr, i_arr, j_arr]
    cost = np.abs(new - old).sum(axis=1).astype(np.int64)
    t_prep = perf_counter()

    best_mat = arr.copy()
    best_gain_scaled = 0
    cur_gain_scaled = 0
    state = arr.copy()
    available = np.ones(len(e_arr), dtype=bool)
    spent = 0
    eval_arcs = 0
    steps_taken = 0

    if L_req > 0 and cap_steps > 0 and len(e_arr) > 0:
        while np.any(available & (cost <= cap_steps - spent)):
            ids = np.flatnonzero(available & (cost <= cap_steps - spent))
            eval_arcs += int(len(ids))
            peers = state.transpose(1, 2, 0, 3)[i_arr[ids], j_arr[ids]]
            delta = (
                (np.abs(peers - old[ids, None]) - np.abs(peers - new[ids, None])).sum(axis=(1, 2))
                + cost[ids]
            ).astype(np.int64)
            # Exact ratio comparison: delta * w[j] / cost where cost in {1, 2}
            ratio_keys = (2 * delta * w[j_arr[ids]]) // cost[ids]
            k = int(ids[int(np.argmax(ratio_keys))])

            sc = int(cost[k])
            ep, ip, jp = int(e_arr[k]), int(i_arr[k]), int(j_arr[k])
            peers_k = state[:, ip, jp]
            step_gain = int(w[jp]) * int(
                np.abs(peers_k - state[ep, ip, jp]).sum() - np.abs(peers_k - new[k]).sum() + sc
            )
            state[ep, ip, jp] = new[k]
            available[k] = False
            spent += sc
            steps_taken += 1
            cur_gain_scaled += step_gain

            if cur_gain_scaled > best_gain_scaled:
                best_gain_scaled = cur_gain_scaled
                best_mat = state.copy()
            if cur_gain_scaled >= L_req:
                best_mat = state.copy()
                break

    t_solve = perf_counter()
    plan = cand_src.metrics_and_attribution.extract_plan(arr, best_mat, g=g)
    t_end = perf_counter()

    return _finalize_policy_result(
        cand_src=cand_src,
        method="Dong",
        stage="policy",
        branch="two_stage_jaccard097_dynamic",
        h0=arr,
        new_mat=best_mat,
        a_int=a_int,
        W=W,
        g=g,
        cap_steps=cap_steps,
        gc_target=gc_t,
        t_prep_ms=1000.0 * (t_prep - t0),
        t_solve_ms=1000.0 * (t_solve - t_prep),
        t_rec_ms=1000.0 * (t_end - t_solve),
        t_wall_ms=1000.0 * (t_end - t0),
        states=steps_taken + 1,
        arcs=eval_arcs,
        allocated_cells=len(e_arr),
        solver_calls=1,
        precomputed_plan=plan,
    )


def dispatch_rq4_policy(
    cand_src: Any,
    method: str,
    h: np.ndarray,
    weights: Sequence[int],
    g: int,
    budget: Fraction,
    gc_target: Fraction,
    stage: str = "policy",
) -> PolicyRunResult:
    """Unified dispatcher for all 9 RQ4 methods in policy and matched_budget stages."""
    early_stop = (stage == "policy")
    if method == "A":
        return run_greedy_ablation(cand_src, h, weights, g, budget, gc_target, dynamic=False, early_stop=early_stop, stage=stage)
    if method == "B":
        return run_greedy_ablation(cand_src, h, weights, g, budget, gc_target, dynamic=True, early_stop=early_stop, stage=stage)
    if method == "C":
        return run_additive_mckp_c(cand_src, h, weights, g, budget, gc_target, early_stop=early_stop, stage=stage)
    if method == "GB":
        return run_exact_gb_d(cand_src, h, weights, g, budget, gc_target, early_stop=early_stop, stage=stage)
    if not early_stop:
        raise ValueError(f"Matched-budget diagnostic applies only to A, B, C, and GB (got {method}).")
    if method in ("CSS", "MCC"):
        return run_css_or_mcc_single_round(cand_src, h, weights, g, budget, gc_target, method=method)
    if method == "Zhang":
        return run_zhang_single_round(cand_src, h, weights, g, budget, gc_target)
    if method == "Guo":
        return run_guo_single_round(cand_src, h, weights, g, budget, gc_target)
    if method == "Dong":
        return run_dong_single_round(cand_src, h, weights, g, budget, gc_target)
    raise ValueError(f"Unknown RQ4 policy method: {method}")


def verify_rq4_policies_on_small_enumeration(cand_src: Any, kit_dir: Any) -> int:
    """Synthetic self-check (zero empirical case dependency):
    1. Verifies Strategy C (both policy and matched_budget modes, including exact lexicographic
       tie-breaking on flattened (e, i, j, l, r)) against brute-force enumeration on V tasks.
    2. Verifies A, B, C, GB, CSS, MCC, Zhang, Guo, Dong domain & optimality domination invariants
       (no policy achieves compliance at lower cost than GB, or higher GC than GB when unreachable)
       on V tasks and an independent synthetic panel (seed=660996).
    """
    import sys
    from pathlib import Path
    from .schema_io import load_protocol_tasks, parse_task_inputs

    kdir = Path(kit_dir)
    if str(kdir) not in sys.path:
        sys.path.insert(0, str(kdir))
    from audit_small import original_plans  # type: ignore[import-not-found]
    from make_design import sample  # type: ignore[import-not-found]

    v_rows, v_tensors = load_protocol_tasks(kdir, blocks=["V"])
    checked = 0
    for row in v_rows:
        kw = parse_task_inputs(row, v_tensors)
        h, w, g, B, gc_star = kw["h"], kw["weights"], kw["g"], kw["budget"], kw["gc_star"]
        a_int, W, _ = cand_src.data_loader.normalize_rational_weights(w)
        Lambda, D0, L_req, cap_steps = _scaled_threshold_info(h, a_int, W, g, B, gc_star)

        # Brute-force enumerate all valid single-step HFLTS plans Y of shape (N_plans, q, m, n, 2)
        Y, c_steps, _, _ = original_plans(h, a_int, g)
        feas_idx = np.flatnonzero(c_steps <= cap_steps)
        Yf = Y[feas_idx]
        cf = c_steps[feas_idx]

        # Compute exact scaled additive standalone gain for every enumerated plan
        q, m, n, _ = h.shape
        proxy_f = np.zeros(len(Yf), dtype=np.int64)
        for e in range(q):
            for i in range(m):
                for j in range(n):
                    orig = h[e, i, j]
                    peers = h[:, i, j]
                    base_d = int(np.abs(peers - orig).sum())
                    z_opts = Yf[:, e, i, j, :]  # (N_f, 2)
                    sc_e = np.abs(z_opts - orig).sum(axis=1)
                    nd_e = np.abs(z_opts[:, None, :] - peers[None, :, :]).sum(axis=(1, 2))
                    proxy_f += int(a_int[j]) * (base_d - nd_e + sc_e)

        # Policy mode reference for C
        if L_req <= 0:
            cand_mask = (cf == 0)
        elif np.any(proxy_f >= L_req):
            min_c = int(cf[proxy_f >= L_req].min())
            max_p = int(proxy_f[(cf == min_c) & (proxy_f >= L_req)].max())
            cand_mask = (cf == min_c) & (proxy_f == max_p)
        else:
            max_p = int(proxy_f.max())
            min_c = int(cf[proxy_f == max_p].min())
            cand_mask = (cf == min_c) & (proxy_f == max_p)

        cand_mats = Yf[cand_mask]
        flat_seqs = [tuple(int(x) for x in mat.ravel()) for mat in cand_mats]
        expected_c_mat = cand_mats[int(np.argmin(range(len(flat_seqs)))) if len(flat_seqs) == 1 else min(range(len(flat_seqs)), key=lambda ix: flat_seqs[ix])]

        res_c = run_additive_mckp_c(cand_src, h, w, g, B, gc_star, early_stop=True, stage="policy")
        assert np.array_equal(res_c.revised_matrix, expected_c_mat), (
            f"Strategy C lexicographic MCKP mismatch on {row['id']}"
        )

        # Also check GB dominance against all 9 methods on this V task
        res_gb = run_exact_gb_d(cand_src, h, w, g, B, gc_star, early_stop=True, stage="policy")
        for m_name in ("A", "B", "C", "CSS", "MCC", "Zhang", "Guo", "Dong"):
            res_m = dispatch_rq4_policy(cand_src, m_name, h, w, g, B, gc_star, stage="policy")
            if res_m.target_met:
                assert res_gb.target_met and res_m.steps >= res_gb.steps
            if not res_gb.target_met:
                assert not res_m.target_met and res_m.terminal_gc_exact <= res_gb.terminal_gc_exact

        # Matched-budget check when GB is positive-cost reachable
        if res_gb.target_met and res_gb.steps > 0:
            cap_b = res_gb.cost_exact
            # Brute-force C in matched-budget mode (max proxy within res_gb.steps, min cost, lex min)
            Yf_m = Y[c_steps <= res_gb.steps]
            cf_m = c_steps[c_steps <= res_gb.steps]
            proxy_m = proxy_f[cf <= res_gb.steps]
            max_pm = int(proxy_m.max())
            min_cm = int(cf_m[proxy_m == max_pm].min())
            cm_mats = Yf_m[(cf_m == min_cm) & (proxy_m == max_pm)]
            cm_seqs = [tuple(int(x) for x in mat.ravel()) for mat in cm_mats]
            exp_cm_mat = cm_mats[min(range(len(cm_seqs)), key=lambda ix: cm_seqs[ix])]

            res_cm = run_additive_mckp_c(cand_src, h, w, g, cap_b, gc_star, early_stop=False, stage="matched_budget")
            assert np.array_equal(res_cm.revised_matrix, exp_cm_mat)

            res_dm = run_exact_gb_d(cand_src, h, w, g, cap_b, gc_star, early_stop=False, stage="matched_budget")
            assert res_dm.steps == res_gb.steps and res_dm.terminal_gc_exact == res_gb.terminal_gc_exact
            for m_ab in ("A", "B", "C"):
                r_ab = dispatch_rq4_policy(cand_src, m_ab, h, w, g, cap_b, gc_star, stage="matched_budget")
                assert r_ab.steps <= res_dm.steps
                assert r_ab.terminal_gc_exact <= res_dm.terminal_gc_exact

        checked += 1

    # Out-of-sample 25x4x6 synthetic check (seed=660996)
    h_syn = sample(660996, 25, 4, 6, 1).astype(int)
    w_syn = [16, 17, 19, 21, 23, 24]
    r_d = dispatch_rq4_policy(cand_src, "GB", h_syn, w_syn, 3, Fraction(60, 1), Fraction(97, 100), stage="policy")
    for m_name in ("A", "B", "C", "CSS", "MCC", "Zhang", "Guo", "Dong"):
        r_m = dispatch_rq4_policy(cand_src, m_name, h_syn, w_syn, 3, Fraction(60, 1), Fraction(97, 100), stage="policy")
        if r_m.target_met:
            assert r_d.target_met and r_m.cost_exact >= r_d.cost_exact
        if not r_d.target_met:
            assert not r_m.target_met and r_m.terminal_gc_exact <= r_d.terminal_gc_exact

    return checked
