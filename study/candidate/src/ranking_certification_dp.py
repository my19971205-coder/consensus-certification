"""Section 5: Exact Ranking Certification Over All Minimum-Cost Plans.

Implements:
1. Algorithm 2 (Section 5.2, Theorem 2 & Proposition 4):
   Loss-based backward dynamic programming with reusable transition graph and arc losses,
   supporting exact rational margins Q_{ik} and attaining witness plan recovery in X^*.
2. Proposition 5 (Section 5.3, Eq. 47):
   Weight-class dynamic programming tracking signed displacements h_u per distinct attribute
   weight class u = 1..p, including both the pure dense fixed-p table and exact reachable-state
   evaluation with attaining witness plan recovery in X^*.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import prod
from time import perf_counter
from typing import Sequence

import numpy as np

from .grade_boundary_dp import (
    GradeBoundaryResult,
    recover_plan_from_boundary_choices,
)
from .metrics_and_attribution import (
    RevisionAction,
    composite_scores_exact,
    global_consensus_exact,
    plan_cost_exact,
)


class InfeasibleTargetError(RuntimeError):
    """Raised when ranking certification is requested for an unattainable consensus target."""


@dataclass
class MarginCertificate:
    """Exact pairwise margin certificate for an ordered pair of alternatives (X_i, X_k)."""
    i: int                                     # 0-based index of X_i
    k: int                                     # 0-based index of X_k
    pair_label: str                            # e.g. "Q4 - Q3"
    initial_diff_exact: Fraction               # Q_i^0 - Q_k^0
    recommended_diff_exact: Fraction           # Q_i(H (+) T^*) - Q_k(H (+) T^*)
    min_margin_exact: Fraction                 # Exact minimum Q_i(H (+) T) - Q_k(H (+) T) over X^*
    min_margin: float                          # Float value of min_margin_exact
    relation_status: str                       # "strict_dominance" | "weak_with_tie" | "reversible"
    attaining_boundary_choices: list[int] | None
    attaining_plan: list[RevisionAction] | None
    attaining_matrix: np.ndarray | None
    runtime_ms: float


@dataclass
class _LayerArc:
    """Precomputed arc from (b-1, s) via choice z in Z_b to (b, t) with loss lam <= tau."""
    z: int
    s: int
    t: int
    lam: int
    max_d: int                                 # tau - lam (valid d at (b, t) satisfy 0 <= d <= max_d)


@dataclass
class BackwardLossGraph:
    """Reusable backward transition graph and arc losses for Algorithm 2 (Section 5.2)."""
    s_star: int
    tau: int
    tau_upper_bound: int                       # (q - 1) max_j a_j - 1 from Proposition 4 (Eq. 46)
    layer_arcs: list[list[_LayerArc]]          # Indexed 0..M-1 for b = 1..M
    build_ms: float


def _check_certification_preconditions(res: GradeBoundaryResult) -> None:
    if not res.target_met:
        raise InfeasibleTargetError(
            "Consensus target GC* is unattainable within budget B; X^* is empty (Section 5.1)."
        )


def build_backward_loss_graph(res: GradeBoundaryResult) -> BackwardLossGraph:
    """Precompute valid arcs and nonnegative losses lambda_b(s, z) <= tau (Eq. 41).

    As noted after Theorem 2 (Section 5.2): 'Algorithm 2 reuses the graph and arc losses
    for all pairs. Only the arc lengths depend on the comparison.'
    """
    _check_certification_preconditions(res)
    t0 = perf_counter()
    s_star = res.s_star
    tau = int(res.tau or 0)
    M = res.M
    tau_ub = max(0, (res.q - 1) * max(res.a_weights) - 1) if s_star > 0 else 0
    if s_star > 0:
        # Verify Proposition 4 inequality (Eq. 46): 0 <= tau <= Y^* - Y^- - 1 <= (q-1) max_j a_j - 1
        assert 0 <= tau <= tau_ub

    if M == 0 or s_star == 0:
        return BackwardLossGraph(s_star=0, tau=0, tau_upper_bound=tau_ub, layer_arcs=[], build_ms=0.0)

    V = res.V_table
    sentinel = res.unreachable_sentinel
    is_np = isinstance(V, np.ndarray)

    def v_at(b_idx: int, s_val: int) -> int | None:
        if is_np:
            val = int(V[b_idx, s_val])  # type: ignore[index]
            return None if val <= (sentinel // 2) else val  # type: ignore[operator]
        return V[b_idx][s_val]  # type: ignore[index]

    # Backward reachability of finite (t, d) states from terminal state (M, s^*, 0)
    if (s_star+1)*(tau+1) > 50_000_000:
        raise MemoryError("Large loss table. Use weight-class DP with dense_state_limit=0.")
    reach_next = np.zeros((s_star + 1, tau + 1), dtype=bool)
    reach_next[s_star, 0] = True
    layer_arcs_rev: list[list[_LayerArc]] = []

    for b_idx in range(M, 0, -1):
        bnd = res.boundaries[b_idx - 1]
        reach_prev = np.zeros((s_star + 1, tau + 1), dtype=bool)
        arcs_b: list[_LayerArc] = []
        active_t = np.flatnonzero(reach_next.any(axis=1))

        for t_val in active_t.tolist():
            vt = v_at(b_idx, t_val)
            if vt is None:
                continue
            max_reach_d_at_t = int(np.flatnonzero(reach_next[t_val])[-1])
            for z in bnd.choices:
                s_val = t_val - abs(z)
                if s_val < 0:
                    continue
                vs = v_at(b_idx - 1, s_val)
                if vs is None:
                    continue
                lam = vt - vs - bnd.y_values[z]
                assert lam >= 0  # Nonnegativity (Eq. 41)
                if lam > tau:
                    continue
                max_d = min(tau - lam, max_reach_d_at_t)
                if not reach_next[t_val, : max_d + 1].any():
                    continue
                reach_prev[s_val, lam : lam + max_d + 1] |= reach_next[t_val, : max_d + 1]
                arcs_b.append(_LayerArc(z=z, s=s_val, t=t_val, lam=lam, max_d=max_d))

        layer_arcs_rev.append(arcs_b)
        reach_next = reach_prev

    assert reach_next[0].any(), "Source state (0, 0, d) must be reachable for at least one d <= tau."
    layer_arcs = list(reversed(layer_arcs_rev))
    return BackwardLossGraph(
        s_star=s_star,
        tau=tau,
        tau_upper_bound=tau_ub,
        layer_arcs=layer_arcs,
        build_ms=1000.0 * (perf_counter() - t0),
    )


def classify_bounds(lower, upper):
    """Provide both directed extrema for a complete relation."""
    if lower > upper:
        raise ValueError("Invalid bounds")
    if lower > 0: return "strict_dominance"
    if upper < 0: return "reverse_dominance"
    if lower == upper == 0: return "always_tied"
    if lower == 0: return "weak_with_tie"
    if upper == 0: return "reverse_weak_with_tie"
    return "reversible"


def _classify_margin(margin: Fraction, rec: Fraction) -> str:
    if margin > 0:
        return "strict_dominance"
    if margin == 0:
        return "weak_with_tie"
    return "reversible" if rec > 0 else "negative_minimum"


def certify_pair_backward_dp(
    h: np.ndarray,
    res: GradeBoundaryResult,
    i: int,
    k: int,
    recover_plan: bool = True,
    graph: BackwardLossGraph | None = None,
) -> MarginCertificate:
    """Algorithm 2 (Section 5.2, Theorem 2):
    Minimum score difference Q_{ik} for an ordered pair (X_i, X_k) via loss-based backward DP.
    """
    if i == k or not (0 <= i < res.m and 0 <= k < res.m):
        raise ValueError(f"Require distinct valid alternative indices i != k in [0, {res.m - 1}].")
    _check_certification_preconditions(res)
    t0 = perf_counter()

    init_scores = composite_scores_exact(h, res.a_weights, res.g)
    rec_scores = composite_scores_exact(res.revised_matrix, res.a_weights, res.g)
    init_diff = init_scores[i] - init_scores[k]
    rec_diff = rec_scores[i] - rec_scores[k]

    if res.s_star == 0 or res.M == 0:
        return MarginCertificate(
            i=i,
            k=k,
            pair_label=f"Q{i+1} - Q{k+1}",
            initial_diff_exact=init_diff,
            recommended_diff_exact=rec_diff,
            min_margin_exact=init_diff,
            min_margin=float(init_diff),
            relation_status=classify_bounds(init_diff,init_diff),
            attaining_boundary_choices=[] if recover_plan else None,
            attaining_plan=[] if recover_plan else None,
            attaining_matrix=h.copy() if recover_plan else None,
            runtime_ms=1000.0 * (perf_counter() - t0),
        )

    if recover_plan and res.M*(res.s_star+1)*(res.tau+1) > 150_000_000:
        raise MemoryError("Large witness trace. Try recover_plan=False or weight-class DP.")
    if graph is None:
        graph = build_backward_loss_graph(res)

    s_star = res.s_star
    tau = int(res.tau or 0)
    M = res.M
    # Bound absolute displacement along any suffix; avoid int64 overflow.
    bound = int(s_star) * int(max(res.a_weights))
    wide = bound >= 10**17
    pos_inf = 2 * bound + 4 if wide else 10**18

    J_next = np.full((s_star + 1, tau + 1), pos_inf, dtype=object if wide else np.int64)
    J_next[s_star, 0] = 0

    # Successor storage for plan recovery (Algorithm 2 Line 11)
    succ_z: list[np.ndarray] = []
    succ_t: list[np.ndarray] = []
    succ_d: list[np.ndarray] = []

    for b_idx in range(M, 0, -1):
        bnd = res.boundaries[b_idx - 1]
        sigma_ik = int(bnd.alternative == i) - int(bnd.alternative == k)
        aj = bnd.weight_int
        J_prev = np.full((s_star + 1, tau + 1), pos_inf, dtype=object if wide else np.int64)

        if recover_plan:
            sz = np.zeros((s_star + 1, tau + 1), dtype=np.int32)
            st = np.full((s_star + 1, tau + 1), -1, dtype=np.int32)
            sd = np.full((s_star + 1, tau + 1), -1, dtype=np.int32)

        for arc in graph.layer_arcs[b_idx - 1]:
            r_ik = aj * sigma_ik * arc.z
            src_slice = J_next[arc.t, : arc.max_d + 1]
            valid = src_slice < (pos_inf // 2)
            if not np.any(valid):
                continue
            cand = np.where(valid, src_slice + r_ik, pos_inf)
            dest = J_prev[arc.s, arc.lam : arc.lam + arc.max_d + 1]
            improved = cand < dest
            if np.any(improved):
                dest[improved] = cand[improved]
                if recover_plan:
                    d_vals = np.arange(arc.max_d + 1, dtype=np.int32)[improved]
                    e_vals = d_vals + arc.lam
                    sz[arc.s, e_vals] = arc.z
                    st[arc.s, e_vals] = arc.t
                    sd[arc.s, e_vals] = d_vals

        if recover_plan:
            succ_z.append(sz)
            succ_t.append(st)
            succ_d.append(sd)
        J_next = J_prev

    # Algorithm 2 Line 12: Choose d^* in argmin_{0 <= d <= tau} J_0(0, d)
    d_star = int(np.argmin(J_next[0]))
    best_j0 = int(J_next[0, d_star])
    assert best_j0 < (pos_inf // 2)

    denom = 2 * res.g * res.q * res.W
    min_margin_exact = init_diff + Fraction(best_j0, denom)

    z_witness: list[int] | None = None
    plan_witness: list[RevisionAction] | None = None
    mat_witness: np.ndarray | None = None

    if recover_plan:
        # Algorithm 2 Line 13: Follow stored choices from (0, 0, d^*) and recover the plan
        succ_z.reverse()
        succ_t.reverse()
        succ_d.reverse()
        cur_s, cur_e = 0, d_star
        z_witness = []
        for b_idx in range(M):
            z_b = int(succ_z[b_idx][cur_s, cur_e])
            nxt_t = int(succ_t[b_idx][cur_s, cur_e])
            nxt_d = int(succ_d[b_idx][cur_s, cur_e])
            assert nxt_t >= 0 and nxt_d >= 0
            z_witness.append(z_b)
            cur_s, cur_e = nxt_t, nxt_d
        assert cur_s == s_star and cur_e == 0

        plan_witness, mat_witness, _ = recover_plan_from_boundary_choices(
            h, res.boundaries, z_witness, res.g
        )
        # Theorem 2 assertions: recovered plan belongs to X^* and attains Q_{ik}
        assert plan_cost_exact(plan_witness, res.g) == res.cost_exact
        target_gc = res.initial_gc_exact + Fraction(res.L_required, res.Lambda)
        assert global_consensus_exact(mat_witness, res.a_weights, res.g) >= target_gc
        w_scores = composite_scores_exact(mat_witness, res.a_weights, res.g)
        assert (w_scores[i] - w_scores[k]) == min_margin_exact

    return MarginCertificate(
        i=i,
        k=k,
        pair_label=f"Q{i+1} - Q{k+1}",
        initial_diff_exact=init_diff,
        recommended_diff_exact=rec_diff,
        min_margin_exact=min_margin_exact,
        min_margin=float(min_margin_exact),
        relation_status=_classify_margin(min_margin_exact, rec_diff),
        attaining_boundary_choices=z_witness,
        attaining_plan=plan_witness,
        attaining_matrix=mat_witness,
        runtime_ms=1000.0 * (perf_counter() - t0),
    )


def certify_all_pairs_backward_dp(
    h: np.ndarray,
    res: GradeBoundaryResult,
    pairs: Sequence[tuple[int, int]] | None = None,
    recover_plan: bool = True,
) -> list[MarginCertificate]:
    """Certify ordered pairs (default: all m(m-1)/2 pairs along recommended ranking order)
    reusing a single precomputed BackwardLossGraph.
    """
    _check_certification_preconditions(res)
    if pairs is None:
        rec_scores = composite_scores_exact(res.revised_matrix, res.a_weights, res.g)
        order = sorted(range(res.m), key=lambda idx: (-rec_scores[idx], idx))
        pairs = [(order[a], order[b]) for a in range(res.m) for b in range(a + 1, res.m)]
    graph = build_backward_loss_graph(res)
    return [
        certify_pair_backward_dp(h, res, i, k, recover_plan=recover_plan, graph=graph)
        for i, k in pairs
    ]


# ===========================================================================
# Proposition 5 (Section 5.3): Weight-Class Dynamic Programming
# ===========================================================================
def certify_pair_weight_class_dp(
    h: np.ndarray,
    res: GradeBoundaryResult,
    i: int,
    k: int,
    recover_plan: bool = True,
    dense_state_limit: int = 250_000,
    allow_suffix_pruning: bool | None = None,
) -> MarginCertificate:
    """Proposition 5 (Section 5.3, Eq. 47):
    Compute exact pairwise margin Q_{ik} by grouping attributes into p distinct weight classes
    alpha_1, ..., alpha_p and tracking greatest scaled gain A_b(s, h) over step counts s <= s^*
    and class displacement vectors h = (h_1, ..., h_p) with |h_u| <= H_u = min{s^*, 4 q n_u}.

    - When (s^* + 1) * prod_{u=1}^p (2 H_u + 1) <= dense_state_limit (e.g. p = 1 equal weights),
      executes the pure dense table recursion of Proposition 5 directly.
    - When p is larger so the full Cartesian box exceeds dense_state_limit (e.g. p = 6 distinct
      weights), evaluates the identical Proposition 5 state transitions over reachable states
      filtered by the exact suffix maximum gain bound A_b(t, h') + U_b(s^* - t) >= L.
    """
    if i == k or not (0 <= i < res.m and 0 <= k < res.m):
        raise ValueError(f"Require distinct valid alternative indices i != k in [0, {res.m - 1}].")
    _check_certification_preconditions(res)
    t0 = perf_counter()

    init_scores = composite_scores_exact(h, res.a_weights, res.g)
    rec_scores = composite_scores_exact(res.revised_matrix, res.a_weights, res.g)
    init_diff = init_scores[i] - init_scores[k]
    rec_diff = rec_scores[i] - rec_scores[k]

    if res.s_star == 0 or res.M == 0:
        return MarginCertificate(
            i=i,
            k=k,
            pair_label=f"Q{i+1} - Q{k+1}",
            initial_diff_exact=init_diff,
            recommended_diff_exact=rec_diff,
            min_margin_exact=init_diff,
            min_margin=float(init_diff),
            relation_status=classify_bounds(init_diff,init_diff),
            attaining_boundary_choices=[] if recover_plan else None,
            attaining_plan=[] if recover_plan else None,
            attaining_matrix=h.copy() if recover_plan else None,
            runtime_ms=1000.0 * (perf_counter() - t0),
        )

    # Group attributes by distinct integer weights alpha_1 < ... < alpha_p
    alphas = sorted(set(res.a_weights))
    p = len(alphas)
    class_of_attr = [alphas.index(aj) for aj in res.a_weights]
    n_u = [sum(1 for u in class_of_attr if u == cls_idx) for cls_idx in range(p)]
    H_u = [min(res.s_star, 4 * res.q * nu) for nu in n_u]
    widths = [2 * hu + 1 for hu in H_u]
    total_dense_states = (res.s_star + 1) * prod(widths)

    s_star = res.s_star
    L = res.L_required
    M = res.M
    neg_inf = -(10**18)
    z_witness: list[int] | None = None

    if p == 1 and total_dense_states <= dense_state_limit:
        # Pure unpruned dense table A_b(s, h_1) matching Eq. (47) literally
        H0 = H_u[0]
        width = widths[0]
        A = np.full((s_star + 1, width), neg_inf, dtype=np.int64)
        A[0, H0] = 0
        pred_z: list[np.ndarray] = []

        for bnd in res.boundaries:
            sig = int(bnd.alternative == i) - int(bnd.alternative == k)
            A_next = np.full_like(A, neg_inf)
            pz = np.zeros((s_star + 1, width), dtype=np.int32) if recover_plan else None

            for z in bnd.choices:
                step = abs(z)
                if step > s_star:
                    continue
                dh = sig * z
                yz = bnd.y_values[z]
                src_s = slice(0, s_star + 1 - step)
                dst_s = slice(step, s_star + 1)
                if dh >= 0:
                    src_h = slice(0, width - dh)
                    dst_h = slice(dh, width)
                else:
                    src_h = slice(-dh, width)
                    dst_h = slice(0, width + dh)
                sub = A[src_s, src_h]
                valid = sub > (neg_inf // 2)
                if not np.any(valid):
                    continue
                cand = np.where(valid, sub + yz, neg_inf)
                dest = A_next[dst_s, dst_h]
                better = cand > dest
                if np.any(better):
                    dest[better] = cand[better]
                    if pz is not None:
                        pz[dst_s, dst_h][better] = z

            if pz is not None:
                pred_z.append(pz)
            A = A_next

        qualifying_cols = np.flatnonzero(A[s_star] >= L)
        assert len(qualifying_cols) > 0
        best_col = int(min(qualifying_cols, key=lambda col: alphas[0] * (int(col) - H0)))
        min_weighted_h = alphas[0] * (best_col - H0)

        if recover_plan:
            cur_s, cur_col = s_star, best_col
            z_rev: list[int] = []
            for b_idx in range(M - 1, -1, -1):
                bnd = res.boundaries[b_idx]
                sig = int(bnd.alternative == i) - int(bnd.alternative == k)
                zb = int(pred_z[b_idx][cur_s, cur_col])
                z_rev.append(zb)
                cur_s -= abs(zb)
                cur_col -= sig * zb
            assert cur_s == 0 and cur_col == H0
            z_witness = list(reversed(z_rev))
    else:
        # General p-class recursion A_b(s, h) of Proposition 5.
        # When allow_suffix_pruning is False (or auto-disabled for small Cartesian boxes),
        # executes the literal unpruned Proposition 5 recurrence. When enabled for large p,
        # filters prefixes by the exact suffix maximum gain bound A_b(t, h') + U_b(s^* - t) >= L.
        use_pruning = (
            (total_dense_states > dense_state_limit)
            if allow_suffix_pruning is None
            else allow_suffix_pruning
        )
        U = np.full((M + 1, s_star + 1), neg_inf, dtype=object if res.Lambda >= 10**15 else np.int64)
        if use_pruning:
            U[M, 0] = 0
            for idx in range(M - 1, -1, -1):
                bnd = res.boundaries[idx]
                nxt = U[idx + 1]
                cur = U[idx]
                for z in bnd.choices:
                    step = abs(z)
                    if step > s_star:
                        continue
                    yz = bnd.y_values[z]
                    sub = nxt[: s_star + 1 - step]
                    valid = sub > (neg_inf // 2)
                    if np.any(valid):
                        np.maximum(cur[step:], np.where(valid, sub + yz, neg_inf), out=cur[step:])

        zero_h = (0,) * p
        layer: dict[tuple[int, tuple[int, ...]], int] = {(0, zero_h): 0}
        back_ptrs: list[dict[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]]] = []

        for idx, bnd in enumerate(res.boundaries):
            sig = int(bnd.alternative == i) - int(bnd.alternative == k)
            u_cls = class_of_attr[bnd.attribute]
            U_rem = U[idx + 1]
            nxt_layer: dict[tuple[int, tuple[int, ...]], int] = {}
            ptrs_b: dict[tuple[int, tuple[int, ...]], tuple[int, tuple[int, ...]]] = {}

            for (s_val, h_vec), gain in layer.items():
                for z in bnd.choices:
                    t_val = s_val + abs(z)
                    if t_val > s_star:
                        continue
                    new_gain = gain + bnd.y_values[z]
                    if use_pruning:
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
                        if recover_plan:
                            ptrs_b[key] = (z, h_vec)

            if recover_plan:
                back_ptrs.append(ptrs_b)
            layer = nxt_layer

        qualifying = [
            (sum(alphas[u] * h_vec[u] for u in range(p)), h_vec)
            for (s_val, h_vec), gain in layer.items()
            if s_val == s_star and gain >= L
        ]
        assert len(qualifying) > 0
        min_weighted_h, best_h_vec = min(qualifying, key=lambda item: item[0])

        if recover_plan:
            cur_s = s_star
            cur_h = best_h_vec
            z_rev = []
            for b_idx in range(M - 1, -1, -1):
                zb, prev_h = back_ptrs[b_idx][(cur_s, cur_h)]
                z_rev.append(zb)
                cur_s -= abs(zb)
                cur_h = prev_h
            assert cur_s == 0 and cur_h == zero_h
            z_witness = list(reversed(z_rev))

    denom = 2 * res.g * res.q * res.W
    min_margin_exact = init_diff + Fraction(min_weighted_h, denom)

    plan_witness: list[RevisionAction] | None = None
    mat_witness: np.ndarray | None = None
    if recover_plan and z_witness is not None:
        plan_witness, mat_witness, _ = recover_plan_from_boundary_choices(
            h, res.boundaries, z_witness, res.g
        )
        assert plan_cost_exact(plan_witness, res.g) == res.cost_exact
        target_gc = res.initial_gc_exact + Fraction(res.L_required, res.Lambda)
        assert global_consensus_exact(mat_witness, res.a_weights, res.g) >= target_gc
        w_scores = composite_scores_exact(mat_witness, res.a_weights, res.g)
        assert (w_scores[i] - w_scores[k]) == min_margin_exact

    return MarginCertificate(
        i=i,
        k=k,
        pair_label=f"Q{i+1} - Q{k+1}",
        initial_diff_exact=init_diff,
        recommended_diff_exact=rec_diff,
        min_margin_exact=min_margin_exact,
        min_margin=float(min_margin_exact),
        relation_status=_classify_margin(min_margin_exact, rec_diff),
        attaining_boundary_choices=z_witness,
        attaining_plan=plan_witness,
        attaining_matrix=mat_witness,
        runtime_ms=1000.0 * (perf_counter() - t0),
    )


def certify_all_pairs_weight_class_dp(
    h: np.ndarray,
    res: GradeBoundaryResult,
    pairs: Sequence[tuple[int, int]] | None = None,
    recover_plan: bool = True,
    dense_state_limit: int = 250_000,
) -> list[MarginCertificate]:
    """Certify ordered pairs via Proposition 5 Weight-Class DP."""
    _check_certification_preconditions(res)
    if pairs is None:
        rec_scores = composite_scores_exact(res.revised_matrix, res.a_weights, res.g)
        order = sorted(range(res.m), key=lambda idx: (-rec_scores[idx], idx))
        pairs = [(order[a], order[b]) for a in range(res.m) for b in range(a + 1, res.m)]
    return [
        certify_pair_weight_class_dp(
            h, res, i, k, recover_plan=recover_plan, dense_state_limit=dense_state_limit
        )
        for i, k in pairs
    ]
