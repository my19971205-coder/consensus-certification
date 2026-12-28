"""Section 4: Exact Optimization Over Grade Boundaries (Algorithm 1).

Strictly aligns with:
- Section 4.1 (Eqs. 21-25, Lemmas 1-2): Order recovery R and independent boundary assignment.
- Section 4.2 (Eqs. 26-29, Theorem 1): Nontrivial grade boundaries b = 1..M, effective step budget P,
  and exact score-set preservation over X^*.
- Section 4.3 (Eqs. 30-34, Algorithm 1): Exact integer scaling Lambda, forward table V_b(s)
  indexed by exact step count s, selection rules (Eqs. 32-33), and deterministic plan recovery.
- Section 4.4 (Eqs. 35-36, Proposition 3): Strongly polynomial O(mnq + Rq log q + Rq(P+1))
  execution independent of g, using exact rational tests with zero floating-point rounding.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from time import perf_counter
from typing import Sequence

import numpy as np

from .data_loader import normalize_rational_weights, to_exact_fraction, validate_hflts_matrix
from .metrics_and_attribution import RevisionAction, extract_plan


@dataclass(frozen=True)
class GradeBoundaryData:
    """Data for a nontrivial grade boundary b = (v, h) with v = (i, j, sigma) (Section 4.2)."""
    b_index: int                     # 1-based boundary index b in {1, ..., M}
    alternative: int                 # 0-based alternative index i(b)
    attribute: int                   # 0-based attribute index j(b)
    endpoint_type: int               # 0 for lower endpoint l, 1 for upper endpoint r
    grade_h: int                     # Boundary between grade h and h + 1 (0 <= h <= g - 1)
    weight_int: int                  # Positive integer attribute weight a_{j(b)}
    N_vh: int                        # Cumulative count |{e : xi_{ve} <= h}|
    choices: tuple[int, ...]         # Z_b = {0} U {z : -n_{v,h+1} <= z <= n_{vh}, f_b(z) > 0}
    f_values: dict[int, int]         # Unweighted decrease in separated pairs f_b(z) (Eq. 14)
    y_values: dict[int, int]         # Scaled integer gain y_b(z) = a_{j(b)} f_b(z) (Eq. 30)
    max_step: int                    # max_{z in Z_b} |z|
    experts_at_h: tuple[int, ...]    # Experts at grade h in increasing index order (for z > 0)
    experts_at_h1: tuple[int, ...]   # Experts at grade h + 1 in increasing index order (for z < 0)


@dataclass
class GradeBoundaryResult:
    """Complete output and forward table of Algorithm 1 (used directly by Section 5 certification)."""
    plan: list[RevisionAction]       # Recommended plan T^*
    revised_matrix: np.ndarray       # Terminal matrix H (+) T^*
    relaxed_matrix: np.ndarray       # Pre-sorting relaxed endpoint array Y
    boundary_choices: list[int]      # Maximizing boundary counts (z_1^*, ..., z_M^*)
    s_star: int                      # Optimal endpoint step count s^*
    cost: float                      # Optimal cost s^* / (2g)
    cost_exact: Fraction             # Exact rational cost Fraction(s^*, 2g)
    gain: float                      # Consensus gain V_M(s^*) / Lambda
    gain_exact: Fraction             # Exact rational gain Fraction(V_M(s^*), Lambda)
    initial_gc_exact: Fraction       # Exact rational GC(H)
    terminal_gc_exact: Fraction      # Exact rational GC(H (+) T^*)
    target_met: bool                 # Whether V_M(s^*) >= Lambda * delta
    g: int
    q: int
    m: int
    n: int
    a_weights: list[int]             # Integer attribute weights (a_1, ..., a_n)
    W: int                           # Weight sum W = sum_j a_j
    Lambda: int                      # Common integer scale 2 * g * m * comb(q, 2) * W (Eq. 30)
    L_required: int                  # Exact integer threshold ceil(Lambda * delta) (Eq. 36)
    Y_star: int                      # Optimal scaled gain V_M(s^*)
    Y_max: int                       # Maximum attainable scaled gain max_{0 <= s <= P} V_M(s)
    tau: int | None                  # Gain slack allowance V_M(s^*) - L when target_met else None (Eq. 36)
    P: int                           # Effective step budget P (Eq. 28)
    R: int                           # Number of active endpoint vectors 2|V|
    M: int                           # Number of nontrivial boundaries M <= Rq
    boundaries: list[GradeBoundaryData]
    V_table: np.ndarray | list[list[int | None]]  # Forward table V_b(s) of shape (M+1, P+1)
    unreachable_sentinel: int | None
    runtime_ms: float


def scan_nontrivial_boundaries(
    h: np.ndarray, a_weights: Sequence[int], g: int
) -> tuple[list[GradeBoundaryData], int, int]:
    """Algorithm 1 Lines 1 & 3 + Proposition 3 Proof:
    Scan mnq assessments to find V, sort active vectors by grade then expert index in O(Rq log q),
    and merge occupied grades k with k-1 in O(Rq) without scanning empty grades (independent of g).

    Returns (boundaries, scaled_initial_discrepancy_D0, active_vector_count_R).
    """
    q, m, n, _ = h.shape
    ranks = 2 * np.arange(1, q + 1, dtype=int) - q - 1  # (2e - q - 1) for e = 1..q
    boundaries: list[GradeBoundaryData] = []
    D0 = 0
    R = 0

    for i in range(m):
        for j in range(n):
            cell = h[:, i, j, :]
            if np.all(cell == cell[0]):
                continue
            aj = int(a_weights[j])
            for sigma in (0, 1):
                R += 1
                vec = cell[:, sigma]
                # Stable sort orders by grade k and breaks ties by increasing expert index 0..q-1
                order = np.argsort(vec, kind="stable")
                sorted_vals = vec[order]
                phi_v = sum(int(r_c) * int(v_c) for r_c, v_c in zip(ranks, sorted_vals))
                D0 += aj * phi_v

                # Group consecutive identical grades
                occ_grades: list[int] = []
                occ_experts: dict[int, tuple[int, ...]] = {}
                occ_cum: dict[int, int] = {}
                start = 0
                while start < q:
                    grade_k = int(sorted_vals[start])
                    end = start + 1
                    while end < q and int(sorted_vals[end]) == grade_k:
                        end += 1
                    occ_grades.append(grade_k)
                    occ_experts[grade_k] = tuple(int(x) for x in order[start:end])
                    occ_cum[grade_k] = end
                    start = end

                # Merge sorted list of occupied grades k with k - 1, keeping indices in [0, g - 1]
                list_a = [k for k in occ_grades if 0 <= k <= g - 1]
                list_b = [k - 1 for k in occ_grades if 0 <= k - 1 <= g - 1]
                cand_h: list[int] = []
                pa = pb = 0
                while pa < len(list_a) or pb < len(list_b):
                    if pb >= len(list_b) or (pa < len(list_a) and list_a[pa] <= list_b[pb]):
                        val = list_a[pa]
                        pa += 1
                    else:
                        val = list_b[pb]
                        pb += 1
                    if not cand_h or cand_h[-1] != val:
                        cand_h.append(val)

                # Linear scan for cumulative counts N_{vh} and choice sets Z_{vh} (Eq. 24)
                ptr = 0
                N_vh = 0
                nonzero_choices_for_v = 0
                for h_bnd in cand_h:
                    while ptr < len(occ_grades) and occ_grades[ptr] <= h_bnd:
                        N_vh = occ_cum[occ_grades[ptr]]
                        ptr += 1
                    exps_low = occ_experts.get(h_bnd, ())
                    exps_high = occ_experts.get(h_bnd + 1, ())
                    n_low = len(exps_low)
                    n_high = len(exps_high)

                    choices_list = [0]
                    f_vals = {0: 0}
                    y_vals = {0: 0}
                    # Downward moves z = -p (p in 1..n_high) and upward moves z = +p (p in 1..n_low)
                    for z in range(-n_high, n_low + 1):
                        if z == 0:
                            continue
                        fz = z * (q - 2 * N_vh + z)
                        if fz > 0:
                            choices_list.append(z)
                            f_vals[z] = fz
                            y_vals[z] = aj * fz

                    if len(choices_list) > 1:
                        nonzero_choices_for_v += len(choices_list) - 1
                        boundaries.append(
                            GradeBoundaryData(
                                b_index=len(boundaries) + 1,
                                alternative=i,
                                attribute=j,
                                endpoint_type=sigma,
                                grade_h=h_bnd,
                                weight_int=aj,
                                N_vh=N_vh,
                                choices=tuple(sorted(choices_list)),
                                f_values=f_vals,
                                y_values=y_vals,
                                max_step=max(abs(z) for z in choices_list),
                                experts_at_h=exps_low,
                                experts_at_h1=exps_high,
                            )
                        )
                # Lemma 2 invariant (Eq. 25): sum_{h=0}^{g-1} (|Z_{vh}| - 1) <= q
                assert nonzero_choices_for_v <= q

    assert len(boundaries) <= R * q
    assert sum(len(b.choices) for b in boundaries) <= 2 * R * q
    return boundaries, D0, R


def recover_plan_from_boundary_choices(
    h: np.ndarray, boundaries: Sequence[GradeBoundaryData], z_choices: Sequence[int], g: int
) -> tuple[list[RevisionAction], np.ndarray, np.ndarray]:
    """Section 4.3 (Algorithm 1 Line 12):
    At each source grade, choose the requested number of experts in increasing index order,
    apply all shifts simultaneously to form Y, apply order recovery R(l', r') = (min, max),
    and collect changed assessments in T^*.
    """
    relaxed = h.copy()
    for b, z in zip(boundaries, z_choices):
        if z > 0:
            exps = b.experts_at_h[:z]
            relaxed[list(exps), b.alternative, b.attribute, b.endpoint_type] += 1
        elif z < 0:
            exps = b.experts_at_h1[:-z]
            relaxed[list(exps), b.alternative, b.attribute, b.endpoint_type] -= 1

    # Order recovery mapping R(l', r') = (min{l', r'}, max{l', r'}) (Eq. 22)
    recovered = np.sort(relaxed, axis=-1)
    plan = extract_plan(h, recovered, g=g)
    return plan, recovered, relaxed


def solve_grade_boundary_dp(
    h: np.ndarray,
    weights: Sequence[int | float | str | Fraction],
    g: int,
    budget: int | float | str | Fraction,
    gc_star: int | float | str | Fraction,
) -> GradeBoundaryResult:
    """Algorithm 1: Exact feedback for one round via Grade-Boundary Dynamic Programming."""
    t0 = perf_counter()
    arr = validate_hflts_matrix(h, g)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    g = int(g)
    if len(a_int) != n or to_exact_fraction(budget) < 0:
        raise ValueError("Require n weights and a non-negative budget")
    Lambda = 2 * g * m * comb(q, 2) * W

    boundaries, D0, R = scan_nontrivial_boundaries(arr, a_int, g)
    initial_gc_exact = Fraction(Lambda - D0, Lambda)

    # Exact rational threshold test without rounding (Proposition 3 proof)
    gc_target_frac = to_exact_fraction(gc_star)
    if not (0 < gc_target_frac <= 1):
        raise ValueError(f"Consensus target GC* must lie in (0, 1], got {gc_star}.")
    p_star, q_star = gc_target_frac.numerator, gc_target_frac.denominator
    # Lambda * delta = (p_star * Lambda - q_star * (Lambda - D0)) / q_star
    scaled_delta_num = p_star * Lambda - q_star * (Lambda - D0)

    if scaled_delta_num <= 0:
        # Line 2: delta <= 0 -> return (empty, 0, 0, met)
        V_trivial = np.zeros((1, 1), dtype=np.int64)
        return GradeBoundaryResult(
            plan=[],
            revised_matrix=arr.copy(),
            relaxed_matrix=arr.copy(),
            boundary_choices=[],
            s_star=0,
            cost=0.0,
            cost_exact=Fraction(0, 1),
            gain=0.0,
            gain_exact=Fraction(0, 1),
            initial_gc_exact=initial_gc_exact,
            terminal_gc_exact=initial_gc_exact,
            target_met=True,
            g=g,
            q=q,
            m=m,
            n=n,
            a_weights=a_int,
            W=W,
            Lambda=Lambda,
            L_required=0,
            Y_star=0,
            Y_max=0,
            tau=0,
            P=0,
            R=R,
            M=0,
            boundaries=[],
            V_table=V_trivial,
            unreachable_sentinel=-(10**18),
            runtime_ms=1000.0 * (perf_counter() - t0),
        )

    L_required = (scaled_delta_num + q_star - 1) // q_star

    # Exact budget step cap P (Eq. 28 & Proposition 3 proof: compare d * s <= 2 * g * c)
    B_frac = to_exact_fraction(budget)
    if B_frac < 0:
        raise ValueError(f"Budget B must be non-negative, got {budget}.")
    S_max = sum(b.max_step for b in boundaries)
    c_num, d_den = B_frac.numerator, B_frac.denominator
    P = 0
    while P < S_max and d_den * (P + 1) <= 2 * g * c_num:
        P += 1

    M = len(boundaries)
    use_int64 = Lambda < 10**15

    if use_int64:
        neg_inf = -(10**18)
        V = np.full((M + 1, P + 1), neg_inf, dtype=np.int64)
        V[0, 0] = 0

        # Lines 5-8: Forward dynamic programming over nontrivial grade boundaries
        for idx, b in enumerate(boundaries, start=1):
            prev = V[idx - 1]
            curr = V[idx]
            for z in b.choices:
                step = abs(z)
                if step > P:
                    continue
                yz = b.y_values[z]
                src = prev[: P + 1 - step]
                valid = src > neg_inf // 2
                if np.any(valid):
                    cand = np.where(valid, src + yz, neg_inf)
                    np.maximum(curr[step:], cand, out=curr[step:])

        V_M = V[M]
        Y_max = int(V_M.max())
        target_met = Y_max >= L_required
        if target_met:
            s_star = int(np.flatnonzero(V_M >= L_required)[0])
        else:
            s_star = int(np.flatnonzero(V_M == Y_max)[0])
        Y_star = int(V_M[s_star])

        # Lines 10-11: Backtrack from (M, s^*) through maximizing choices
        s = s_star
        z_star = [0] * M
        for idx in range(M, 0, -1):
            b = boundaries[idx - 1]
            target_val = int(V[idx, s])
            chosen_z = None
            for z in b.choices:
                step = abs(z)
                if step <= s and V[idx - 1, s - step] > neg_inf // 2:
                    if int(V[idx - 1, s - step]) + b.y_values[z] == target_val:
                        chosen_z = z
                        break
            assert chosen_z is not None
            z_star[idx - 1] = chosen_z
            s -= abs(chosen_z)
        assert s == 0
        sentinel_out: int | None = neg_inf
        V_out: np.ndarray | list[list[int | None]] = V
    else:
        # Arbitrary-precision Python integer table for huge rational denominators (e.g., Theorem 3)
        V_py: list[list[int | None]] = [[None] * (P + 1) for _ in range(M + 1)]
        V_py[0][0] = 0
        for idx, b in enumerate(boundaries, start=1):
            prev_row = V_py[idx - 1]
            curr_row = V_py[idx]
            for s_prev, val_prev in enumerate(prev_row):
                if val_prev is None:
                    continue
                for z in b.choices:
                    t_next = s_prev + abs(z)
                    if t_next > P:
                        continue
                    cand_val = val_prev + b.y_values[z]
                    old_val = curr_row[t_next]
                    if old_val is None or cand_val > old_val:
                        curr_row[t_next] = cand_val

        last_row = V_py[M]
        Y_max = max(v for v in last_row if v is not None)
        target_met = Y_max >= L_required
        if target_met:
            s_star = next(s_i for s_i, v in enumerate(last_row) if v is not None and v >= L_required)
        else:
            s_star = next(s_i for s_i, v in enumerate(last_row) if v == Y_max)
        Y_star = int(last_row[s_star])  # type: ignore[arg-type]

        s = s_star
        z_star = [0] * M
        for idx in range(M, 0, -1):
            b = boundaries[idx - 1]
            target_val = V_py[idx][s]
            chosen_z = None
            for z in b.choices:
                step = abs(z)
                if step <= s and V_py[idx - 1][s - step] is not None:
                    if V_py[idx - 1][s - step] + b.y_values[z] == target_val:
                        chosen_z = z
                        break
            assert chosen_z is not None
            z_star[idx - 1] = chosen_z
            s -= abs(chosen_z)
        assert s == 0
        sentinel_out = None
        V_out = V_py

    # Line 12: Assign moves, sort revised pairs, and collect changes in T^*
    plan, revised, relaxed = recover_plan_from_boundary_choices(arr, boundaries, z_star, g)
    # Eq. (34): for the maximizing path, C(T^*) == s^* / (2g) and F(T^*) == V_M(s^*) / Lambda
    assert sum(a.step_count for a in plan) == s_star

    cost_exact = Fraction(s_star, 2 * g)
    gain_exact = Fraction(Y_star, Lambda)
    terminal_gc_exact = initial_gc_exact + gain_exact
    tau = (Y_star - L_required) if target_met else None

    return GradeBoundaryResult(
        plan=plan,
        revised_matrix=revised,
        relaxed_matrix=relaxed,
        boundary_choices=z_star,
        s_star=s_star,
        cost=float(cost_exact),
        cost_exact=cost_exact,
        gain=float(gain_exact),
        gain_exact=gain_exact,
        initial_gc_exact=initial_gc_exact,
        terminal_gc_exact=terminal_gc_exact,
        target_met=target_met,
        g=g,
        q=q,
        m=m,
        n=n,
        a_weights=a_int,
        W=W,
        Lambda=Lambda,
        L_required=L_required,
        Y_star=Y_star,
        Y_max=Y_max,
        tau=tau,
        P=P,
        R=R,
        M=M,
        boundaries=boundaries,
        V_table=V_out,
        unreachable_sentinel=sentinel_out,
        runtime_ms=1000.0 * (perf_counter() - t0),
    )
