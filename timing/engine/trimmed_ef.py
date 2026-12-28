"""Retained Independent Control Algorithm 1: Endpoint Frontier Dynamic Programming.
Constructs single-endpoint non-dominated cost-gain frontiers in O(g q^2) time and solves
the shared-budget allocation over R = 2|V| endpoint vectors.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import comb
from time import perf_counter
from typing import Sequence

import numpy as np

from .data_loader import normalize_rational_weights, to_exact_fraction, validate_hflts_matrix
from .metrics_and_attribution import extract_plan, global_consensus, global_consensus_exact


@lru_cache(maxsize=32)
def _move_counts(q: int) -> tuple[np.ndarray, np.ndarray]:
    up, down = np.triu_indices(q + 1)
    down = q - down
    order = np.lexsort((down, up, up + down))
    return up[order], down[order]


def build_endpoint_frontier(old: np.ndarray, g: int = 3) -> list[tuple[int, int, np.ndarray]]:
    """Non-dominated cost-improvement frontier for a single endpoint vector."""
    q = len(old)
    g = min(g, int(old.max()) + 1)  # local scan limit only
    counts = np.bincount(old, minlength=g + 1)
    up, down = _move_counts(q)
    legal = (up <= q - counts[-1]) & (down <= q - counts[0])
    up, down = up[legal], down[legal]
    gains = np.zeros_like(up)
    left = 0
    for t in range(g):
        below = left
        left += counts[t]
        inc = np.clip(up - below, 0, counts[t])
        dec = np.clip(down - (q - left - counts[t + 1]), 0, counts[t + 1])
        after = left - inc + dec
        gains += left * (q - left) - after * (q - after)
    costs = up + down
    starts = np.r_[0, np.flatnonzero(np.diff(costs)) + 1]
    maxima = np.maximum.reduceat(gains, starts)
    options: list[tuple[int, int, np.ndarray]] = []
    order = np.argsort(old, kind="stable")
    for k in np.flatnonzero(maxima > np.maximum.accumulate(np.r_[-1, maxima[:-1]])):
        start = starts[k]
        stop = starts[k + 1] if k + 1 < len(starts) else len(costs)
        a = start + int(np.argmax(gains[start:stop]))
        new = old.copy()
        new[order[: up[a]]] += 1
        new[order[q - down[a] :]] -= 1
        options.append((int(costs[a]), int(gains[a]), new))
    return options


def solve_endpoint_frontier_dp(
    h: np.ndarray,
    weights: Sequence[int | float | str | Fraction],
    g: int,
    budget: int | float | str | Fraction,
    gc_star: int | float | str | Fraction,
) -> dict:
    """Solve single-round joint feedback optimization via retained Endpoint Frontier DP."""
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
    L_req = (scaled_delta + q_star - 1) // q_star

    active_cells = np.any(arr != arr[:1], axis=(0, 3))
    R = 2 * int(active_cells.sum())
    B_frac = to_exact_fraction(budget)
    cap_steps = min((2 * g * B_frac.numerator) // B_frac.denominator, R * q)

    neg_inf = -(10**18)
    best = np.full(cap_steps + 1, neg_inf, dtype=np.int64)
    best[0] = 0
    stages = []

    for i, j, k in np.ndindex(m, n, 2):
        if not active_cells[i, j]:
            continue
        opts = build_endpoint_frontier(arr[:, i, j, k], g)
        next_best = best.copy()
        parent = np.zeros(cap_steps + 1, dtype=int)
        for cost, gain, _ in opts[1:]:
            if cost > cap_steps:
                continue
            scores = best[:-cost] + int(gain) * int(a_int[j])
            use = (best[:-cost] >= 0) & (scores > next_best[cost:])
            next_best[cost:][use] = scores[use]
            parent[cost:][use] = cost
        stages.append(((i, j, k), parent, {c: v for c, _, v in opts}))
        best = next_best

    hits = np.flatnonzero(best >= L_req)
    target_met = len(hits) > 0
    s_star = int(hits[0] if target_met else np.argmax(best))
    spent = s_star
    new = arr.copy()
    for (i, j, k), parents, options in reversed(stages):
        c = int(parents[spent])
        new[:, i, j, k] = options[c]
        spent -= c
    new.sort(axis=-1)
    assert spent == 0 and int(np.abs(new - arr).sum()) == s_star

    plan = extract_plan(arr, new, g=g)
    gain_exact = Fraction(int(best[s_star]), Lambda)
    term_gc_exact = init_gc + gain_exact
    # The common verifier replays and checks each plan outside the timed call.

    return {
        "s_star": s_star,
        "cost": s_star / (2.0 * g),
        "cost_exact": Fraction(s_star, 2 * g),
        "gain": float(gain_exact),
        "gain_exact": gain_exact,
        "terminal_gc": float(term_gc_exact),
        "terminal_gc_exact": term_gc_exact,
        "target_met": target_met,
        "revised_matrix": new,
        "plan": plan,
        "runtime_ms": 1000.0 * (perf_counter() - t0),
    }
