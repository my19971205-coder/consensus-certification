"""Checks shared by the RQ3 and RQ4 solvers."""
from __future__ import annotations
from fractions import Fraction
from typing import Any
import numpy as np


def _max_person_cost(plan: list, g: int) -> Fraction:
    if not plan:
        return Fraction(0, 1)
    by_exp: dict[int, int] = {}
    for a in plan:
        by_exp[a.expert] = by_exp.get(a.expert, 0) + a.step_count
    return Fraction(max(by_exp.values()), 2 * g)


def _check_partial_moves_le_1(h_before: np.ndarray, h_after: np.ndarray) -> bool:
    """Corollary 1 check on recommended plan T^* (independent of g via unique occupied grades)."""
    partial_groups = 0
    _, m, n, _ = h_before.shape
    for i, j in np.ndindex(m, n):
        for sigma in (0, 1):
            old_v = h_before[:, i, j, sigma]
            new_v = h_after[:, i, j, sigma]
            for k in np.unique(old_v):
                at_k = old_v == k
                n_vk = int(at_k.sum())
                p_vk = int((new_v[at_k] != k).sum())
                if 0 < p_vk < n_vk:
                    partial_groups += 1
    return partial_groups <= 1


def _verify_opt_solution(
    cand_src: Any,
    h: np.ndarray,
    w: list[int],
    g: int,
    B: Fraction,
    gc_target: Fraction,
    plan: list,
    rev_mat: np.ndarray,
    steps: int,
    term_gc_exact: Fraction,
    target_met: bool,
    check_corollary1: bool = False,
) -> tuple[bool, dict[str, Any]]:
    apply_plan = cand_src.apply_plan
    plan_cost_exact = cand_src.metrics_and_attribution.plan_cost_exact
    global_consensus_exact = cand_src.metrics_and_attribution.global_consensus_exact
    decompose = cand_src.decompose_plan_interactions

    replayed = apply_plan(h, plan, g)
    if not np.array_equal(replayed, rev_mat):
        return False, {}
    cost_ex = plan_cost_exact(plan, g)
    if cost_ex != Fraction(steps, 2 * g) or cost_ex > B:
        return False, {}
    actual_gc = global_consensus_exact(replayed, w, g)
    if actual_gc != term_gc_exact:
        return False, {}
    if target_met != (actual_gc >= gc_target):
        return False, {}
    dec = decompose(h, plan, w, g)
    if not (dec["all_crossings_same_direction"] and dec["all_used_boundaries_positive_gain"] and dec["all_pairwise_interactions_nonnegative"]):
        return False, dec
    if check_corollary1 and not _check_partial_moves_le_1(h, rev_mat):
        return False, dec
    return True, dec


