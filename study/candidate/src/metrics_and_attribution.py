"""Section 3 & Appendix A: Continuous HFLTS distance, overall consensus GC(H),
plan cost C(T), alternative composite scores Q_i(H), grade-boundary interaction
decomposition (Proposition 1), and subgroup conflict attribution (Appendix A).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb
from typing import Sequence

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from .data_loader import normalize_rational_weights, validate_hflts_matrix


@dataclass(frozen=True)
class RevisionAction:
    """Single admissible assessment revision a = (e, i, j, [l, r] -> [l', r']) (Section 3.2)."""
    expert: int          # 0-based expert index e in {0, ..., q-1}
    alternative: int     # 0-based alternative index i in {0, ..., m-1}
    attribute: int       # 0-based attribute index j in {0, ..., n-1}
    old_l: int
    old_r: int
    new_l: int
    new_r: int

    @property
    def step_count(self) -> int:
        return abs(self.new_l - self.old_l) + abs(self.new_r - self.old_r)

    def cost(self, g: int) -> float:
        return self.step_count / (2.0 * g)

    def cost_fraction(self, g: int) -> Fraction:
        return Fraction(self.step_count, 2 * g)


def valid_terms(g: int = 3) -> np.ndarray:
    """All (g+1)(g+2)/2 valid continuous HFLTS intervals [l, r] with 0 <= l <= r <= g."""
    return np.array([(l, r) for l in range(g + 1) for r in range(l, g + 1)], dtype=int)


def non_consensus_entries(h: np.ndarray) -> list[tuple[int, int]]:
    """Active entry set V = {(i, j) : at least two experts disagree at (i, j)} (Section 3.2)."""
    mask = np.any(h != h[:1], axis=(0, 3))
    return [(int(i), int(j)) for i, j in np.argwhere(mask)]


def endpoint_distance(a: np.ndarray, b: np.ndarray, g: int = 3) -> np.ndarray:
    """Normalized L1 endpoint distance d([l_1, r_1], [l_2, r_2]) = (|l_1-l_2| + |r_1-r_2|) / (2g) (Eq. 1)."""
    return np.abs(np.subtract(a, b)).sum(axis=-1) / (2.0 * g)


def expert_distance_matrix(h: np.ndarray, weights: Sequence, g: int = 3) -> np.ndarray:
    """Inter-expert weighted distance matrix D = [D_ef] (Eq. 2)."""
    q = len(h)
    a_int, W, _ = normalize_rational_weights(weights)
    w_norm = np.asarray(a_int, dtype=float) / float(W)
    mat = np.zeros((q, q), dtype=float)
    for e, f in combinations(range(q), 2):
        d_ef = float((endpoint_distance(h[e], h[f], g) @ w_norm).mean())
        mat[e, f] = mat[f, e] = d_ef
    return mat


def global_consensus_exact(h: np.ndarray, weights: Sequence, g: int = 3) -> Fraction:
    """Exact rational consensus level GC(H) (Eqs. 3 & 13)."""
    arr = validate_hflts_matrix(h, g)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    Lambda = 2 * g * m * comb(q, 2) * W
    ranks = 2 * np.arange(1, q + 1, dtype=int) - q - 1
    total_disp = 0
    for i in range(m):
        for j in range(n):
            aj = a_int[j]
            for sigma in (0, 1):
                sv = np.sort(arr[:, i, j, sigma])
                phi = sum(int(r) * int(v) for r, v in zip(ranks, sv))
                total_disp += aj * phi
    return Fraction(Lambda - total_disp, Lambda)


def global_consensus(h: np.ndarray, weights: Sequence, g: int = 3) -> float:
    """Floating-point consensus level GC(H) in [0, 1] (Eq. 3)."""
    e, f = np.triu_indices(len(h), 1)
    a_int, W, _ = normalize_rational_weights(weights)
    w = np.asarray(a_int, dtype=float)
    total_disp = float((np.abs(h[e] - h[f]).sum(axis=-1) @ w).sum())
    return 1.0 - total_disp / (2.0 * g * len(e) * h.shape[1] * float(W))


def composite_scores_exact(h: np.ndarray, weights: Sequence, g: int = 3) -> list[Fraction]:
    """Exact rational alternative composite scores Q_i(H) (Eq. 21)."""
    arr = np.asarray(h, dtype=int)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    denom = 2 * g * q * W
    scores = []
    for i in range(m):
        num = 0
        for j in range(n):
            endpoint_sum = sum(map(int, arr[:, i, j, :].flat))
            num += a_int[j] * endpoint_sum
        scores.append(Fraction(num, denom))
    return scores


def composite_scores(h: np.ndarray, weights: Sequence, g: int = 3) -> np.ndarray:
    """Floating-point alternative composite scores Q_i(H) in [0, 1] (Eq. 21)."""
    a_int, W, _ = normalize_rational_weights(weights)
    w = np.asarray(a_int, dtype=float)
    return (h.sum(axis=(0, 3)) @ w) / (2.0 * g * len(h) * float(W))


def extract_plan(h_before: np.ndarray, h_after: np.ndarray, g: int = 3) -> list[RevisionAction]:
    """Extract compatible plan T from (H, H_after) and verify admissibility Eqs. (4) & (6)."""
    validate_hflts_matrix(h_before, g)
    validate_hflts_matrix(h_after, g)
    diff = np.abs(h_after - h_before)
    cheb = diff.max(axis=-1)
    if np.any(cheb > 1):
        raise ValueError("Inadmissible revision: endpoint moved by more than 1 grade.")
    active_v = set(non_consensus_entries(h_before))
    plan: list[RevisionAction] = []
    for e, i, j in np.argwhere(cheb == 1):
        if (int(i), int(j)) not in active_v:
            raise ValueError(f"Revision at unanimous entry ({i}, {j}) violates restriction to V.")
        plan.append(
            RevisionAction(
                expert=int(e),
                alternative=int(i),
                attribute=int(j),
                old_l=int(h_before[e, i, j, 0]),
                old_r=int(h_before[e, i, j, 1]),
                new_l=int(h_after[e, i, j, 0]),
                new_r=int(h_after[e, i, j, 1]),
            )
        )
    return plan


def apply_plan(h: np.ndarray, plan: Sequence[RevisionAction], g: int = 3) -> np.ndarray:
    """Apply compatible revision plan T simultaneously to obtain H (+) T (Section 3.2)."""
    out = validate_hflts_matrix(h, g).copy()
    seen: set[tuple[int, int, int]] = set()
    for act in plan:
        key = (act.expert, act.alternative, act.attribute)
        if key in seen:
            raise ValueError(f"Incompatible plan: duplicate revision for (e, i, j) = {key}.")
        seen.add(key)
        cur_l, cur_r = int(out[key][0]), int(out[key][1])
        if (cur_l, cur_r) != (act.old_l, act.old_r):
            raise ValueError(f"Action old endpoints {(act.old_l, act.old_r)} != matrix {(cur_l, cur_r)}.")
        if not (0 <= act.new_l <= act.new_r <= g) or max(abs(act.new_l - cur_l), abs(act.new_r - cur_r)) != 1:
            raise ValueError(f"Action {act} violates Eq. (4) single-step admissibility.")
        out[key] = [act.new_l, act.new_r]
    return out


def plan_cost(plan: Sequence[RevisionAction], g: int = 3) -> float:
    """Total normalized adjustment cost C(T) = sum_{a in T} c_a (Eq. 7)."""
    return sum(a.step_count for a in plan) / (2.0 * g)


def plan_cost_exact(plan: Sequence[RevisionAction], g: int = 3) -> Fraction:
    """Exact rational total cost C(T)."""
    return Fraction(sum(a.step_count for a in plan), 2 * g)


def boundary_crossing_sign(old_val: int, new_val: int, h_bnd: int) -> int:
    """Signed crossing indicator eps_{a, vh} in {+1, -1, 0} at grade boundary (h_bnd, h_bnd+1)."""
    if old_val <= h_bnd < new_val:
        return 1
    if new_val <= h_bnd < old_val:
        return -1
    return 0


def decompose_plan_interactions(
    h: np.ndarray, plan: Sequence[RevisionAction], weights: Sequence, g: int = 3
) -> dict:
    """Verify Proposition 1 (Eqs. 14-16) & Proposition 2 (same-direction crossings & I_ab >= 0)."""
    arr = validate_hflts_matrix(h, g)
    q, m, n, _ = arr.shape
    a_int, W, _ = normalize_rational_weights(weights)
    Lambda = 2 * g * m * comb(q, 2) * W

    # 1. Standalone gains Delta_a (Eq. A.6)
    standalone_scaled: list[int] = []
    for act in plan:
        peers = np.arange(q) != act.expert
        old_pair = np.array([act.old_l, act.old_r])
        new_pair = np.array([act.new_l, act.new_r])
        cell_peers = arr[peers, act.alternative, act.attribute]
        diff_l1 = int(np.abs(cell_peers - old_pair).sum() - np.abs(cell_peers - new_pair).sum())
        standalone_scaled.append(a_int[act.attribute] * diff_l1)

    # 2. Pairwise interactions via boundary crossings (Eq. 16) and direct formula (Eq. A.7)
    by_entry: dict[tuple[int, int], list[int]] = {}
    for idx, act in enumerate(plan):
        by_entry.setdefault((act.alternative, act.attribute), []).append(idx)

    interaction_scaled = 0
    min_pair_interaction = 0
    for (i, j), idxs in by_entry.items():
        aj = a_int[j]
        for pos_a in range(len(idxs)):
            for pos_b in range(pos_a + 1, len(idxs)):
                act_a, act_b = plan[idxs[pos_a]], plan[idxs[pos_b]]
                # Boundary crossing inner product (Eq. 16)
                cross_sum = 0
                for sigma, (oa, na, ob, nb) in enumerate([
                    (act_a.old_l, act_a.new_l, act_b.old_l, act_b.new_l),
                    (act_a.old_r, act_a.new_r, act_b.old_r, act_b.new_r),
                ]):
                    for hb in {oa, oa - 1, ob, ob - 1}:
                        if 0 <= hb <= g - 1:
                            ea = boundary_crossing_sign(oa, na, hb)
                            eb = boundary_crossing_sign(ob, nb, hb)
                            cross_sum += 2 * ea * eb
                i_ab_bnd = aj * cross_sum

                # Direct pairwise cancellation formula (Eq. A.7)
                he, hf = np.array([act_a.old_l, act_a.old_r]), np.array([act_b.old_l, act_b.old_r])
                hne, hnf = np.array([act_a.new_l, act_a.new_r]), np.array([act_b.new_l, act_b.new_r])
                i_ab_dir = aj * int(
                    np.abs(hne - hf).sum() + np.abs(he - hnf).sum()
                    - np.abs(hne - hnf).sum() - np.abs(he - hf).sum()
                )
                assert i_ab_bnd == i_ab_dir
                interaction_scaled += i_ab_bnd
                min_pair_interaction = min(min_pair_interaction, i_ab_bnd)

    # 3. Grade-boundary net crossing sum (first equality of Eq. 15)
    boundary_gain_scaled = 0
    all_same_direction = True
    all_used_positive = True
    for (i, j), idxs in by_entry.items():
        aj = a_int[j]
        for sigma in (0, 1):
            vec = arr[:, i, j, sigma]
            touched_h: set[int] = set()
            for idx in idxs:
                act = plan[idx]
                ov = act.old_l if sigma == 0 else act.old_r
                nv = act.new_l if sigma == 0 else act.new_r
                if ov != nv:
                    touched_h.add(min(ov, nv))
            for hb in sorted(touched_h):
                N_vh = int((vec <= hb).sum())
                up_c = 0
                dn_c = 0
                for idx in idxs:
                    act = plan[idx]
                    ov = act.old_l if sigma == 0 else act.old_r
                    nv = act.new_l if sigma == 0 else act.new_r
                    eps = boundary_crossing_sign(ov, nv, hb)
                    if eps > 0:
                        up_c += 1
                    elif eps < 0:
                        dn_c += 1
                if up_c > 0 and dn_c > 0:
                    all_same_direction = False
                z_vh = up_c - dn_c
                f_vh = z_vh * (q - 2 * N_vh + z_vh)
                if (up_c + dn_c) > 0 and f_vh <= 0:
                    all_used_positive = False
                boundary_gain_scaled += aj * f_vh

    h_after = apply_plan(arr, plan, g)
    realized_exact = global_consensus_exact(h_after, weights, g) - global_consensus_exact(arr, weights, g)
    total_2add_exact = Fraction(sum(standalone_scaled) + interaction_scaled, Lambda)
    total_bnd_exact = Fraction(boundary_gain_scaled, Lambda)
    assert realized_exact == total_2add_exact == total_bnd_exact

    return {
        "num_actions": len(plan),
        "single_endpoint_actions": sum(1 for a in plan if a.step_count == 1),
        "dual_endpoint_actions": sum(1 for a in plan if a.step_count == 2),
        "total_steps": sum(a.step_count for a in plan),
        "standalone_gain": float(Fraction(sum(standalone_scaled), Lambda)),
        "interaction_gain": float(Fraction(interaction_scaled, Lambda)),
        "total_gain": float(realized_exact),
        "standalone_gain_exact": Fraction(sum(standalone_scaled), Lambda),
        "interaction_gain_exact": Fraction(interaction_scaled, Lambda),
        "total_gain_exact": realized_exact,
        "all_crossings_same_direction": all_same_direction,
        "all_used_boundaries_positive_gain": all_used_positive,
        "all_pairwise_interactions_nonnegative": min_pair_interaction >= 0,
    }


def identify_subgroups(h: np.ndarray, weights: Sequence, g: int = 3) -> tuple[np.ndarray, float | None]:
    """Appendix A.1: Average-linkage clustering maximizing mean silhouette over 2 <= K < q."""
    q = len(h)
    if q <= 2 or global_consensus_exact(h, weights, g) == 1:
        return np.arange(q, dtype=int), None
    dist_mat = expert_distance_matrix(h, weights, g)
    tree = linkage(squareform(dist_mat), method="average")
    best_score = -2.0
    best_labels = None
    for k in range(2, q):
        raw_labels = cut_tree(tree, n_clusters=k).ravel()
        score = float(silhouette_score(dist_mat, raw_labels, metric="precomputed"))
        if score > best_score + 1e-15:
            best_score = score
            best_labels = raw_labels
    assert best_labels is not None
    return np.asarray(best_labels, dtype=int), best_score


def multilevel_conflict_decomposition(
    h: np.ndarray, groups: np.ndarray, weights: Sequence, g: int = 3
) -> list[dict]:
    """Appendix A.1 (Eqs. A.1-A.3): Subgroup-alternative-attribute disagreement attribution."""
    q, m, n, _ = h.shape
    a_int, W, _ = normalize_rational_weights(weights)
    w = np.asarray(a_int, dtype=float)
    e, f = np.triu_indices(q, 1)
    total_pairs = len(e)
    rel_pairs = np.sort(np.stack([groups[e], groups[f]], axis=1), axis=1)
    pair_dists = np.abs(h[e] - h[f]).sum(axis=-1) / (2.0 * g)

    units = []
    for ga, gb in np.unique(rel_pairs, axis=0):
        sel = (rel_pairs[:, 0] == ga) & (rel_pairs[:, 1] == gb)
        n_ab = int(sel.sum())
        if n_ab == 0:
            continue
        local_mat = pair_dists[sel].mean(axis=0)
        gamma_mat = local_mat * (n_ab / total_pairs) * (w / (m * float(W)))
        for i, j in np.ndindex(m, n):
            units.append({
                "group_a": int(ga) + 1,
                "group_b": int(gb) + 1,
                "relation_type": "intra" if ga == gb else "inter",
                "n_pairs": n_ab,
                "alternative": f"X{i+1}",
                "attribute": f"C{j+1}",
                "L_u": float(local_mat[i, j]),
                "Gamma_u": float(gamma_mat[i, j]),
            })
    assert abs(sum(u["Gamma_u"] for u in units) - (1.0 - global_consensus(h, weights, g))) < 1e-12
    return units
