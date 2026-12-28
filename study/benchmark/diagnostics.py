"""Separate untimed diagnostic profiler for sub-phase timings, actual visited states,
evaluated arcs, allocated cells, theoretical upper bounds, and peak memory (MiB).

Executed strictly OUTSIDE the formal timed repetitions so main timing (time_wall_ms)
measures pure, uninstrumented candidate solver calls with zero profiling overhead.
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import gc
from math import comb, prod
import threading
from time import perf_counter, sleep
from typing import Any, Sequence

import numpy as np
import psutil


def call_with_wall_timeout(limit_s: float, fn, *args, **kwargs) -> tuple[Any, float]:
    """Execute fn(*args, **kwargs) in-process with a zero-overhead sleeping watchdog timer.
    Raises TimeoutError if execution exceeds limit_s seconds.
    """
    target_tid = threading.get_ident()
    lock = threading.Lock()
    done = False

    def _inject_timeout() -> None:
        with lock:
            if done:
                return
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(target_tid), ctypes.py_object(TimeoutError)
            )

    timer = threading.Timer(limit_s, _inject_timeout)
    timer.daemon = True
    timer.start()
    t0 = perf_counter()
    try:
        res = fn(*args, **kwargs)
        dt_ms = 1000.0 * (perf_counter() - t0)
    finally:
        with lock:
            done = True
        timer.cancel()
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(target_tid), None)
    if dt_ms > limit_s * 1000.0:
        raise TimeoutError(f"Wall-clock limit {limit_s}s exceeded ({dt_ms:.2f} ms)")
    return res, dt_ms


def measure_peak_mib(fn, *args, **kwargs) -> tuple[Any, float, float]:
    """Run fn(*args, **kwargs) under pure 1ms OS process RSS polling (untimed pass only).
    Returns (result, peak_rss_mib, rss_delta_mib) with zero Python bytecode tracing overhead.
    """
    gc.collect()
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    max_rss = rss_before
    stop_evt = threading.Event()

    def _poll_rss() -> None:
        nonlocal max_rss
        while not stop_evt.is_set():
            cur = proc.memory_info().rss
            if cur > max_rss:
                max_rss = cur
            sleep(0.001)

    poller = threading.Thread(target=_poll_rss, daemon=True)
    poller.start()
    try:
        out = fn(*args, **kwargs)
    finally:
        rss_end = proc.memory_info().rss
        if rss_end > max_rss:
            max_rss = rss_end
        stop_evt.set()
        poller.join(timeout=0.2)
    peak_rss_mib = round(max_rss / (1024**2), 4)
    rss_delta_mib = round(max(0, max_rss - rss_before) / (1024**2), 4)
    return out, peak_rss_mib, rss_delta_mib


def profile_gb_opt(cand_mod: Any, h: np.ndarray, weights: Sequence[int], g: int, budget: Fraction, gc_star: Fraction) -> dict[str, Any]:
    """Collect sub-phase breakdown (scan, table fill, backtrack+recovery), states, arcs & memory for GB."""
    validate = cand_mod.data_loader.validate_hflts_matrix
    norm_w = cand_mod.data_loader.normalize_rational_weights
    to_frac = cand_mod.data_loader.to_exact_fraction
    scan_bnd = cand_mod.grade_boundary_dp.scan_nontrivial_boundaries
    recover = cand_mod.grade_boundary_dp.recover_plan_from_boundary_choices

    def _run():
        t0 = perf_counter()
        arr = validate(h, g)
        q, m, n, _ = arr.shape
        a_int, W, _ = norm_w(weights)
        Lambda = 2 * g * m * comb(q, 2) * W
        boundaries, D0, R = scan_bnd(arr, a_int, g)
        t_scan = perf_counter()

        gc_t = to_frac(gc_star)
        scaled_delta = gc_t.numerator * Lambda - gc_t.denominator * (Lambda - D0)
        if scaled_delta <= 0:
            return {
                "branch": "early_exit",
                "time_prep_ms": 1000.0 * (t_scan - t0),
                "time_solve_ms": 0.0,
                "time_recover_ms": 0.0,
                "states": 1,
                "arcs": 0,
                "allocated_cells": 1,
            }

        L_req = (scaled_delta + gc_t.denominator - 1) // gc_t.denominator
        B_f = to_frac(budget)
        S_max = sum(b.max_step for b in boundaries)
        P = min((2 * g * B_f.numerator) // B_f.denominator, S_max)
        M = len(boundaries)
        neg_inf = -(10**18)
        V = np.full((M + 1, P + 1), neg_inf, dtype=np.int64)
        V[0, 0] = 0
        arcs = 0
        for idx, b in enumerate(boundaries, start=1):
            prev = V[idx - 1]
            curr = V[idx]
            for z in b.choices:
                step = abs(z)
                if step > P:
                    continue
                src = prev[: P + 1 - step]
                valid = src > (neg_inf // 2)
                n_val = int(valid.sum())
                if n_val:
                    arcs += n_val
                    cand = np.where(valid, src + b.y_values[z], neg_inf)
                    np.maximum(curr[step:], cand, out=curr[step:])
        V_M = V[M]
        Y_max = int(V_M.max())
        s_star = int(np.flatnonzero(V_M >= L_req)[0]) if Y_max >= L_req else int(np.flatnonzero(V_M == Y_max)[0])
        states = int((V > (neg_inf // 2)).sum())
        t_fill = perf_counter()

        s = s_star
        z_star = [0] * M
        for idx in range(M, 0, -1):
            b = boundaries[idx - 1]
            tv = int(V[idx, s])
            for z in b.choices:
                step = abs(z)
                if step <= s and V[idx - 1, s - step] > (neg_inf // 2):
                    if int(V[idx - 1, s - step]) + b.y_values[z] == tv:
                        z_star[idx - 1] = z
                        s -= step
                        break
        recover(arr, boundaries, z_star, g)
        t_rec = perf_counter()
        return {
            "branch": "int64_dp" if Lambda < 10**15 else "pyint_dp",
            "time_prep_ms": 1000.0 * (t_scan - t0),
            "time_solve_ms": 1000.0 * (t_fill - t_scan),
            "time_recover_ms": 1000.0 * (t_rec - t_fill),
            "states": states,
            "arcs": arcs,
            "allocated_cells": (M + 1) * (P + 1),
        }

    info, peak_mib, delta_mib = measure_peak_mib(_run)
    info["peak_rss_mib"] = peak_mib
    info["rss_delta_mib"] = delta_mib
    return info


def profile_ef_opt(cand_mod: Any, h: np.ndarray, weights: Sequence[int], g: int, budget: Fraction, gc_star: Fraction) -> dict[str, Any]:
    """Collect sub-phase breakdown (frontier build, knapsack DP, recovery), states, arcs & memory for EF."""
    validate = cand_mod.data_loader.validate_hflts_matrix
    norm_w = cand_mod.data_loader.normalize_rational_weights
    to_frac = cand_mod.data_loader.to_exact_fraction
    gc_exact = cand_mod.metrics_and_attribution.global_consensus_exact
    extract = cand_mod.metrics_and_attribution.extract_plan
    build_front = cand_mod.reference_endpoint_dp.build_endpoint_frontier
    move_counts = cand_mod.reference_endpoint_dp._move_counts

    def _run():
        move_counts.cache_clear()
        t0 = perf_counter()
        arr = validate(h, g)
        q, m, n, _ = arr.shape
        a_int, W, _ = norm_w(weights)
        Lambda = 2 * g * m * comb(q, 2) * W
        init_gc = gc_exact(arr, a_int, g)
        D0 = int((1 - init_gc) * Lambda)
        gc_t = to_frac(gc_star)
        scaled_delta = gc_t.numerator * Lambda - gc_t.denominator * (Lambda - D0)
        if scaled_delta <= 0:
            t1 = perf_counter()
            return {
                "branch": "early_exit",
                "time_prep_ms": 1000.0 * (t1 - t0),
                "time_solve_ms": 0.0,
                "time_recover_ms": 0.0,
                "states": 1,
                "arcs": 0,
                "allocated_cells": 1,
            }
        L_req = (scaled_delta + gc_t.denominator - 1) // gc_t.denominator
        active_cells = np.any(arr != arr[:1], axis=(0, 3))
        R = 2 * int(active_cells.sum())
        B_f = to_frac(budget)
        cap_steps = min((2 * g * B_f.numerator) // B_f.denominator, R * q)

        # Phase 1: Frontier generation across R active endpoint vectors
        frontiers = []
        for i, j, k in np.ndindex(m, n, 2):
            if active_cells[i, j]:
                frontiers.append(((i, j, k), build_front(arr[:, i, j, k], g)))
        t_front = perf_counter()

        # Phase 2: Shared-budget knapsack DP across R stages
        neg_inf = -(10**18)
        best = np.full(cap_steps + 1, neg_inf, dtype=np.int64)
        best[0] = 0
        stages = []
        states = 1
        arcs = 0
        for (i, j, k), opts in frontiers:
            next_best = best.copy()
            parent = np.zeros(cap_steps + 1, dtype=int)
            for cost, gain, _ in opts[1:]:
                if cost > cap_steps:
                    continue
                valid_prev = best[:-cost] >= 0
                n_val = int(valid_prev.sum())
                arcs += n_val
                scores = best[:-cost] + int(gain) * int(a_int[j])
                use = valid_prev & (scores > next_best[cost:])
                next_best[cost:][use] = scores[use]
                parent[cost:][use] = cost
            states += int((next_best >= 0).sum())
            stages.append(((i, j, k), parent, {c: v for c, _, v in opts}))
            best = next_best

        hits = np.flatnonzero(best >= L_req)
        s_star = int(hits[0] if len(hits) else np.argmax(best))
        t_dp = perf_counter()

        # Phase 3: Backtracking & order recovery
        spent = s_star
        new = arr.copy()
        for (i, j, k), parents, options in reversed(stages):
            c = int(parents[spent])
            new[:, i, j, k] = options[c]
            spent -= c
        new.sort(axis=-1)
        extract(arr, new, g=g)
        t_rec = perf_counter()
        return {
            "branch": "int64_frontier_dp",
            "time_prep_ms": 1000.0 * (t_front - t0),
            "time_solve_ms": 1000.0 * (t_dp - t_front),
            "time_recover_ms": 1000.0 * (t_rec - t_dp),
            "states": states,
            "arcs": arcs,
            "allocated_cells": (R + 1) * (cap_steps + 1),
        }

    info, peak_mib, delta_mib = measure_peak_mib(_run)
    info["peak_rss_mib"] = peak_mib
    info["rss_delta_mib"] = delta_mib
    return info


def profile_ld_cert(cand_mod: Any, h: np.ndarray, gb_res: Any, i0: int, k0: int) -> dict[str, Any]:
    """Collect visited states, evaluated arcs, allocated trace cells, single-layer bound & peak memory for LD."""
    build_graph = cand_mod.ranking_certification_dp.build_backward_loss_graph
    cert_bwd = cand_mod.ranking_certification_dp.certify_pair_backward_dp

    s_star = gb_res.s_star
    tau = int(gb_res.tau or 0)
    M = gb_res.M
    single_layer_cells = (s_star + 1) * (tau + 1)
    trace_cells = M * single_layer_cells

    def _run():
        t0 = perf_counter()
        graph = build_graph(gb_res)
        t1 = perf_counter()
        cert = cert_bwd(h, gb_res, i0, k0, recover_plan=True, graph=graph)
        t2 = perf_counter()

        # Count exact finite reachable (b, t, d) states and valid (t, d) -> (s, e) transitions
        reach_next = np.zeros((s_star + 1, tau + 1), dtype=bool)
        reach_next[s_star, 0] = True
        visited_states = 1
        evaluated_arcs = 0
        for b_idx in range(M, 0, -1):
            reach_prev = np.zeros((s_star + 1, tau + 1), dtype=bool)
            for arc in graph.layer_arcs[b_idx - 1]:
                active_d = reach_next[arc.t, : arc.max_d + 1]
                cnt = int(active_d.sum())
                if cnt:
                    evaluated_arcs += cnt
                    reach_prev[arc.s, arc.lam : arc.lam + arc.max_d + 1] |= active_d
            visited_states += int(reach_prev.sum())
            reach_next = reach_prev
        del cert, graph
        return {
            "time_prep_ms": 1000.0 * (t1 - t0),
            "time_solve_ms": 1000.0 * (t2 - t1),
            "time_recover_ms": 0.0,
            "states": visited_states,
            "arcs": evaluated_arcs,
            "allocated_cells": trace_cells,
            "theoretical_layer_cells": single_layer_cells,
        }

    info, peak_mib, delta_mib = measure_peak_mib(_run)
    info["peak_rss_mib"] = peak_mib
    info["rss_delta_mib"] = delta_mib
    gc.collect()
    return info


def profile_wc_cert(
    cand_mod: Any,
    h: np.ndarray,
    gb_res: Any,
    i0: int,
    k0: int,
    dense_state_limit: int,
    allow_suffix_pruning: bool,
) -> dict[str, Any]:
    """Collect visited states, evaluated arcs, allocated cells, theoretical upper bound & peak memory for WC/WC-U/WC-D."""
    recover = cand_mod.grade_boundary_dp.recover_plan_from_boundary_choices

    alphas = sorted(set(gb_res.a_weights))
    p = len(alphas)
    class_of_attr = [alphas.index(aj) for aj in gb_res.a_weights]
    n_u = [sum(1 for u in class_of_attr if u == cls_idx) for cls_idx in range(p)]
    H_u = [min(gb_res.s_star, 4 * gb_res.q * nu) for nu in n_u]
    widths = [2 * hu + 1 for hu in H_u]
    s_star = gb_res.s_star
    L = gb_res.L_required
    M = gb_res.M
    theoretical_layer_ub = (s_star + 1) * prod(widths)
    is_dense = (p == 1 and theoretical_layer_ub <= dense_state_limit)

    def _run():
        t0 = perf_counter()
        neg_inf = -(10**18)
        if is_dense:
            H0 = H_u[0]
            width = widths[0]
            A = np.full((s_star + 1, width), neg_inf, dtype=np.int64)
            A[0, H0] = 0
            pred_z = []
            t_prep = perf_counter()
            states = 1
            arcs = 0
            for bnd in gb_res.boundaries:
                sig = int(bnd.alternative == i0) - int(bnd.alternative == k0)
                A_next = np.full_like(A, neg_inf)
                pz = np.zeros((s_star + 1, width), dtype=np.int32)
                for z in bnd.choices:
                    step = abs(z)
                    if step > s_star:
                        continue
                    dh = sig * z
                    src_s = slice(0, s_star + 1 - step)
                    dst_s = slice(step, s_star + 1)
                    if dh >= 0:
                        src_h, dst_h = slice(0, width - dh), slice(dh, width)
                    else:
                        src_h, dst_h = slice(-dh, width), slice(0, width + dh)
                    sub = A[src_s, src_h]
                    valid = sub > (neg_inf // 2)
                    cnt = int(valid.sum())
                    if not cnt:
                        continue
                    arcs += cnt
                    cand = np.where(valid, sub + bnd.y_values[z], neg_inf)
                    dest = A_next[dst_s, dst_h]
                    better = cand > dest
                    if np.any(better):
                        dest[better] = cand[better]
                        pz[dst_s, dst_h][better] = z
                pred_z.append(pz)
                A = A_next
                states += int((A > (neg_inf // 2)).sum())
            qualifying_cols = np.flatnonzero(A[s_star] >= L)
            best_col = int(min(qualifying_cols, key=lambda col: alphas[0] * (int(col) - H0)))
            t_solve = perf_counter()

            cur_s, cur_col = s_star, best_col
            z_rev = []
            for b_idx in range(M - 1, -1, -1):
                bnd = gb_res.boundaries[b_idx]
                sig = int(bnd.alternative == i0) - int(bnd.alternative == k0)
                zb = int(pred_z[b_idx][cur_s, cur_col])
                z_rev.append(zb)
                cur_s -= abs(zb)
                cur_col -= sig * zb
            recover(h, gb_res.boundaries, list(reversed(z_rev)), gb_res.g)
            t_rec = perf_counter()
            alloc_cells = (M + 2) * (s_star + 1) * width
            branch_name = "dense_p1"
        else:
            wide_u = gb_res.Lambda >= 10**15
            U = np.full((M + 1, s_star + 1), neg_inf, dtype=object if wide_u else np.int64)
            if allow_suffix_pruning:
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
            t_prep = perf_counter()

            zero_h = (0,) * p
            layer = {(0, zero_h): 0}
            back_ptrs = []
            states = 1
            arcs = 0
            for idx, bnd in enumerate(gb_res.boundaries):
                sig = int(bnd.alternative == i0) - int(bnd.alternative == k0)
                u_cls = class_of_attr[bnd.attribute]
                U_rem = U[idx + 1]
                nxt_layer = {}
                ptrs_b = {}
                for (s_val, h_vec), gain in layer.items():
                    for z in bnd.choices:
                        t_val = s_val + abs(z)
                        if t_val > s_star:
                            continue
                        arcs += 1
                        new_gain = gain + bnd.y_values[z]
                        if allow_suffix_pruning:
                            rem_max = int(U_rem[s_star - t_val])
                            if rem_max <= (neg_inf // 2) or new_gain + rem_max < L:
                                continue
                        if sig == 0 or z == 0:
                            h_new = h_vec
                        else:
                            hv = h_vec[u_cls] + sig * z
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

            qualifying = [
                (sum(alphas[u] * h_vec[u] for u in range(p)), h_vec)
                for (s_val, h_vec), gain in layer.items()
                if s_val == s_star and gain >= L
            ]
            _, best_h_vec = min(qualifying, key=lambda item: item[0])
            t_solve = perf_counter()

            cur_s, cur_h = s_star, best_h_vec
            z_rev = []
            for b_idx in range(M - 1, -1, -1):
                zb, prev_h = back_ptrs[b_idx][(cur_s, cur_h)]
                z_rev.append(zb)
                cur_s -= abs(zb)
                cur_h = prev_h
            recover(h, gb_res.boundaries, list(reversed(z_rev)), gb_res.g)
            t_rec = perf_counter()
            alloc_cells = states + ((M + 1) * (s_star + 1) if allow_suffix_pruning else 0)
            branch_name = "sparse_pruned" if allow_suffix_pruning else "sparse_unpruned"

        return {
            "branch": branch_name,
            "time_prep_ms": 1000.0 * (t_prep - t0),
            "time_solve_ms": 1000.0 * (t_solve - t_prep),
            "time_recover_ms": 1000.0 * (t_rec - t_solve),
            "states": states,
            "arcs": arcs,
            "allocated_cells": alloc_cells,
            "theoretical_layer_cells": theoretical_layer_ub,
        }

    info, peak_mib, delta_mib = measure_peak_mib(_run)
    info["peak_rss_mib"] = peak_mib
    info["rss_delta_mib"] = delta_mib
    gc.collect()
    return info
