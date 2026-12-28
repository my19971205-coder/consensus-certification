"""Step 1 Synthetic Correctness & Resource Preflight Gate (Section 6.1):
Strictly independent of any empirical case files (runs even when candidate/data/ is absent):
1. Runs candidate/check_edges.py (edge & large-weight regression assertions).
2. Runs kit/audit_small.py across all 108 V tasks (36 matrices x 3 target regimes: met, hit, miss;
   144 ordered lower/upper bounds and 432 witnesses checked against brute-force interval enumeration).
3. Runs kit/audit_fixtures.py across all 8 targeted deterministic fixtures.
4. Cross-checks the explicit status-returning I-MILP and R-MILP timing drivers on all 108 V rows,
   and runs an out-of-sample synthetic resource precheck (seed=660999) before timing begins.
"""
from __future__ import annotations

from . import env_guard as _env_guard  # noqa: F401 (enforce 1 thread before numpy/scipy)

from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys

from threadpoolctl import threadpool_limits

from .env_guard import (
    DEFAULT_CANDIDATE_DIR,
    DEFAULT_KIT_DIR,
    DEFAULT_RESULTS_DIR,
    collect_and_verify_environment,
    require_assertions_enabled,
)
from .milp_runner import run_i_milp_timed, run_r_milp_timed
from .schema_io import load_protocol_tasks, parse_task_inputs


def _exec_script(script_args: list[str], cwd: Path) -> str:
    res = subprocess.run(
        [sys.executable, *script_args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Validation script {script_args} failed (exit {res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout.strip()


def run_validation_gate(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict:
    """Execute complete Step 1 synthetic correctness & preflight gate."""
    require_assertions_enabled()
    val_out = results_dir / "validation_gate"
    if val_out.exists():
        shutil.rmtree(val_out)
    val_out.mkdir(parents=True, exist_ok=True)

    env_meta = collect_and_verify_environment(
        candidate_dir=candidate_dir,
        kit_dir=kit_dir,
        out_json=results_dir / "environment.json",
    )

    print("[Gate 1/4] Running candidate/check_edges.py (synthetic edge & precision guards)...", flush=True)
    out_edges = _exec_script(["check_edges.py"], candidate_dir)

    print("[Gate 2/4] Running kit/audit_small.py (108 V tasks, 144 bounds, 432 witnesses)...", flush=True)
    v_dir = val_out / "V_audit"
    out_small = _exec_script(
        ["audit_small.py", "--candidate", str(candidate_dir), "--out", str(v_dir)],
        kit_dir,
    )

    print("[Gate 3/4] Running kit/audit_fixtures.py (8 deterministic targeted fixtures)...", flush=True)
    out_fixtures = _exec_script(
        [
            "audit_fixtures.py",
            "--candidate",
            str(candidate_dir),
            "--out",
            str(val_out / "fixtures.csv"),
        ],
        kit_dir,
    )

    print("[Gate 4/4] Cross-checking explicit status-returning I-MILP & R-MILP drivers on 108 V tasks & seed=660999...", flush=True)
    if str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))
    import src as cand_src  # type: ignore[import-not-found]

    v_rows, v_tensors = load_protocol_tasks(kit_dir, blocks=["V"])
    assert len(v_rows) == 108
    checked_v_opt = 0
    checked_v_cert = 0
    with threadpool_limits(limits=1):
        for row in v_rows:
            kw = parse_task_inputs(row, v_tensors)
            gb = cand_src.solve_grade_boundary_dp(**kw)
            im = run_i_milp_timed(
                cand_src, kw["h"], kw["weights"], kw["g"], kw["budget"], kw["gc_star"], time_limit=60.0
            )
            assert im["status"] == "ok"
            assert im["target_met"] == gb.target_met
            assert im["steps"] == gb.s_star
            assert im["terminal_gc_exact"] == gb.terminal_gc_exact
            checked_v_opt += 1

            if row["variant"] == "hit":
                m_cnt = int(row["m"])
                all_pairs = [(a, b) for a in range(m_cnt) for b in range(m_cnt) if a != b]
                rm = run_r_milp_timed(
                    cand_src, kw["h"], kw["weights"], gb.s_star, kw["gc_star"], kw["g"], all_pairs, 60.0
                )
                for pr in rm["pairs"]:
                    assert pr["status"] == "ok"
                    wc = cand_src.certify_pair_weight_class_dp(
                        kw["h"],
                        gb,
                        pr["i"],
                        pr["k"],
                        recover_plan=False,
                        dense_state_limit=0,
                        allow_suffix_pruning=True,
                    )
                    assert pr["lower_exact"] == wc.min_margin_exact
                    checked_v_cert += 1
    assert checked_v_opt == 108 and checked_v_cert == 144

    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from make_design import sample  # type: ignore[import-not-found]

    with threadpool_limits(limits=1):
        h_pre = sample(660999, 50, 4, 6, 1).astype(int)
        w_pre = [16, 17, 19, 21, 23, 24]
        gb_pre = cand_src.solve_grade_boundary_dp(h_pre, w_pre, 3, Fraction(120, 1), Fraction(97, 100))
        ef_pre = cand_src.solve_endpoint_frontier_dp(h_pre, w_pre, 3, Fraction(120, 1), Fraction(97, 100))
        assert gb_pre.s_star == ef_pre["s_star"] and gb_pre.terminal_gc_exact == ef_pre["terminal_gc_exact"]
        if gb_pre.target_met and gb_pre.s_star > 0:
            c_ld = cand_src.certify_pair_backward_dp(h_pre, gb_pre, 0, 1, recover_plan=True)
            c_wc = cand_src.certify_pair_weight_class_dp(
                h_pre, gb_pre, 0, 1, recover_plan=True, dense_state_limit=0, allow_suffix_pruning=True
            )
            assert c_ld.min_margin_exact == c_wc.min_margin_exact

    report = {
        "status": "PASSED",
        "scope": "pure_synthetic_section6_gate",
        "environment_id": env_meta["environment_id"],
        "v_opt_tasks_checked": checked_v_opt,
        "v_ordered_bounds_checked": checked_v_cert,
        "fixtures_checked": 8,
        "logs": {
            "check_edges": out_edges,
            "audit_small": out_small,
            "audit_fixtures": out_fixtures,
        },
    }
    (val_out / "gate_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Gate PASSED] All 108 V tasks, 144 bounds, 432 witnesses, 8 fixtures & MILP drivers verified!", flush=True)
    return report
