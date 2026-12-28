"""Single-thread environment enforcement, hardware/software provenance, and SHA256 code audit.
Must be imported BEFORE numpy/scipy in every formal benchmark entry point.
"""
from __future__ import annotations

import os

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _var in THREAD_ENV_VARS:
    os.environ[_var] = "1"

import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

BENCHMARK_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK_DIR.parent
DEFAULT_CANDIDATE_DIR = PROJECT_ROOT / "candidate"
DEFAULT_KIT_DIR = PROJECT_ROOT / "kit"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

CORE_SOLVER_FILES = (
    "src/grade_boundary_dp.py",
    "src/metrics_and_attribution.py",
    "src/ranking_certification_dp.py",
    "src/reference_compact_milp.py",
    "src/reference_endpoint_dp.py",
)


def require_assertions_enabled() -> None:
    """Section 6.1 protocol: formal benchmarks and audits must NEVER run with python -O."""
    if not __debug__:
        raise RuntimeError("Assertions are disabled (-O). Run Python with assertions enabled.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def get_cpu_brand_model() -> str:
    """Return exact CPU marketing model string on Windows/Linux/macOS."""
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if name and str(name).strip():
                return str(name).strip()
        except Exception:
            pass
    return platform.processor()


def get_highs_version() -> str:
    """Return exact HiGHS backend version bundled with SciPy."""
    try:
        from scipy.optimize._highspy import _core  # type: ignore[import-not-found]

        if hasattr(_core, "_Highs"):
            return str(_core._Highs().version())
        if hasattr(_core, "HIGHS_VERSION_MAJOR"):
            return f"{_core.HIGHS_VERSION_MAJOR}.{_core.HIGHS_VERSION_MINOR}.{_core.HIGHS_VERSION_PATCH}"
    except Exception:
        pass
    return f"bundled_in_scipy_{scipy.__version__}"


def collect_and_verify_environment(
    candidate_dir: Path = DEFAULT_CANDIDATE_DIR,
    kit_dir: Path = DEFAULT_KIT_DIR,
    out_json: Path | None = None,
) -> dict:
    """Verify single-thread pool limits and record reproducible environment metadata."""
    require_assertions_enabled()
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        for pool in pools:
            if int(pool.get("num_threads", 1)) != 1:
                raise RuntimeError(f"Threadpool limit failed to enforce 1 thread: {pool}")

    cand_hashes = {
        p.relative_to(candidate_dir).as_posix(): sha256_file(p)
        for p in sorted((candidate_dir / "src").glob("*.py"))
    }
    core_hashes = {k: cand_hashes[k] for k in CORE_SOLVER_FILES if k in cand_hashes}
    protocol_hashes = {
        "protocol/benchmark.csv": sha256_file(kit_dir / "protocol" / "benchmark.csv"),
        "inputs/matrices.npz": sha256_file(kit_dir / "inputs" / "matrices.npz"),
    }
    highs_ver = get_highs_version()
    cpu_model = get_cpu_brand_model()
    digest_seed = json.dumps(
        {
            "host": platform.node(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "highs": highs_ver,
            "core_solver_src": core_hashes,
            "matrices_npz": protocol_hashes["inputs/matrices.npz"],
        },
        sort_keys=True,
    ).encode("utf-8")
    env_id = "env_" + hashlib.sha256(digest_seed).hexdigest()[:12]

    vm = psutil.virtual_memory()
    meta = {
        "environment_id": env_id,
        "design_version": "v2-indep (Section 6 pure synthetic; base shares 16 17 19 21 23 24)",
        "os_platform": platform.platform(),
        "cpu_model": cpu_model,
        "processor_id": platform.processor(),
        "machine": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gib": round(vm.total / (1024**3), 3),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "assertions_enabled": bool(__debug__),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "highs_backend": highs_ver,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "psutil": psutil.__version__,
        },
        "thread_env": {k: os.environ.get(k, "") for k in THREAD_ENV_VARS},
        "threadpool_verified_single_thread": pools,
        "candidate_src_sha256": cand_hashes,
        "protocol_sha256": protocol_hashes,
        "schedule_seed": 660002,
        "bootstrap_seed": 660001,
        "time_limits_s": {"opt": 120, "cert": 180},
        "rss_limit_gib_advisory": 8.0,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
