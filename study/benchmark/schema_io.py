"""The 61-column result logger for RQ2 through RQ4,
with resumable append-only JSONL checkpointing and exact Fraction formatting.
"""
from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_COLUMNS: tuple[str, ...] = (
    "run_id",
    "environment_id",
    "task_id",
    "method",
    "stage",
    "scope",
    "parent_id",
    "solution_set",
    "i",
    "k",
    "rep",
    "order",
    "status",
    "target_status",
    "target_met",
    "branch",
    "budget",
    "gc_target",
    "initial_gc",
    "terminal_gc",
    "steps",
    "cost",
    "s_star",
    "best_gc",
    "M",
    "P",
    "Y_star",
    "L",
    "tau",
    "n_actions",
    "n_experts",
    "max_person_cost",
    "proxy_gain",
    "real_gain",
    "independent_gain",
    "interaction_gain",
    "recommended_diff",
    "lower",
    "upper",
    "zero_witness",
    "witness_path",
    "checks_passed",
    "time_gb_ms",
    "time_prep_ms",
    "time_solve_ms",
    "time_recover_ms",
    "time_wall_ms",
    "time_total_ms",
    "peak_rss_mib",
    "time_limit_s",
    "states",
    "arcs",
    "allocated_cells",
    "milp_status",
    "milp_gap",
    "milp_bound",
    "p_pair",
    "solver_calls",
    "plan_id",
    "metric_scope",
    "error_log",
)


def fmt_val(v: Any) -> Any:
    """Format values strictly: None -> '' (uncomputed), bool -> 1/0, Fraction -> 'p/q' or 'p'."""
    if v is None or v == "":
        return ""
    if isinstance(v, (bool, np.bool_)):
        return 1 if bool(v) else 0
    if isinstance(v, Fraction):
        return f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    return v


def make_record(**fields: Any) -> dict[str, Any]:
    """Build and validate a 61-column record dict; unknown column names raise KeyError."""
    unknown = set(fields) - set(SCHEMA_COLUMNS)
    if unknown:
        raise KeyError(f"Unknown result_schema columns: {sorted(unknown)}")
    return {col: fmt_val(fields.get(col, "")) for col in SCHEMA_COLUMNS}


class RunLogger:
    """Resumable JSONL + CSV writer indexed by run_id."""

    def __init__(self, jsonl_path: Path, csv_path: Path) -> None:
        self.jsonl_path = jsonl_path
        self.csv_path = csv_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[str, dict[str, Any]] = {}
        if self.jsonl_path.exists():
            with self.jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.records[rec["run_id"]] = rec

    def has_run(self, run_id: str) -> bool:
        return run_id in self.records

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.records.get(run_id)

    def log(self, record: dict[str, Any]) -> None:
        rec = make_record(**record)
        rid = str(rec["run_id"])
        if not rid:
            raise ValueError("run_id cannot be empty.")
        self.records[rid] = rec
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log_many(self, records: Iterable[dict[str, Any]]) -> None:
        batch = []
        for r in records:
            rec = make_record(**r)
            rid = str(rec["run_id"])
            if not rid:
                raise ValueError("run_id cannot be empty.")
            self.records[rid] = rec
            batch.append(rec)
        if batch:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                for rec in batch:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def export_csv(self) -> Path:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(SCHEMA_COLUMNS))
            writer.writeheader()
            for rec in self.records.values():
                writer.writerow({col: rec.get(col, "") for col in SCHEMA_COLUMNS})
        return self.csv_path


def load_protocol_tasks(
    kit_dir: Path, blocks: Iterable[str] | None = None
) -> tuple[list[dict[str, str]], dict[str, np.ndarray]]:
    """Read ONLY protocol/benchmark.csv and inputs/matrices.npz (strictly no _design columns)."""
    bench_csv = kit_dir / "protocol" / "benchmark.csv"
    npz_path = kit_dir / "inputs" / "matrices.npz"
    block_set = set(blocks) if blocks is not None else None

    with bench_csv.open("r", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f) if (block_set is None or r["block"] in block_set)
        ]

    needed_keys = {r["matrix"] for r in rows}
    tensors: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        for k in needed_keys:
            tensors[k] = z[k].astype(int)
    return rows, tensors


def parse_task_inputs(row: dict[str, str], tensors: dict[str, np.ndarray]) -> dict[str, Any]:
    """Convert one protocol/benchmark.csv row into exact solver keyword arguments."""
    return {
        "h": tensors[row["matrix"]].copy(),
        "weights": [int(x) for x in row["weights"].split()],
        "g": int(row["g"]),
        "budget": Fraction(row["B"]),
        "gc_star": Fraction(row["GC_target"]),
    }
