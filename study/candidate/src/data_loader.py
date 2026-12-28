"""Data loading, evaluation matrix validation, and exact rational weight normalization."""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from numbers import Integral
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PACKAGE_ROOT / "data"
REF_DIR = PACKAGE_ROOT / "reference_outputs"
RESULTS_DIR = PACKAGE_ROOT / "results"


def to_exact_fraction(value: int | float | str | Fraction) -> Fraction:
    """Convert numeric input to an exact Fraction without binary floating-point artifacts."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        return Fraction(str(float(value)))
    return Fraction(value)


def normalize_rational_weights(
    weights: Sequence[int | float | str | Fraction],
) -> tuple[list[int], int, list[Fraction]]:
    """Normalize positive rational weights w_j = a_j / W with positive integers a_j and W = sum_j a_j.

    Matches Section 4.3 (Eq. 30) and Proposition 3: clears denominators exactly without rounding
    and reduces (a_1, ..., a_n, W) by their greatest common divisor so equal weights yield a_j = 1.
    """
    raw = [to_exact_fraction(w) for w in weights]
    if not raw or any(w <= 0 for w in raw):
        raise ValueError("Attribute weights must be a non-empty sequence of strictly positive rationals.")
    total = sum(raw)
    norm_fracs = [w / total for w in raw]

    common_den = 1
    for f in norm_fracs:
        common_den = lcm(common_den, f.denominator)
    a_int = [int(f * common_den) for f in norm_fracs]

    g_all = 0
    for x in a_int:
        g_all = gcd(g_all, x)
    if g_all > 1:
        a_int = [x // g_all for x in a_int]
        common_den //= g_all

    assert sum(a_int) == common_den
    return a_int, int(common_den), norm_fracs


def validate_hflts_matrix(h: np.ndarray, g: int) -> np.ndarray:
    """Validate shape (q, m, n, 2) and continuous HFLTS bounds 0 <= l <= r <= g."""
    if not isinstance(g, Integral) or isinstance(g, (bool, np.bool_)):
        raise ValueError("g must be an integer.")
    raw = np.asarray(h)
    if raw.dtype.kind not in "iuf" or (
        raw.dtype.kind == "f"
        and (not np.all(np.isfinite(raw)) or np.any(raw != np.trunc(raw)))
    ):
        raise ValueError("Endpoints must be finite integers.")
    if np.any(raw < 0) or np.any(raw > np.iinfo(np.int64).max):
        raise ValueError("Endpoints exceed supported range.")
    arr = np.asarray(h, dtype=np.int64)
    if arr.ndim != 4 or arr.shape[3] != 2:
        raise ValueError(f"Expected HFLTS tensor of shape (q, m, n, 2), got {arr.shape}.")
    if arr.shape[0] < 2 or arr.shape[1] < 1 or arr.shape[2] < 1:
        raise ValueError(f"Require q >= 2, m >= 1, n >= 1; got shape {arr.shape}.")
    if g < 1:
        raise ValueError(f"Require g >= 1, got g={g}.")
    if np.any(arr[..., 0] < 0) or np.any(arr[..., 1] > g) or np.any(arr[..., 0] > arr[..., 1]):
        raise ValueError("Invalid HFLTS endpoints: must satisfy 0 <= l <= r <= g everywhere.")
    return arr


def load_kunshan_case(csv_path: Path | None = None) -> dict:
    """Load the Kunshan 20-expert x 4-alternative x 6-attribute initial HFLTS matrix and equal weights.

    Reads ONLY anonymous initial fields (expert_id, alternative, attribute, initial_l, initial_r).
    """
    src_csv = csv_path if csv_path is not None else (DATA_DIR / "kunshan_evaluations.csv")
    df = pd.read_csv(src_csv).sort_values(["expert_id", "alternative", "attribute"])
    req_cols = {"expert_id", "alternative", "attribute", "initial_l", "initial_r"}
    if not req_cols.issubset(df.columns):
        raise ValueError(f"Kunshan CSV missing required columns: {sorted(req_cols - set(df.columns))}")
    if (
        df.duplicated(["expert_id", "alternative", "attribute"]).any()
        or df.expert_id.isna().any()
        or df.expert_id.nunique() * 24 != len(df)
        or df.expert_id.nunique() != 20
        or set(df.alternative) != {f"X{x}" for x in range(1, 5)}
        or set(df.attribute) != {f"C{x}" for x in range(1, 7)}
    ):
        raise ValueError("Missing, duplicate or unexpected evaluation keys in Kunshan dataset.")
    expert_ids = df["expert_id"].drop_duplicates().tolist()
    initial = validate_hflts_matrix(df[["initial_l", "initial_r"]].to_numpy().reshape(20, 4, 6, 2), g=3)
    shares = np.ones(6, dtype=np.int64)

    return {
        "name": "Kunshan",
        "expert_ids": expert_ids,
        "initial": initial,
        "weights_int": shares,
        "weights_norm": shares / shares.sum(),
        "p": 1,
        "W": 6,
        "g": 3,
        "target": Fraction(97, 100),
        "budget": Fraction(48, 1),
        "budget_units": 288,
        "dataframe": df[["expert_id", "alternative", "attribute", "initial_l", "initial_r"]].copy(),
    }
