"""Preprocessing: RUL label computation, regime normalization, and sensor pruning."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_train_rul(train_df: pd.DataFrame, r_early: int = 125) -> pd.DataFrame:
    """Attach uncapped and piecewise-linear capped RUL labels to a training DataFrame.

    For each engine ``unit_id``:
      * ``rul_uncapped = max_cycle(unit_id) - cycle`` (reaches 0 at the failure cycle)
      * ``rul = min(rul_uncapped, r_early)`` (piecewise-linear target; flat plateau early in life)
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    out = train_df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    rul_uncapped = (max_cycles - out["cycle"]).astype("int64")
    out["rul_uncapped"] = rul_uncapped
    out["rul"] = np.minimum(rul_uncapped, int(r_early)).astype("int64")
    return out


def _align_test_rul_series(test_df: pd.DataFrame, rul_series: pd.Series) -> pd.Series:
    """Align ``rul_series`` to sorted unique ``unit_id`` values in ``test_df``."""
    unit_ids = np.sort(test_df["unit_id"].unique())
    if len(rul_series) != len(unit_ids):
        raise ValueError(
            f"Length of rul_series ({len(rul_series)}) != test unit count ({len(unit_ids)})."
        )
    if set(rul_series.index) == set(unit_ids):
        aligned = rul_series.loc[unit_ids].astype("int64")
    else:
        aligned = pd.Series(
            rul_series.to_numpy(dtype="int64"),
            index=pd.Index(unit_ids, name="unit_id"),
            name="rul",
        )
    if (aligned < 0).any():
        raise ValueError("Negative RUL values are not allowed.")
    return aligned


def map_test_last_cycle_rul(
    test_df: pd.DataFrame, rul_series: pd.Series, r_early: int = 125
) -> pd.DataFrame:
    """Map each test engine's last observed cycle to its ground-truth RUL from ``RUL_FD00x.txt``.

    Returns a DataFrame sorted by ``unit_id`` with columns:
    ``['unit_id', 'last_cycle', 'rul_uncapped', 'rul']``.
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    aligned = _align_test_rul_series(test_df, rul_series)
    last_cycles = test_df.groupby("unit_id", sort=True)["cycle"].max().astype("int64")
    rul_uncapped = aligned.to_numpy(dtype="int64")
    return pd.DataFrame(
        {
            "unit_id": last_cycles.index.to_numpy(dtype="int64"),
            "last_cycle": last_cycles.to_numpy(dtype="int64"),
            "rul_uncapped": rul_uncapped,
            "rul": np.minimum(rul_uncapped, int(r_early)).astype("int64"),
        }
    )


def add_test_rul_trajectories(
    test_df: pd.DataFrame, rul_series: pd.Series, r_early: int = 125
) -> pd.DataFrame:
    """Reconstruct full per-cycle ground-truth RUL trajectories on ``test_df``.

    For each test engine:
      * ``rul_uncapped = rul_last + (last_cycle - cycle)``
      * ``rul = min(rul_uncapped, r_early)``

    Notes
    -----
    Used **exclusively** for offline evaluation and tracking visualizations (e.g. GIF 03).
    Never pass these columns as model inputs.
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    aligned = _align_test_rul_series(test_df, rul_series)
    out = test_df.copy()
    last_cycles = out.groupby("unit_id")["cycle"].transform("max").astype("int64")
    rul_last = out["unit_id"].map(aligned).astype("int64")
    rul_uncapped = (rul_last + (last_cycles - out["cycle"])).astype("int64")
    out["rul_uncapped"] = rul_uncapped
    out["rul"] = np.minimum(rul_uncapped, int(r_early)).astype("int64")
    return out
