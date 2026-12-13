"""Causal feature engineering for turbofan PHM: rolling stats, EMA, slopes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate_time_columns(df: pd.DataFrame) -> None:
    """Ensure required identifier and time-ordering columns exist."""
    missing = [c for c in ("unit_id", "cycle") if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def _causal_rolling_slope(
    df_sorted: pd.DataFrame,
    sensor_cols: list[str],
    window: int,
) -> pd.DataFrame:
    """Compute vectorized causal OLS slope per ``unit_id`` over a trailing ``window``.

    Uses the closed-form OLS identity on unit-initial-centered values ``y' = y - y(t=0)``
    and ``x' = cycle - cycle(t=0)`` (both strictly causal) to prevent catastrophic
    cancellation on large-offset sensors such as core speed ``s9`` (~9,000 rpm).
    Returns ``0.0`` when fewer than 2 observations exist in the window (e.g. cycle 1).
    """
    if window < 2:
        raise ValueError(f"slope_window must be >= 2, got {window}.")

    unit_ids = df_sorted["unit_id"]
    x0 = df_sorted.groupby(unit_ids, sort=False)["cycle"].transform("first")
    x = (df_sorted["cycle"] - x0).astype("float64")
    x2 = x * x

    # Rolling sums for x, x^2, and count n (shared across all sensors)
    x_frame = pd.DataFrame({"unit_id": unit_ids, "x": x, "x2": x2}, index=df_sorted.index)
    x_roll = x_frame.groupby("unit_id", sort=False)[["x", "x2"]].rolling(
        window=window, min_periods=1
    )
    sum_x = x_roll["x"].sum().reset_index(level=0, drop=True)
    sum_x2 = x_roll["x2"].sum().reset_index(level=0, drop=True)
    n = x_roll["x"].count().reset_index(level=0, drop=True)
    den = n * sum_x2 - sum_x * sum_x
    valid = (n >= 2) & (den > 1e-12)

    # Center each sensor by its causal first observation per unit
    y_first = df_sorted.groupby(unit_ids, sort=False)[sensor_cols].transform("first")
    y_centered = df_sorted[sensor_cols].astype("float64") - y_first.astype("float64")
    xy = y_centered.mul(x, axis=0)

    sum_y = (
        y_centered.groupby(unit_ids, sort=False)
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )
    sum_xy = (
        xy.groupby(unit_ids, sort=False)
        .rolling(window=window, min_periods=1)
        .sum()
        .reset_index(level=0, drop=True)
    )

    num = sum_xy.mul(n, axis=0) - sum_y.mul(sum_x, axis=0)
    slopes = num.div(den.where(valid, other=np.nan), axis=0).fillna(0.0)
    slopes.columns = [f"{col}_slope_{window}" for col in sensor_cols]
    return slopes


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: Sequence[str],
    windows: Sequence[int] = (5, 15, 30),
    slope_window: int = 15,
) -> pd.DataFrame:
    """Add strictly causal per-``unit_id`` rolling statistics, EMAs, and linear slopes.

    For each sensor ``s`` in ``sensor_cols`` present in ``df``:
      * ``{s}_roll_mean_{w}``: trailing rolling mean (``min_periods=1``, never centered)
      * ``{s}_roll_std_{w}``: trailing rolling std (``min_periods=1``, ``0.0`` at cycle 1)
      * ``{s}_ema_{w}``: causal exponential moving average (``ewm(span=w, adjust=False)``)
      * ``{s}_slope_{slope_window}``: trailing OLS linear slope (``min_periods=2``, ``0.0`` at
        cycle 1)

    The input DataFrame is never mutated; original row order and index are preserved.
    """
    _validate_time_columns(df)
    active_sensors = [c for c in sensor_cols if c in df.columns]
    if not active_sensors:
        return df.copy()
    if any(w < 1 for w in windows):
        raise ValueError(f"All rolling windows must be >= 1, got {list(windows)}.")

    orig_index = df.index
    df_sorted = df.sort_values(["unit_id", "cycle"], kind="mergesort")
    unit_ids = df_sorted["unit_id"]
    sensor_frame = df_sorted[active_sensors].astype("float64")

    feature_blocks: list[pd.DataFrame] = []
    for w in windows:
        roller = sensor_frame.groupby(unit_ids, sort=False).rolling(window=w, min_periods=1)

        roll_mean = roller.mean().reset_index(level=0, drop=True)
        roll_mean.columns = [f"{c}_roll_mean_{w}" for c in active_sensors]
        feature_blocks.append(roll_mean)

        roll_std = roller.std(ddof=1).fillna(0.0).reset_index(level=0, drop=True)
        roll_std.columns = [f"{c}_roll_std_{w}" for c in active_sensors]
        feature_blocks.append(roll_std)

        ema = (
            sensor_frame.groupby(unit_ids, sort=False)
            .ewm(span=w, adjust=False)
            .mean()
            .reset_index(level=0, drop=True)
        )
        ema.columns = [f"{c}_ema_{w}" for c in active_sensors]
        feature_blocks.append(ema)

    slopes = _causal_rolling_slope(df_sorted, active_sensors, window=slope_window)
    feature_blocks.append(slopes)

    all_new = pd.concat(feature_blocks, axis=1).reindex(orig_index)
    return pd.concat([df, all_new], axis=1)
