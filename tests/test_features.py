"""Unit tests for Phase 2 feature engineering: rolling stats, EMA, slopes (T2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pm.config import Config
from turbofan_pm.features import add_rolling_features


def test_rolling_features_columns_no_nan_and_cycle1_defaults(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    sensors = ["s2", "s3", "s11"]
    out = add_rolling_features(
        synthetic_train,
        sensor_cols=sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )

    expected_new = []
    for s in sensors:
        for w in cfg.windows:
            expected_new.extend([f"{s}_roll_mean_{w}", f"{s}_roll_std_{w}", f"{s}_ema_{w}"])
        expected_new.append(f"{s}_slope_{cfg.slope_window}")

    for col in expected_new:
        assert col in out.columns
        assert not out[col].isna().any(), f"NaN found in {col}"
        assert np.isfinite(out[col].to_numpy()).all(), f"Non-finite value in {col}"

    # At cycle 1 of every unit: std == 0, slope == 0, mean == ema == raw value
    c1 = out[out["cycle"] == 1]
    for s in sensors:
        assert np.allclose(c1[f"{s}_roll_std_5"], 0.0)
        assert np.allclose(c1[f"{s}_slope_{cfg.slope_window}"], 0.0)
        assert np.allclose(c1[f"{s}_roll_mean_5"], c1[s])
        assert np.allclose(c1[f"{s}_ema_5"], c1[s])


def test_rolling_slope_matches_exact_linear_trend() -> None:
    """Exact OLS slope recovery on synthetic linear ramps with large offsets."""
    n = 40
    cycles = np.arange(1, n + 1, dtype=float)
    df = pd.DataFrame(
        {
            "unit_id": np.concatenate([np.ones(n, dtype=int), np.full(n, 2, dtype=int)]),
            "cycle": np.concatenate([np.arange(1, n + 1), np.arange(1, n + 1)]),
            "s9": np.concatenate([9000.0 + 2.5 * cycles, 9100.0 - 1.25 * cycles]),
        }
    )
    out = add_rolling_features(df, sensor_cols=["s9"], windows=[5], slope_window=15)

    u1 = out[(out["unit_id"] == 1) & (out["cycle"] >= 2)]
    u2 = out[(out["unit_id"] == 2) & (out["cycle"] >= 2)]
    assert np.allclose(u1["s9_slope_15"], 2.5, atol=1e-11)
    assert np.allclose(u2["s9_slope_15"], -1.25, atol=1e-11)


@pytest.mark.parametrize("cutoff_cycle", [1, 5, 15, 30, 50, 95])
def test_rolling_features_strictly_causal_truncation_property(
    synthetic_train: pd.DataFrame, cfg: Config, cutoff_cycle: int
) -> None:
    """Anti-leakage property test: truncating future rows (cycle > k) must not alter cycle <= k."""
    sensors = ["s2", "s3", "s4", "s11", "s12"]
    full = add_rolling_features(
        synthetic_train,
        sensor_cols=sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )

    truncated_input = synthetic_train[synthetic_train["cycle"] <= cutoff_cycle].copy()
    truncated = add_rolling_features(
        truncated_input,
        sensor_cols=sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )

    full_slice = full[full["cycle"] <= cutoff_cycle].reset_index(drop=True)
    trunc_slice = truncated.reset_index(drop=True)

    feature_cols = [c for c in full.columns if c not in synthetic_train.columns]
    assert len(feature_cols) == len(sensors) * (3 * len(cfg.windows) + 1)
    for col in feature_cols:
        np.testing.assert_allclose(
            trunc_slice[col].to_numpy(),
            full_slice[col].to_numpy(),
            rtol=0.0,
            atol=1e-12,
            err_msg=f"Future leakage detected in {col} at cutoff cycle {cutoff_cycle}",
        )
