"""Unit tests for Phase 2 feature engineering: rolling stats, EMA, slopes (T2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pm.config import Config
from turbofan_pm.features import (
    PHYSICAL_INDICATOR_NAMES,
    HealthIndexTransformer,
    add_physical_indicators,
    add_rolling_features,
    compare_health_indices,
)
from turbofan_pm.preprocessing import add_train_rul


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


def test_physical_indicators_formulas_and_finite(synthetic_train: pd.DataFrame) -> None:
    """Verify exact physical indicator formulas, no NaN/Inf, and no constant-sensor ratios."""
    out = add_physical_indicators(synthetic_train)

    for col in PHYSICAL_INDICATOR_NAMES:
        assert col in out.columns
        assert not out[col].isna().any()
        assert np.isfinite(out[col].to_numpy()).all()

    np.testing.assert_allclose(out["hpc_temp_ratio"], synthetic_train["s3"] / synthetic_train["s2"])
    np.testing.assert_allclose(
        out["hot_section_temp_ratio"], synthetic_train["s4"] / synthetic_train["s3"]
    )
    np.testing.assert_allclose(
        out["hpc_pressure_ratio"], synthetic_train["s7"] / synthetic_train["s11"]
    )
    np.testing.assert_allclose(
        out["total_coolant_bleed"], synthetic_train["s20"] + synthetic_train["s21"]
    )
    # Explicitly verify constant-sensor ratios are not created
    for forbidden in ("P30_P2", "T24_T2", "epr_ratio", "lpc_temp_ratio"):
        assert forbidden not in out.columns


def test_physical_indicators_graceful_missing_sensors(synthetic_train: pd.DataFrame) -> None:
    """Indicators whose source sensors are absent are skipped without raising."""
    partial = synthetic_train.drop(columns=["s2", "s21"])
    out = add_physical_indicators(partial)
    assert "hpc_temp_ratio" not in out.columns
    assert "total_coolant_bleed" not in out.columns
    assert "hot_section_temp_ratio" in out.columns
    assert "hpc_pressure_ratio" in out.columns


@pytest.mark.parametrize("method", ["pca", "regression"])
def test_health_index_bounded_positive_rul_corr_and_train_only(
    synthetic_train: pd.DataFrame, method: str
) -> None:
    """HI is bounded in [0, 1], positively correlated with RUL, and fitted on train only."""
    labeled = add_train_rul(synthetic_train, r_early=125)
    train_split = labeled[labeled["unit_id"] <= 3].copy()
    test_split = labeled[labeled["unit_id"] > 3].copy()
    sensors = [f"s{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]

    hi_tf = HealthIndexTransformer(sensor_cols=sensors, method=method, random_state=42)
    train_out = hi_tf.fit_transform(train_split)
    test_out = hi_tf.transform(test_split)

    for df_out in (train_out, test_out):
        hi = df_out["health_index"].to_numpy()
        assert np.isfinite(hi).all()
        assert hi.min() >= 0.0
        assert hi.max() <= 1.0
        corr = float(df_out["health_index"].corr(df_out["rul_uncapped"], method="spearman"))
        assert corr > 0.7, f"Expected strong positive HI–RUL correlation, got {corr:.3f}"

    # Train-only check: modifying test values must not affect fitted scaler or train output
    scaler_mean_before = hi_tf.scaler_.mean_.copy()
    mutated_test = test_split.copy()
    mutated_test[sensors] = mutated_test[sensors] * 3.0 + 50.0
    _ = hi_tf.transform(mutated_test)
    np.testing.assert_array_equal(hi_tf.scaler_.mean_, scaler_mean_before)


def test_pca_health_index_sign_orientation_stability(synthetic_train: pd.DataFrame) -> None:
    """Flipping all sensor signs must produce identical oriented PCA Health Index."""
    labeled = add_train_rul(synthetic_train, r_early=125)
    sensors = ["s2", "s3", "s4", "s11", "s12"]

    flipped = labeled.copy()
    flipped[sensors] = -flipped[sensors]

    hi_orig = HealthIndexTransformer(sensor_cols=sensors, method="pca", random_state=42)
    hi_flip = HealthIndexTransformer(sensor_cols=sensors, method="pca", random_state=42)

    out_orig = hi_orig.fit_transform(labeled)["health_index"].to_numpy()
    out_flip = hi_flip.fit_transform(flipped)["health_index"].to_numpy()
    np.testing.assert_allclose(out_orig, out_flip, atol=1e-10)


def test_compare_health_indices_structure(synthetic_train: pd.DataFrame) -> None:
    """compare_health_indices returns both PCA and regression metrics dicts."""
    labeled = add_train_rul(synthetic_train, r_early=125)
    train_split = labeled[labeled["unit_id"] <= 3].copy()
    test_split = labeled[labeled["unit_id"] > 3].copy()
    sensors = ["s2", "s3", "s4", "s11", "s12"]

    comp = compare_health_indices(train_split, test_split, sensors, selected_method="regression")
    assert comp["selected_method"] == "regression"
    assert set(comp["methods"].keys()) == {"pca", "regression"}
    for m in ("pca", "regression"):
        assert "spearman_rul_uncapped" in comp["methods"][m]["train"]
        assert "spearman_rul_uncapped" in comp["methods"][m]["test_last_cycle"]
