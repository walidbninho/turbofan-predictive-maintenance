"""Unit tests for multi-regime benchmark & KMeans regime normalization (Stretch S1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from turbofan_pm.benchmark import (
    plot_multiregime_benchmark,
    prepare_subset_features,
)
from turbofan_pm.config import Config
from turbofan_pm.models import get_feature_columns

REGIME_CENTERS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 100.0),
    (10.0, 0.25, 100.0),
    (20.0, 0.70, 100.0),
    (25.0, 0.62, 60.0),
    (35.0, 0.84, 100.0),
    (42.0, 0.84, 100.0),
)


def _make_synthetic_multiregime(
    columns: list[str],
    n_units: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a 6-regime synthetic C-MAPSS DataFrame with large regime-induced sensor shifts."""
    rng = np.random.default_rng(seed)
    sensors = [c for c in columns if c.startswith("s")]
    const_within_regime = {"s1", "s18", "s19"}
    frames: list[pd.DataFrame] = []

    for unit in range(1, n_units + 1):
        life = int(rng.integers(140, 200))
        cycle = np.arange(1, life + 1)
        wear = np.exp((cycle - life) / 35.0)
        regime_ids = rng.integers(0, len(REGIME_CENTERS), size=life)

        op1 = np.array([REGIME_CENTERS[r][0] for r in regime_ids]) + rng.normal(0.0, 0.02, life)
        op2 = np.array([REGIME_CENTERS[r][1] for r in regime_ids]) + rng.normal(0.0, 0.002, life)
        op3 = np.array([REGIME_CENTERS[r][2] for r in regime_ids])

        data: dict[str, np.ndarray] = {
            "unit_id": np.full(life, unit),
            "cycle": cycle,
            "op_setting_1": op1,
            "op_setting_2": op2,
            "op_setting_3": op3,
        }
        for i, s in enumerate(sensors):
            base = 500.0 + 15.0 * i
            regime_shift = 40.0 * regime_ids
            if s in const_within_regime:
                # Constant within each regime (only varies across regimes)
                data[s] = base + regime_shift
            else:
                sign = 1.0 if i % 2 == 0 else -1.0
                data[s] = base + regime_shift + sign * 3.0 * wear + rng.normal(0.0, 0.15, life)
        frames.append(pd.DataFrame(data))

    return (
        pd.concat(frames, ignore_index=True)[columns]
        .astype({"unit_id": "int64", "cycle": "int64"})
    )


def test_prepare_subset_features_multiregime_kmeans_and_pruning(cfg: Config) -> None:
    """FD002 multi-regime preparation normalizes per KMeans cluster and produces finite features."""
    train_raw = _make_synthetic_multiregime(cfg.all_columns, n_units=8, seed=42)
    test_full = _make_synthetic_multiregime(cfg.all_columns, n_units=4, seed=99)
    # Truncate test units early and compute true RUL
    test_parts = []
    true_ruls = []
    for uid, grp in test_full.groupby("unit_id", sort=True):
        cutoff = len(grp) - (20 + int(uid) * 5)
        test_parts.append(grp.iloc[:cutoff])
        true_ruls.append(len(grp) - cutoff)
    test_raw = pd.concat(test_parts, ignore_index=True)
    rul_series = pd.Series(true_ruls, dtype="int64")

    train_feat, test_feat, test_last_rul, selected_sensors, multi_regime = prepare_subset_features(
        train_raw, test_raw, rul_series, "FD002", cfg
    )

    assert multi_regime is True
    assert len(test_last_rul) == 4
    # Sensors constant within each regime must be pruned after per-regime z-scoring
    for s in ("s1", "s18", "s19"):
        assert s not in selected_sensors
    assert "s11" in selected_sensors
    assert "health_index" in train_feat.columns
    assert "health_index" in test_feat.columns
    assert float(train_feat["health_index"].min()) >= 0.0
    assert float(train_feat["health_index"].max()) <= 1.0

    feat_cols = get_feature_columns(train_feat)
    assert len(feat_cols) > 50
    assert not train_feat[feat_cols].isna().any().any()
    assert not test_feat[feat_cols].isna().any().any()
    assert np.all(np.isfinite(train_feat[feat_cols].to_numpy(dtype=float)))
    assert np.all(np.isfinite(test_feat[feat_cols].to_numpy(dtype=float)))

    # Regime-normalized informative sensors should have near-zero mean and ~unit std on train
    assert abs(float(train_feat["s11"].mean())) < 0.05
    assert 0.85 <= float(train_feat["s11"].std()) <= 1.15


def test_plot_multiregime_benchmark_creates_valid_png(cfg: Config, tmp_path: Path) -> None:
    """Plot 10 renders a valid non-empty PNG from a benchmark dictionary."""
    fake_subsets = {}
    for idx, sub in enumerate(("FD001", "FD002", "FD003", "FD004")):
        fake_subsets[sub] = {
            "n_test_units": 100 if sub in ("FD001", "FD003") else 250,
            "weibull": {"beta": 4.0 + 0.1 * idx, "MTTF": 200.0 + 15.0 * idx},
            "models": {
                "Ridge": {
                    "test_uncapped": {"rmse": 15.0 + 5.0 * idx, "nasa_score": 350.0 * (idx + 1)},
                    "test_capped": {"rmse": 14.0 + 4.5 * idx, "nasa_score": 300.0 * (idx + 1)},
                },
                "HistGradientBoosting": {
                    "test_uncapped": {"rmse": 16.0 + 4.0 * idx, "nasa_score": 400.0 * (idx + 1)},
                    "test_capped": {"rmse": 15.0 + 3.5 * idx, "nasa_score": 320.0 * (idx + 1)},
                },
            },
        }
    out = plot_multiregime_benchmark(
        {"subsets": fake_subsets}, cfg, output_path=tmp_path / "p10.png"
    )
    assert out.is_file()
    assert out.stat().st_size > 10_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
