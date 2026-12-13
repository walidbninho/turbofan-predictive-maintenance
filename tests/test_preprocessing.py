"""Unit tests for RUL labels, regime normalization, and sensor pruning (T1.3–T1.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import CONSTANT_SENSORS, make_synthetic_cmapss
from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.preprocessing import (
    RegimeNormalizer,
    SensorPruner,
    add_test_rul_trajectories,
    add_train_rul,
    map_test_last_cycle_rul,
    prepare_dataset,
)


def test_add_train_rul_monotonic_and_capped(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    """Train RUL decreases monotonically per unit, hits 0 at failure, and respects R_early."""
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)

    assert "rul_uncapped" in labeled.columns
    assert "rul" in labeled.columns
    assert int(labeled["rul"].max()) <= cfg.r_early
    assert int(labeled["rul"].min()) == 0
    assert int(labeled["rul_uncapped"].min()) == 0

    for _, grp in labeled.groupby("unit_id", sort=True):
        uncapped = grp["rul_uncapped"].to_numpy()
        capped = grp["rul"].to_numpy()
        # Strict -1 decrement per cycle for uncapped RUL
        assert np.all(np.diff(uncapped) == -1)
        assert int(uncapped[-1]) == 0
        assert int(uncapped[0]) == len(grp) - 1
        # Non-increasing capped RUL, capped at r_early, 0 at failure
        assert np.all(np.diff(capped) <= 0)
        assert int(capped[-1]) == 0
        assert int(capped[0]) == min(len(grp) - 1, cfg.r_early)


def test_test_rul_mapping_and_trajectories(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    """Test last-cycle mapping and full trajectory reconstruction match exact RUL values."""
    # Use synthetic_train as a 5-unit test set with known last-cycle RULs (one > 125)
    rul_vals = pd.Series([15, 42, 125, 140, 7], index=pd.Index([1, 2, 3, 4, 5], name="unit_id"))

    last_df = map_test_last_cycle_rul(synthetic_train, rul_vals, r_early=cfg.r_early)
    assert list(last_df["unit_id"]) == [1, 2, 3, 4, 5]
    assert list(last_df["rul_uncapped"]) == [15, 42, 125, 140, 7]
    assert list(last_df["rul"]) == [15, 42, 125, 125, 7]

    traj = add_test_rul_trajectories(synthetic_train, rul_vals, r_early=cfg.r_early)
    for unit_id, grp in traj.groupby("unit_id", sort=True):
        uncapped = grp["rul_uncapped"].to_numpy()
        capped = grp["rul"].to_numpy()
        expected_last = int(rul_vals.loc[unit_id])
        assert np.all(np.diff(uncapped) == -1)
        assert int(uncapped[-1]) == expected_last
        assert int(uncapped[0]) == expected_last + len(grp) - 1
        assert int(capped.max()) <= cfg.r_early
        assert int(capped[-1]) == min(expected_last, cfg.r_early)


def test_add_train_rul_rejects_non_positive_cap(synthetic_train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="r_early"):
        add_train_rul(synthetic_train, r_early=0)


# ---------------------------------------------------------------------------
# T1.4: RegimeNormalizer, SensorPruner, and prepare_dataset
# ---------------------------------------------------------------------------


def test_regime_normalizer_single_regime_noop(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    """Single-regime RegimeNormalizer is an exact no-op."""
    norm = RegimeNormalizer(
        op_cols=cfg.columns["op_settings"],
        sensor_cols=cfg.columns["sensors"],
        multi_regime=False,
        random_state=cfg.random_state,
    )
    out = norm.fit_transform(synthetic_train)
    pd.testing.assert_frame_equal(out, synthetic_train)


def test_regime_normalizer_multi_regime_train_fitted(cfg: Config) -> None:
    """Multi-regime KMeans normalizer z-scores per cluster using train stats only."""
    rng = np.random.default_rng(cfg.random_state)
    centers = np.array(
        [
            [0.0, 0.0, 100.0],
            [10.0, 0.25, 100.0],
            [20.0, 0.70, 100.0],
            [25.0, 0.62, 60.0],
            [35.0, 0.84, 100.0],
            [42.0, 0.84, 100.0],
        ]
    )
    rows = []
    for regime_idx, center in enumerate(centers):
        n = 40
        op = center + rng.normal(0.0, 0.01, size=(n, 3))
        # Sensor s2 has a huge regime-dependent offset (100 * regime_idx)
        s2 = 500.0 + 100.0 * regime_idx + rng.normal(0.0, 2.0, size=n)
        # Constant sensor s1 stays constant across regimes
        s1 = np.full(n, 518.67)
        rows.append(
            pd.DataFrame(
                {
                    "unit_id": np.ones(n, dtype=int),
                    "cycle": np.arange(1, n + 1, dtype=int),
                    "op_setting_1": op[:, 0],
                    "op_setting_2": op[:, 1],
                    "op_setting_3": op[:, 2],
                    "s1": s1,
                    "s2": s2,
                }
            )
        )
    train_df = pd.concat(rows, ignore_index=True)

    norm = RegimeNormalizer(
        op_cols=cfg.columns["op_settings"],
        sensor_cols=["s1", "s2"],
        multi_regime=True,
        n_regimes=6,
        random_state=cfg.random_state,
    )
    train_norm = norm.fit_transform(train_df)

    # After per-regime z-scoring, s2 is centered ~0 with std ~1 across the whole dataset
    assert abs(float(train_norm["s2"].mean())) < 1e-10
    assert float(train_norm["s2"].std(ddof=0)) == pytest.approx(1.0, abs=1e-6)
    # Constant sensor stays 0.0 (no NaN / inf)
    assert np.all(train_norm["s1"].to_numpy() == 0.0)

    # Transform test data shifted by +4.0 (~+2 sigma) in regime 0 uses train stats (not test stats)
    test_df = train_df.iloc[:10].copy()
    test_df["s2"] = test_df["s2"] + 4.0
    test_norm = norm.transform(test_df)
    assert float(test_norm["s2"].mean()) > 1.0


def test_sensor_pruner_train_fitted_only(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    """SensorPruner decides drops strictly on train data and excludes op_settings."""
    pruner = SensorPruner(
        std_threshold=cfg.std_threshold,
        op_cols=cfg.columns["op_settings"],
        sensor_cols=cfg.columns["sensors"],
        exclude_op_settings=True,
    )
    train_pruned = pruner.fit_transform(synthetic_train)
    assert set(pruner.pruned_sensors_) == set(CONSTANT_SENSORS)
    assert pruner.excluded_op_settings_ == cfg.columns["op_settings"]
    for col in (*CONSTANT_SENSORS, *cfg.columns["op_settings"]):
        assert col not in train_pruned.columns

    # Even if a constant train sensor varies in test, transform still drops it
    test_mutated = synthetic_train.copy()
    test_mutated["s1"] = np.linspace(0.0, 100.0, len(test_mutated))
    test_pruned = pruner.transform(test_mutated)
    assert "s1" not in test_pruned.columns


def test_prepare_dataset_writes_json_and_parquets(tmp_path: Path) -> None:
    """prepare_dataset writes selected_sensors.json and processed parquet files."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    cfg.paths.raw.mkdir(parents=True, exist_ok=True)
    train_syn = make_synthetic_cmapss(cfg.all_columns, n_units=4, seed=42)
    test_syn = make_synthetic_cmapss(cfg.all_columns, n_units=3, seed=7)

    for df, name in ((train_syn, "train_FD001.txt"), (test_syn, "test_FD001.txt")):
        lines = [
            " ".join([str(int(r[0])), str(int(r[1])), *(f"{v:.4f}" for v in r[2:])])
            for r in df.itertuples(index=False, name=None)
        ]
        (cfg.paths.raw / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (cfg.paths.raw / "RUL_FD001.txt").write_text("12\n55\n130\n", encoding="utf-8")

    summary = prepare_dataset("FD001", cfg)
    metrics_path = cfg.paths.metrics / "selected_sensors.json"
    assert metrics_path.is_file()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["subset"] == "FD001"
    assert set(loaded["pruned_sensors"]) == set(CONSTANT_SENSORS)
    assert loaded["selected_sensors"] == summary["selected_sensors"]

    for fname in ("train_FD001.parquet", "test_FD001.parquet", "test_last_rul_FD001.parquet"):
        p = cfg.paths.processed / fname
        assert p.is_file()
        assert len(pd.read_parquet(p)) > 0


_DEFAULT_CFG = load_config()
_RAW_FD001_EXISTS = all(
    (_DEFAULT_CFG.paths.raw / f).is_file()
    for f in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
)


@pytest.mark.skipif(not _RAW_FD001_EXISTS, reason="Real FD001 files not present in data/raw/")
def test_real_fd001_exact_pruned_and_selected_sensors(cfg: Config) -> None:
    """On FD001, SensorPruner drops exact near-constant sensors and leaves 14 informative ones."""
    train_df, _, _ = load_subset("FD001", cfg)
    pruner = SensorPruner(
        std_threshold=cfg.std_threshold,
        op_cols=cfg.columns["op_settings"],
        sensor_cols=cfg.columns["sensors"],
        exclude_op_settings=True,
    )
    pruner.fit(train_df)

    expected_selected = [
        "s2",
        "s3",
        "s4",
        "s7",
        "s8",
        "s9",
        "s11",
        "s12",
        "s13",
        "s14",
        "s15",
        "s17",
        "s20",
        "s21",
    ]
    expected_pruned_sensors = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
    assert pruner.selected_sensors_ == expected_selected
    assert len(pruner.selected_sensors_) == 14
    assert pruner.pruned_sensors_ == expected_pruned_sensors
    assert "op_setting_3" in pruner.near_constant_cols_
    assert pruner.excluded_op_settings_ == ["op_setting_1", "op_setting_2", "op_setting_3"]

