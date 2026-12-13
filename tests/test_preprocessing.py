"""Unit tests for RUL labels, regime normalization, and sensor pruning (T1.3–T1.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pm.config import Config
from turbofan_pm.preprocessing import (
    add_test_rul_trajectories,
    add_train_rul,
    map_test_last_cycle_rul,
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
