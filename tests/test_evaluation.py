"""Unit tests for evaluation metrics, NASA PHM08 score, and test protocol (T4.1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from turbofan_pm.evaluation import (
    compute_all_metrics,
    evaluate_test_last_cycle,
    mae,
    nasa_phm08_score,
    r2,
    rmse,
)


def test_nasa_score_spec_hand_computed_examples() -> None:
    """Verify exact SPEC §10 hand-computed NASA PHM08 score examples."""
    # d = y_pred - y_true = -13 -> exp(13/13) - 1 = e - 1
    assert nasa_phm08_score([50.0], [37.0]) == pytest.approx(math.e - 1.0, rel=1e-12)
    # d = +10 -> exp(10/10) - 1 = e - 1
    assert nasa_phm08_score([50.0], [60.0]) == pytest.approx(math.e - 1.0, rel=1e-12)
    # d = 0 -> 0
    assert nasa_phm08_score([50.0], [50.0]) == pytest.approx(0.0, abs=1e-15)
    # Combined sum across all three examples = 2 * (e - 1)
    assert nasa_phm08_score([50.0, 50.0, 50.0], [37.0, 60.0, 50.0]) == pytest.approx(
        2.0 * (math.e - 1.0), rel=1e-12
    )


def test_nasa_score_penalizes_late_strictly_more_than_early() -> None:
    """Late prediction (d = +20) must incur a strictly larger penalty than early (d = -20)."""
    early_penalty = nasa_phm08_score([40.0], [20.0])  # d = -20
    late_penalty = nasa_phm08_score([40.0], [60.0])  # d = +20
    assert late_penalty > early_penalty
    assert early_penalty == pytest.approx(math.expm1(20.0 / 13.0), rel=1e-12)
    assert late_penalty == pytest.approx(math.expm1(20.0 / 10.0), rel=1e-12)


def test_compute_all_metrics_values() -> None:
    """RMSE, MAE, R², and NASA score match analytical values on a known vector."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 30.0, 44.0])
    # errors: [+2, -2, 0, +4] -> sq: [4, 4, 0, 16] -> mean=6, rmse=sqrt(6), mae=2.0
    m = compute_all_metrics(y_true, y_pred)
    assert m["rmse"] == pytest.approx(math.sqrt(6.0), rel=1e-12)
    assert m["mae"] == pytest.approx(2.0, rel=1e-12)
    assert m["r2"] == pytest.approx(r2(y_true, y_pred), rel=1e-12)
    assert rmse(y_true, y_pred) == pytest.approx(m["rmse"], rel=1e-12)
    assert mae(y_true, y_pred) == pytest.approx(m["mae"], rel=1e-12)
    expected_nasa = math.expm1(2.0 / 10.0) + math.expm1(2.0 / 13.0) + 0.0 + math.expm1(4.0 / 10.0)
    assert m["nasa_score"] == pytest.approx(expected_nasa, rel=1e-12)


def test_evaluate_test_last_cycle_uncapped_and_capped() -> None:
    """Official test protocol extracts last cycle per unit, clips <0, and reports both targets."""
    test_df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 2, 3, 3],
            "cycle": [1, 2, 3, 1, 2, 1, 2],
        }
    )
    # Last cycles are row indices 2 (unit 1), 4 (unit 2), 6 (unit 3).
    # Unit 2 has a negative raw prediction (-5.0) which should clip to 0.0.
    y_pred_all = np.array([100.0, 99.0, 120.0, 10.0, -5.0, 50.0, 40.0])
    # True uncapped RUL: unit 1 has 140 (> 125 cap), unit 2 has 10, unit 3 has 40.
    rul_true = np.array([140.0, 10.0, 40.0])

    res = evaluate_test_last_cycle(test_df, y_pred_all, rul_true, r_early=125)
    assert res["n_units"] == 3
    assert res["r_early"] == 125

    preds = res["predictions"]
    assert preds["unit_id"].tolist() == [1, 2, 3]
    assert preds["last_cycle"].tolist() == [3, 2, 2]
    assert preds["rul_pred"].tolist() == [120.0, 0.0, 40.0]
    assert preds["rul_true_uncapped"].tolist() == [140.0, 10.0, 40.0]
    assert preds["rul_true_capped"].tolist() == [125.0, 10.0, 40.0]

    # Uncapped errors: [-20, -10, 0]; Capped errors: [-5, -10, 0] -> capped RMSE is smaller.
    assert res["capped"]["rmse"] < res["uncapped"]["rmse"]
    assert res["uncapped"]["rmse"] == pytest.approx(math.sqrt((400.0 + 100.0) / 3.0), rel=1e-12)
    assert res["capped"]["rmse"] == pytest.approx(math.sqrt((25.0 + 100.0) / 3.0), rel=1e-12)
