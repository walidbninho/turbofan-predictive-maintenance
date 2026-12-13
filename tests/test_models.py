"""Unit tests for leakage-free pipelines and GroupKFold CV benchmark (T4.2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.models import (
    NON_FEATURE_COLUMNS,
    build_model_pipelines,
    get_feature_columns,
    predict_prediction_intervals,
    run_cv_benchmark,
    select_top_models,
    train_quantile_models,
    tune_top_models,
)
from turbofan_pm.preprocessing import add_train_rul


def test_groupkfold_has_zero_unit_id_overlap(synthetic_train: pd.DataFrame) -> None:
    """Anti-leakage: GroupKFold(5) on synthetic 5-unit data never shares unit_id across folds."""
    groups = synthetic_train["unit_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    seen_val_units: set[int] = set()
    for tr_idx, va_idx in gkf.split(synthetic_train, groups=groups):
        tr_units = set(groups[tr_idx].tolist())
        va_units = set(groups[va_idx].tolist())
        assert tr_units.isdisjoint(va_units)
        assert len(va_units) == 1
        seen_val_units.update(va_units)
    assert seen_val_units == set(groups.tolist())


def test_scalers_are_fitted_inside_pipeline_not_globally(synthetic_train: pd.DataFrame) -> None:
    """Anti-leakage: StandardScaler inside Ridge/SVR pipelines fits only on the training fold."""
    labeled = add_train_rul(synthetic_train, r_early=125)
    feat_cols = get_feature_columns(labeled)
    assert not any(c in NON_FEATURE_COLUMNS for c in feat_cols)

    pipelines = build_model_pipelines(random_state=42)
    assert set(pipelines.keys()) == {
        "DummyMean",
        "Ridge",
        "SVR_RBF",
        "RandomForest",
        "GradientBoosting",
        "HistGradientBoosting",
    }

    for name in ("Ridge", "SVR_RBF"):
        pipe = pipelines[name]
        assert isinstance(pipe, Pipeline)
        assert "scaler" in pipe.named_steps
        assert isinstance(pipe.named_steps["scaler"], StandardScaler)
        # Must be unfitted before CV
        assert not hasattr(pipe.named_steps["scaler"], "mean_")

    # Fit Ridge on fold 0 training units only and confirm scaler.mean_ matches fold 0, not full X.
    X = labeled[feat_cols].to_numpy(dtype=float)
    y = labeled["rul"].to_numpy(dtype=float)
    groups = labeled["unit_id"].to_numpy()
    tr_idx, _ = next(GroupKFold(n_splits=5).split(X, y, groups))

    fitted = clone(pipelines["Ridge"]).fit(X[tr_idx], y[tr_idx])
    scaler_mean = fitted.named_steps["scaler"].mean_
    np.testing.assert_allclose(scaler_mean, X[tr_idx].mean(axis=0), rtol=1e-12, atol=1e-12)
    assert not np.allclose(scaler_mean, X.mean(axis=0), rtol=1e-6, atol=1e-6)


def test_run_cv_benchmark_on_synthetic_saves_csv(
    synthetic_train: pd.DataFrame, tmp_path: Path, cfg: Config
) -> None:
    """CV benchmark runs end-to-end on synthetic data and persists sorted cv_results.csv."""
    tmp_cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    # Keep fast subset of 3 pipelines (including Ridge + Dummy + HistGB) for quick unit test
    all_pipes = build_model_pipelines(random_state=42)
    fast_pipes = {
        "DummyMean": all_pipes["DummyMean"],
        "Ridge": all_pipes["Ridge"],
        "HistGradientBoosting": all_pipes["HistGradientBoosting"],
    }

    cv_df = run_cv_benchmark(labeled, tmp_cfg, models=fast_pipes, n_splits=5, save_outputs=True)
    out_csv = tmp_cfg.paths.metrics / "cv_results.csv"
    assert out_csv.is_file()
    assert len(cv_df) == 3
    assert cv_df["rmse_mean"].is_monotonic_increasing
    # Ridge or HistGB should beat DummyMean on synthetic exponential drift
    dummy_rmse = float(cv_df.loc[cv_df["model"] == "DummyMean", "rmse_mean"].iloc[0])
    best_rmse = float(cv_df["rmse_mean"].iloc[0])
    assert best_rmse < dummy_rmse


def test_tune_top_models_saves_joblib_and_json_on_synthetic(
    synthetic_train: pd.DataFrame, tmp_path: Path, cfg: Config
) -> None:
    """RandomizedSearchCV tunes top-2 models with grouped CV and saves joblib + JSON."""
    tmp_cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    all_pipes = build_model_pipelines(random_state=42)
    fast_pipes = {
        "DummyMean": all_pipes["DummyMean"],
        "Ridge": all_pipes["Ridge"],
        "HistGradientBoosting": all_pipes["HistGradientBoosting"],
    }
    cv_df = run_cv_benchmark(labeled, tmp_cfg, models=fast_pipes, n_splits=5, save_outputs=False)
    top2 = select_top_models(cv_df, k=2)
    assert len(top2) == 2
    assert "DummyMean" not in top2

    winner, summary = tune_top_models(
        labeled, cv_df, tmp_cfg, subset="FD001", top_k=2, n_iter=3, n_splits=5, save_outputs=True
    )
    assert (tmp_cfg.paths.models / "best_model_FD001.joblib").is_file()
    assert (tmp_cfg.paths.metrics / "tuning_results.json").is_file()
    assert summary["best_model"] in top2
    assert len(summary["candidates"]) == 2
    preds = winner.predict(labeled[get_feature_columns(labeled)].to_numpy(dtype=float))
    assert preds.shape == (len(labeled),)


def test_quantile_models_produce_monotonic_nonnegative_prediction_intervals(
    synthetic_train: pd.DataFrame, tmp_path: Path, cfg: Config
) -> None:
    """Quantile GBR models output non-negative, monotonic 95% prediction intervals."""
    tmp_cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    bundle = train_quantile_models(
        labeled, tmp_cfg, subset="FD001", n_estimators=40, max_depth=3, save_outputs=True
    )
    assert (tmp_cfg.paths.models / "quantile_models_FD001.joblib").is_file()

    X = labeled[bundle["feature_columns"]].to_numpy(dtype=float)
    y = labeled["rul"].to_numpy(dtype=float)
    pi_low, pi_high = predict_prediction_intervals(bundle, X, clip_zero=True)
    assert pi_low.shape == y.shape
    assert np.all(pi_low >= 0.0)
    assert np.all(pi_high >= pi_low)
    coverage = float(np.mean((y >= pi_low) & (y <= pi_high)))
    assert coverage > 0.70
