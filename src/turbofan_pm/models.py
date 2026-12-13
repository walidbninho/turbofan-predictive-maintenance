"""Leakage-free scikit-learn pipelines, GroupKFold CV benchmark, tuning, and quantile models."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from turbofan_pm.config import Config
from turbofan_pm.evaluation import compute_all_metrics

logger = logging.getLogger(__name__)

NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "unit_id",
        "cycle",
        "rul",
        "rul_uncapped",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
        "regime",
    }
)

# Deterministic row cap per training fold for SVR (O(n^2..n^3) kernel matrix).
SVR_MAX_TRAIN_ROWS: int = 5000


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered feature column names, excluding IDs, targets, and op settings."""
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS]


def build_model_pipelines(random_state: int = 42) -> dict[str, Pipeline]:
    """Construct the 6 leakage-free scikit-learn Pipelines specified in SPEC §8.

    All preprocessing (e.g., ``StandardScaler`` for Ridge and RBF-SVR) lives inside
    the ``Pipeline`` so it is fitted strictly on training folds.
    """
    return {
        "DummyMean": Pipeline(
            [
                ("model", DummyRegressor(strategy="mean")),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=random_state)),
            ]
        ),
        "SVR_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, epsilon=1.0)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=16,
                        min_samples_leaf=4,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        max_depth=6,
                        learning_rate=0.05,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _deterministic_subsample_indices(
    train_idx: np.ndarray,
    max_rows: int,
    seed: int,
) -> np.ndarray:
    """Deterministically subsample training indices up to ``max_rows`` without replacement."""
    if len(train_idx) <= max_rows:
        return train_idx
    rng = np.random.default_rng(seed)
    chosen = rng.choice(train_idx, size=max_rows, replace=False)
    return np.sort(chosen)


def run_cv_benchmark(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    models: dict[str, Pipeline] | None = None,
    n_splits: int | None = None,
    svr_max_train_rows: int = SVR_MAX_TRAIN_ROWS,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Run ``GroupKFold`` CV grouped strictly by ``unit_id`` across all benchmark models.

    Computes per-fold RMSE, MAE, R², NASA PHM08 score, and fit time, aggregates
    mean ± std across folds, sorts by mean CV RMSE ascending, and optionally saves
    ``reports/metrics/cv_results.csv``.
    """
    feature_cols = get_feature_columns(train_df)
    if not feature_cols:
        raise ValueError("No feature columns found in train_df.")
    if "rul" not in train_df.columns or "unit_id" not in train_df.columns:
        raise ValueError("train_df must contain 'unit_id' and 'rul' columns.")

    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df["rul"].to_numpy(dtype=float)
    groups = train_df["unit_id"].to_numpy()

    k = int(n_splits if n_splits is not None else cfg.model["cv_splits"])
    unique_units = np.unique(groups)
    if len(unique_units) < k:
        raise ValueError(
            f"Cannot run {k}-fold GroupKFold with only {len(unique_units)} unique units."
        )

    gkf = GroupKFold(n_splits=k)
    splits = list(gkf.split(X, y, groups))

    # Defensive anti-leakage assertion on every fold.
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        overlap = np.intersect1d(groups[tr_idx], groups[va_idx])
        if overlap.size > 0:
            raise RuntimeError(
                f"Data leakage detected in fold {fold_idx}: shared units {overlap.tolist()}"
            )

    pipelines = models if models is not None else build_model_pipelines(cfg.random_state)
    rows: list[dict[str, Any]] = []

    for name, pipe in pipelines.items():
        fold_metrics: list[dict[str, float]] = []
        fold_fit_times: list[float] = []
        subsampled_note = "full"

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fit_idx = tr_idx
            if name == "SVR_RBF" and len(tr_idx) > svr_max_train_rows:
                fit_idx = _deterministic_subsample_indices(
                    tr_idx, svr_max_train_rows, seed=cfg.random_state + fold_idx
                )
                subsampled_note = f"subsampled_{svr_max_train_rows}_rows_per_fold"

            est = clone(pipe)
            t0 = time.perf_counter()
            est.fit(X[fit_idx], y[fit_idx])
            fit_sec = time.perf_counter() - t0
            y_pred = np.clip(est.predict(X[va_idx]), 0.0, None)

            fold_metrics.append(compute_all_metrics(y[va_idx], y_pred))
            fold_fit_times.append(fit_sec)

        row: dict[str, Any] = {
            "model": name,
            "cv_splits": k,
            "rmse_mean": float(np.mean([m["rmse"] for m in fold_metrics])),
            "rmse_std": float(np.std([m["rmse"] for m in fold_metrics], ddof=1)),
            "mae_mean": float(np.mean([m["mae"] for m in fold_metrics])),
            "mae_std": float(np.std([m["mae"] for m in fold_metrics], ddof=1)),
            "r2_mean": float(np.mean([m["r2"] for m in fold_metrics])),
            "r2_std": float(np.std([m["r2"] for m in fold_metrics], ddof=1)),
            "nasa_score_mean": float(np.mean([m["nasa_score"] for m in fold_metrics])),
            "nasa_score_std": float(np.std([m["nasa_score"] for m in fold_metrics], ddof=1)),
            "fit_time_mean_s": float(np.mean(fold_fit_times)),
            "fit_time_total_s": float(np.sum(fold_fit_times)),
            "notes": subsampled_note,
        }
        rows.append(row)
        logger.info(
            "CV [%s]: RMSE=%.2f±%.2f | MAE=%.2f±%.2f | R2=%.3f | NASA=%.1f | fit=%.2fs (%s)",
            name,
            row["rmse_mean"],
            row["rmse_std"],
            row["mae_mean"],
            row["mae_std"],
            row["r2_mean"],
            row["nasa_score_mean"],
            row["fit_time_total_s"],
            subsampled_note,
        )

    cv_df = pd.DataFrame(rows).sort_values("rmse_mean", ascending=True).reset_index(drop=True)

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        out_path = cfg.paths.metrics / "cv_results.csv"
        cv_df.to_csv(out_path, index=False)
        logger.info("Saved CV benchmark results to %s", out_path)

    return cv_df


def get_param_distributions() -> dict[str, dict[str, Any]]:
    """Return hyperparameter search spaces for ``RandomizedSearchCV`` per model."""
    return {
        "Ridge": {
            "model__alpha": loguniform(1e-1, 1e5),
        },
        "SVR_RBF": {
            "model__C": loguniform(0.5, 200.0),
            "model__epsilon": [0.5, 1.0, 2.0, 5.0],
            "model__gamma": ["scale", 0.005, 0.01, 0.02],
        },
        "RandomForest": {
            "model__n_estimators": [150, 250, 350],
            "model__max_depth": [10, 14, 18, 24, None],
            "model__min_samples_leaf": [2, 4, 8, 12],
            "model__max_features": ["sqrt", 0.3, 0.5],
        },
        "GradientBoosting": {
            "model__n_estimators": [150, 250, 350],
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.02, 0.05, 0.08],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__max_features": ["sqrt", 0.4, 0.7],
        },
        "HistGradientBoosting": {
            "model__max_iter": [200, 300, 450, 600],
            "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "model__max_depth": [4, 6, 8, 10, None],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__min_samples_leaf": [10, 20, 40, 80],
            "model__l2_regularization": [0.0, 0.1, 1.0, 5.0, 20.0],
        },
    }


def select_top_models(cv_df: pd.DataFrame, k: int = 2) -> list[str]:
    """Select the top-``k`` non-dummy models by combined CV RMSE and NASA score rank."""
    candidates = cv_df[cv_df["model"] != "DummyMean"].copy()
    if candidates.empty:
        raise ValueError("No non-dummy candidate models found in cv_df.")
    candidates["rmse_rank"] = candidates["rmse_mean"].rank(method="min")
    candidates["nasa_rank"] = candidates["nasa_score_mean"].rank(method="min")
    candidates["combined_rank"] = 0.5 * (candidates["rmse_rank"] + candidates["nasa_rank"])
    ordered = candidates.sort_values(
        ["combined_rank", "rmse_mean"], ascending=[True, True]
    )
    return ordered["model"].head(k).tolist()


def _serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif v is None or isinstance(v, (str, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def _evaluate_cv_pipeline(
    pipe: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Evaluate a pipeline across precomputed GroupKFold splits with >=0 RUL clipping."""
    fold_metrics = []
    for tr_idx, va_idx in splits:
        est = clone(pipe).fit(X[tr_idx], y[tr_idx])
        y_pred = np.clip(est.predict(X[va_idx]), 0.0, None)
        fold_metrics.append(compute_all_metrics(y[va_idx], y_pred))
    return {
        "rmse_mean": float(np.mean([m["rmse"] for m in fold_metrics])),
        "rmse_std": float(np.std([m["rmse"] for m in fold_metrics], ddof=1)),
        "mae_mean": float(np.mean([m["mae"] for m in fold_metrics])),
        "mae_std": float(np.std([m["mae"] for m in fold_metrics], ddof=1)),
        "r2_mean": float(np.mean([m["r2"] for m in fold_metrics])),
        "r2_std": float(np.std([m["r2"] for m in fold_metrics], ddof=1)),
        "nasa_score_mean": float(np.mean([m["nasa_score"] for m in fold_metrics])),
        "nasa_score_std": float(np.std([m["nasa_score"] for m in fold_metrics], ddof=1)),
    }


def tune_top_models(
    train_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    top_k: int = 2,
    n_iter: int | None = None,
    n_splits: int | None = None,
    save_outputs: bool = True,
) -> tuple[Pipeline, dict[str, Any]]:
    """Tune the top-``k`` models with grouped ``RandomizedSearchCV`` and refit the winner.

    Persists ``models/best_model_<subset>.joblib`` (git-ignored) and
    ``reports/metrics/tuning_results.json``.
    """
    feature_cols = get_feature_columns(train_df)
    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df["rul"].to_numpy(dtype=float)
    groups = train_df["unit_id"].to_numpy()

    k_folds = int(n_splits if n_splits is not None else cfg.model["cv_splits"])
    iters = int(n_iter if n_iter is not None else min(int(cfg.model["n_iter_search"]), 25))
    if iters > 30:
        raise ValueError(f"n_iter ({iters}) must be <= 30 per SPEC §8.")

    gkf = GroupKFold(n_splits=k_folds)
    splits = list(gkf.split(X, y, groups))

    selected_names = select_top_models(cv_df, k=top_k)
    base_pipelines = build_model_pipelines(cfg.random_state)
    param_spaces = get_param_distributions()

    tuned_records: list[dict[str, Any]] = []
    best_estimators: dict[str, Pipeline] = {}

    for name in selected_names:
        pipe = base_pipelines[name]
        space = param_spaces[name]
        # Avoid OpenMP/joblib nested thread oversubscription on internally parallel estimators.
        search_jobs = 1 if name in {"HistGradientBoosting", "RandomForest"} else -1
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=clone(pipe),
            param_distributions=space,
            n_iter=iters,
            scoring="neg_root_mean_squared_error",
            cv=splits,
            random_state=cfg.random_state,
            n_jobs=search_jobs,
            refit=False,
        )
        search.fit(X, y)
        search_sec = time.perf_counter() - t0

        best_pipe = clone(pipe).set_params(**search.best_params_)
        tuned_cv = _evaluate_cv_pipeline(best_pipe, X, y, splits)

        untuned_row = cv_df.loc[cv_df["model"] == name].iloc[0]
        record = {
            "model": name,
            "n_iter": iters,
            "search_time_s": float(search_sec),
            "best_params": _serialize_params(search.best_params_),
            "untuned_cv": {
                "rmse_mean": float(untuned_row["rmse_mean"]),
                "rmse_std": float(untuned_row["rmse_std"]),
                "mae_mean": float(untuned_row["mae_mean"]),
                "r2_mean": float(untuned_row["r2_mean"]),
                "nasa_score_mean": float(untuned_row["nasa_score_mean"]),
            },
            "tuned_cv": tuned_cv,
            "rmse_delta": float(tuned_cv["rmse_mean"] - float(untuned_row["rmse_mean"])),
        }
        tuned_records.append(record)
        best_estimators[name] = best_pipe
        logger.info(
            "Tuned [%s] (%d iters, %.1fs): CV RMSE %.2f -> %.2f (NASA %.1f -> %.1f) | params=%s",
            name,
            iters,
            search_sec,
            record["untuned_cv"]["rmse_mean"],
            tuned_cv["rmse_mean"],
            record["untuned_cv"]["nasa_score_mean"],
            tuned_cv["nasa_score_mean"],
            record["best_params"],
        )

    tuned_records.sort(key=lambda r: r["tuned_cv"]["rmse_mean"])
    winner_name = tuned_records[0]["model"]
    winner_pipe = clone(best_estimators[winner_name]).fit(X, y)

    model_path: Path | None = None
    if save_outputs:
        cfg.paths.models.mkdir(parents=True, exist_ok=True)
        model_path = cfg.paths.models / f"best_model_{subset}.joblib"
        joblib.dump(
            {
                "model_name": winner_name,
                "subset": subset,
                "feature_columns": feature_cols,
                "best_params": tuned_records[0]["best_params"],
                "estimator": winner_pipe,
            },
            model_path,
        )
        logger.info("Saved best tuned model (%s) to %s", winner_name, model_path)

    summary: dict[str, Any] = {
        "subset": subset,
        "selection_criterion": "combined_rank(rmse_mean, nasa_score_mean)",
        "selected_for_tuning": selected_names,
        "best_model": winner_name,
        "best_params": tuned_records[0]["best_params"],
        "best_tuned_cv": tuned_records[0]["tuned_cv"],
        "n_features": len(feature_cols),
        "candidates": tuned_records,
    }

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        json_path = cfg.paths.metrics / "tuning_results.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved tuning results to %s", json_path)

    return winner_pipe, summary


def train_quantile_models(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    n_estimators: int = 200,
    max_depth: int = 4,
    learning_rate: float = 0.05,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Train lower/upper quantile GradientBoostingRegressor models for prediction intervals.

    Uses ``cfg.model["quantiles"]`` (default ``[0.025, 0.975]`` for a nominal 95%
    prediction interval) and saves the fitted bundle to ``models/quantile_models_<subset>.joblib``.
    """
    feature_cols = get_feature_columns(train_df)
    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df["rul"].to_numpy(dtype=float)

    q_low_alpha, q_high_alpha = (float(q) for q in cfg.model["quantiles"])
    if not (0.0 < q_low_alpha < q_high_alpha < 1.0):
        raise ValueError(f"Invalid quantile bounds: {(q_low_alpha, q_high_alpha)}")

    t0 = time.perf_counter()
    lower_pipe = Pipeline(
        [
            (
                "model",
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q_low_alpha,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    max_features="sqrt",
                    random_state=cfg.random_state,
                ),
            )
        ]
    ).fit(X, y)

    upper_pipe = Pipeline(
        [
            (
                "model",
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q_high_alpha,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    subsample=0.8,
                    max_features="sqrt",
                    random_state=cfg.random_state + 1,
                ),
            )
        ]
    ).fit(X, y)
    fit_sec = time.perf_counter() - t0

    bundle: dict[str, Any] = {
        "subset": subset,
        "quantiles": [q_low_alpha, q_high_alpha],
        "nominal_coverage": float(q_high_alpha - q_low_alpha),
        "feature_columns": feature_cols,
        "lower": lower_pipe,
        "upper": upper_pipe,
        "fit_time_s": float(fit_sec),
    }

    if save_outputs:
        cfg.paths.models.mkdir(parents=True, exist_ok=True)
        out_path = cfg.paths.models / f"quantile_models_{subset}.joblib"
        joblib.dump(bundle, out_path)
        logger.info(
            "Saved quantile PI models (%.3f / %.3f) in %.1fs to %s",
            q_low_alpha,
            q_high_alpha,
            fit_sec,
            out_path,
        )

    return bundle


def predict_prediction_intervals(
    quantile_bundle: dict[str, Any],
    X: np.ndarray,
    *,
    clip_zero: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict monotonic, non-negative ``(pi_low, pi_high)`` prediction interval bounds."""
    raw_low = np.asarray(quantile_bundle["lower"].predict(X), dtype=float)
    raw_high = np.asarray(quantile_bundle["upper"].predict(X), dtype=float)
    if clip_zero:
        raw_low = np.clip(raw_low, 0.0, None)
        raw_high = np.clip(raw_high, 0.0, None)
    pi_low = np.minimum(raw_low, raw_high)
    pi_high = np.maximum(raw_low, raw_high)
    return pi_low, pi_high


def run_training_stage(
    cfg: Config,
    subset: str = "FD001",
    *,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute ``--stage train``: CV benchmark + top-2 tuning + 95% quantile PI models."""
    train_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    if not train_path.is_file():
        raise FileNotFoundError(
            f"Missing engineered train features: {train_path}. Run --stage prepare first."
        )
    train_df = pd.read_parquet(train_path)
    cv_df = run_cv_benchmark(train_df, cfg, save_outputs=save_outputs)
    _, tuning_summary = tune_top_models(
        train_df, cv_df, cfg, subset=subset, save_outputs=save_outputs
    )
    q_bundle = train_quantile_models(train_df, cfg, subset=subset, save_outputs=save_outputs)
    return {
        "subset": subset,
        "cv_models": cv_df["model"].tolist(),
        "best_model": tuning_summary["best_model"],
        "quantiles": q_bundle["quantiles"],
    }
