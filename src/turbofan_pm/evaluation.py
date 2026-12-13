"""Evaluation metrics, NASA PHM08 asymmetric score, and official test-set protocol."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from turbofan_pm.config import Config

logger = logging.getLogger(__name__)

_SENSOR_PREFIX_RE = re.compile(r"^(s\d+)(?:_|$)")

PHYSICAL_INDICATOR_FEATURES: frozenset[str] = frozenset(
    {
        "hpc_temp_ratio",
        "hot_section_temp_ratio",
        "hpc_pressure_ratio",
        "total_coolant_bleed",
    }
)


def _as_1d_float(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return arr


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error (cycles)."""
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    return float(root_mean_squared_error(yt, yp))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error (cycles)."""
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    return float(mean_absolute_error(yt, yp))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute coefficient of determination (R²)."""
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    return float(r2_score(yt, yp))


def nasa_phm08_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    a1: float = 13.0,
    a2: float = 10.0,
) -> float:
    """Compute the official NASA PHM08 asymmetric scoring function (Saxena et al., 2008).

    With error ``d = y_pred - y_true``:
    - Early prediction (``d < 0``, conservative): ``exp(-d / a1) - 1`` (``a1 = 13``)
    - Late prediction (``d >= 0``, dangerous):    ``exp(d / a2) - 1``  (``a2 = 10``)

    Lower is better; 0.0 is a perfect prediction.
    """
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")
    d = yp - yt
    penalties = np.where(d < 0.0, np.expm1(-d / a1), np.expm1(d / a2))
    return float(np.sum(penalties))


def compute_all_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute RMSE, MAE, R², and NASA PHM08 score for a prediction vector."""
    yt = _as_1d_float(y_true, "y_true")
    yp = _as_1d_float(y_pred, "y_pred")
    return {
        "rmse": rmse(yt, yp),
        "mae": mae(yt, yp),
        "r2": r2(yt, yp),
        "nasa_score": nasa_phm08_score(yt, yp),
    }


def extract_last_cycle_indices(df: pd.DataFrame) -> np.ndarray:
    """Return positional row indices of the last observed cycle per ``unit_id``, sorted by unit."""
    if "unit_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("DataFrame must contain 'unit_id' and 'cycle' columns.")
    last_labels = df.groupby("unit_id", sort=True)["cycle"].idxmax()
    return df.index.get_indexer(last_labels.to_numpy())


def evaluate_test_last_cycle(
    test_df: pd.DataFrame,
    y_pred_all: ArrayLike,
    rul_true: ArrayLike | pd.DataFrame,
    *,
    r_early: int = 125,
    clip_zero: bool = True,
) -> dict[str, Any]:
    """Evaluate predictions on the official last-cycle C-MAPSS test protocol.

    Parameters
    ----------
    test_df:
        Test DataFrame containing at least ``unit_id`` and ``cycle``.
    y_pred_all:
        Predicted RUL for every row in ``test_df`` (length ``len(test_df)``), OR already
        aligned to one prediction per test unit in sorted ``unit_id`` order.
    rul_true:
        True uncapped test RUL from ``RUL_FD00x.txt`` as a 1D array/Series in sorted ``unit_id``
        order, or a DataFrame containing ``unit_id`` and ``rul_uncapped`` (or ``rul``).
    r_early:
        Piecewise-linear RUL cap (default 125 cycles).
    clip_zero:
        If True, clip negative RUL predictions at 0.0 before scoring.

    Returns
    -------
    dict with keys:
        - ``n_units``: number of evaluated test engines
        - ``r_early``: cap value used for capped metrics
        - ``uncapped``: metrics dict vs true uncapped ``RUL_FD00x.txt``
        - ``capped``: metrics dict vs ``min(RUL_FD00x.txt, r_early)``
        - ``predictions``: DataFrame with per-unit last-cycle true/predicted RUL & residuals
    """
    last_pos = extract_last_cycle_indices(test_df)
    last_rows = test_df.iloc[last_pos][["unit_id", "cycle"]].reset_index(drop=True)
    n_units = len(last_rows)

    yp_raw = _as_1d_float(y_pred_all, "y_pred_all")
    if len(yp_raw) == len(test_df):
        yp_last = yp_raw[last_pos].copy()
    elif len(yp_raw) == n_units:
        yp_last = yp_raw.copy()
    else:
        raise ValueError(
            f"y_pred_all length ({len(yp_raw)}) must match test_df ({len(test_df)}) "
            f"or number of units ({n_units})."
        )

    if clip_zero:
        yp_last = np.clip(yp_last, 0.0, None)

    if isinstance(rul_true, pd.DataFrame):
        rul_col = "rul_uncapped" if "rul_uncapped" in rul_true.columns else "rul"
        merged = last_rows.merge(
            rul_true[["unit_id", rul_col]], on="unit_id", how="left", validate="one_to_one"
        )
        if merged[rul_col].isna().any():
            raise ValueError("Missing true RUL values for one or more test units.")
        y_true_uncapped = merged[rul_col].to_numpy(dtype=float)
    else:
        y_true_uncapped = _as_1d_float(rul_true, "rul_true")
        if len(y_true_uncapped) != n_units:
            raise ValueError(
                f"rul_true length ({len(y_true_uncapped)}) != number of test units ({n_units})."
            )

    y_true_capped = np.minimum(y_true_uncapped, float(r_early))

    preds_df = pd.DataFrame(
        {
            "unit_id": last_rows["unit_id"].to_numpy(dtype=int),
            "last_cycle": last_rows["cycle"].to_numpy(dtype=int),
            "rul_true_uncapped": y_true_uncapped,
            "rul_true_capped": y_true_capped,
            "rul_pred": yp_last,
            "error_uncapped": yp_last - y_true_uncapped,
            "error_capped": yp_last - y_true_capped,
        }
    )

    return {
        "n_units": n_units,
        "r_early": int(r_early),
        "uncapped": compute_all_metrics(y_true_uncapped, yp_last),
        "capped": compute_all_metrics(y_true_capped, yp_last),
        "predictions": preds_df,
    }


def map_feature_to_subsystem(feature_name: str, cfg: Config) -> str:
    """Map an engineered feature name back to its physical turbofan subsystem."""
    if feature_name == "health_index" or feature_name.startswith("health_index_"):
        return "Health Index"
    if feature_name in PHYSICAL_INDICATOR_FEATURES:
        return "Physical Indicators"
    match = _SENSOR_PREFIX_RE.match(feature_name)
    if match:
        sensor_key = match.group(1)
        meta = cfg.sensor_metadata.get(sensor_key)
        if meta is not None:
            return meta.subsystem
    return "Other"


def _extract_impurity_importances(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, str]:
    """Extract tree impurity importances from ``estimator`` or a reference RandomForest."""
    inner = (
        estimator.named_steps.get("model", estimator)
        if isinstance(estimator, Pipeline)
        else estimator
    )
    if hasattr(inner, "feature_importances_"):
        return np.asarray(inner.feature_importances_, dtype=float), type(inner).__name__
    ref_rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=random_state,
        n_jobs=-1,
    ).fit(X, y)
    return np.asarray(ref_rf.feature_importances_, dtype=float), "RandomForestRegressor (reference)"


def compute_feature_importance(
    train_df: pd.DataFrame,
    estimator: Pipeline,
    feature_cols: list[str],
    cfg: Config,
    *,
    subset: str = "FD001",
    model_name: str = "BestModel",
    n_splits: int | None = None,
    n_repeats: int = 5,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Compute grouped-CV permutation importance and tree impurity importance by subsystem.

    Permutation importance is evaluated strictly on out-of-fold validation units via
    ``GroupKFold(unit_id)`` using ``neg_root_mean_squared_error`` (so higher positive
    values indicate larger RMSE degradation when the feature is shuffled).
    """
    X = train_df[feature_cols].to_numpy(dtype=float)
    y = train_df["rul"].to_numpy(dtype=float)
    groups = train_df["unit_id"].to_numpy()

    k = int(n_splits if n_splits is not None else cfg.model["cv_splits"])
    gkf = GroupKFold(n_splits=k)

    fold_perm_means: list[np.ndarray] = []
    fold_perm_stds: list[np.ndarray] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        est = clone(estimator).fit(X[tr_idx], y[tr_idx])
        pi = permutation_importance(
            est,
            X[va_idx],
            y[va_idx],
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=cfg.random_state + fold_idx,
            n_jobs=1,
        )
        fold_perm_means.append(pi.importances_mean)
        fold_perm_stds.append(pi.importances_std)

    perm_mean = np.mean(np.vstack(fold_perm_means), axis=0)
    # Propagate fold-to-fold + repeat uncertainty cleanly
    perm_std = np.sqrt(
        np.var(np.vstack(fold_perm_means), axis=0) + np.mean(np.vstack(fold_perm_stds) ** 2, axis=0)
    )

    impurity_vals, impurity_source = _extract_impurity_importances(
        estimator, X, y, random_state=cfg.random_state
    )

    feature_rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_cols):
        feature_rows.append(
            {
                "feature": feat,
                "subsystem": map_feature_to_subsystem(feat, cfg),
                "perm_importance_mean": float(perm_mean[idx]),
                "perm_importance_std": float(perm_std[idx]),
                "impurity_importance": float(impurity_vals[idx]),
            }
        )

    feature_rows.sort(key=lambda r: r["perm_importance_mean"], reverse=True)

    # Aggregate by turbofan subsystem
    sub_perm: dict[str, float] = {}
    sub_imp: dict[str, float] = {}
    sub_count: dict[str, int] = {}
    for row in feature_rows:
        sub = row["subsystem"]
        sub_perm[sub] = sub_perm.get(sub, 0.0) + max(0.0, row["perm_importance_mean"])
        sub_imp[sub] = sub_imp.get(sub, 0.0) + max(0.0, row["impurity_importance"])
        sub_count[sub] = sub_count.get(sub, 0) + 1

    total_perm = sum(sub_perm.values()) or 1.0
    total_imp = sum(sub_imp.values()) or 1.0
    subsystem_rows = [
        {
            "subsystem": sub,
            "n_features": sub_count[sub],
            "perm_importance_sum": float(sub_perm[sub]),
            "perm_share_pct": float(100.0 * sub_perm[sub] / total_perm),
            "impurity_importance_sum": float(sub_imp[sub]),
            "impurity_share_pct": float(100.0 * sub_imp[sub] / total_imp),
        }
        for sub in sub_perm
    ]
    subsystem_rows.sort(key=lambda r: r["perm_importance_sum"], reverse=True)

    payload: dict[str, Any] = {
        "subset": subset,
        "model": model_name,
        "impurity_source": impurity_source,
        "n_splits": k,
        "n_repeats": n_repeats,
        "n_features": len(feature_cols),
        "by_subsystem": subsystem_rows,
        "features": feature_rows,
    }

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        out_path = cfg.paths.metrics / f"feature_importance_{subset}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(
            "Saved feature importance (%s; top subsystem: %s %.1f%%) to %s",
            model_name,
            subsystem_rows[0]["subsystem"],
            subsystem_rows[0]["perm_share_pct"],
            out_path,
        )

    return payload


def run_evaluation_stage(
    cfg: Config,
    subset: str = "FD001",
    *,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute ``--stage evaluate`` on the official last-cycle test set.

    Loads ``models/best_model_<subset>.joblib`` and evaluates predictions on the
    last observed cycle of every test unit against both true uncapped ``RUL_FD00x.txt``
    and true RUL capped at ``cfg.r_early`` (125 cycles).
    """
    model_path = cfg.paths.models / f"best_model_{subset}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing trained model: {model_path}. Run --stage train first."
        )
    test_path = cfg.paths.processed / f"test_features_{subset}.parquet"
    last_rul_path = cfg.paths.processed / f"test_last_rul_{subset}.parquet"
    if not test_path.is_file() or not last_rul_path.is_file():
        raise FileNotFoundError(
            f"Missing processed test files in {cfg.paths.processed}. Run --stage prepare first."
        )

    bundle = joblib.load(model_path)
    estimator = bundle["estimator"]
    feature_cols: list[str] = list(bundle["feature_columns"])
    model_name: str = str(bundle["model_name"])

    test_df = pd.read_parquet(test_path)
    last_rul_df = pd.read_parquet(last_rul_path)

    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_pred_all = estimator.predict(X_test)
    eval_res = evaluate_test_last_cycle(
        test_df,
        y_pred_all,
        last_rul_df,
        r_early=cfg.r_early,
        clip_zero=True,
    )
    preds_df: pd.DataFrame = eval_res["predictions"]

    metrics_payload: dict[str, Any] = {
        "subset": subset,
        "model": model_name,
        "best_params": bundle.get("best_params", {}),
        "n_test_units": eval_res["n_units"],
        "r_early": eval_res["r_early"],
        "n_units_above_cap": int((preds_df["rul_true_uncapped"] > cfg.r_early).sum()),
        "uncapped": eval_res["uncapped"],
        "capped": eval_res["capped"],
    }

    # Evaluate 95% prediction intervals if quantile models exist.
    quantile_path = cfg.paths.models / f"quantile_models_{subset}.joblib"
    if quantile_path.is_file():
        from turbofan_pm.models import predict_prediction_intervals

        q_bundle = joblib.load(quantile_path)
        q_cols: list[str] = list(q_bundle["feature_columns"])
        last_pos = extract_last_cycle_indices(test_df)
        X_last = test_df.iloc[last_pos][q_cols].to_numpy(dtype=float)
        pi_low, pi_high = predict_prediction_intervals(q_bundle, X_last, clip_zero=True)
        pi_width = pi_high - pi_low

        y_unc = preds_df["rul_true_uncapped"].to_numpy(dtype=float)
        y_cap = preds_df["rul_true_capped"].to_numpy(dtype=float)
        in_unc = (y_unc >= pi_low) & (y_unc <= pi_high)
        in_cap = (y_cap >= pi_low) & (y_cap <= pi_high)

        preds_df["pi_low"] = pi_low
        preds_df["pi_high"] = pi_high
        preds_df["pi_width"] = pi_width
        preds_df["in_pi_uncapped"] = in_unc
        preds_df["in_pi_capped"] = in_cap

        metrics_payload["prediction_interval"] = {
            "quantiles": [float(q) for q in q_bundle["quantiles"]],
            "nominal_coverage": float(q_bundle["nominal_coverage"]),
            "empirical_coverage_uncapped": float(np.mean(in_unc)),
            "empirical_coverage_capped": float(np.mean(in_cap)),
            "n_covered_uncapped": int(np.sum(in_unc)),
            "n_covered_capped": int(np.sum(in_cap)),
            "mean_width": float(np.mean(pi_width)),
            "median_width": float(np.median(pi_width)),
        }
        logger.info(
            "95%% PI [%s]: coverage uncapped=%.1f%% (%d/%d), capped=%.1f%% (%d/%d), "
            "mean width=%.1f cycles",
            subset,
            100.0 * metrics_payload["prediction_interval"]["empirical_coverage_uncapped"],
            metrics_payload["prediction_interval"]["n_covered_uncapped"],
            eval_res["n_units"],
            100.0 * metrics_payload["prediction_interval"]["empirical_coverage_capped"],
            metrics_payload["prediction_interval"]["n_covered_capped"],
            eval_res["n_units"],
            metrics_payload["prediction_interval"]["mean_width"],
        )

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        metrics_path = cfg.paths.metrics / "test_metrics.json"
        preds_path = cfg.paths.metrics / f"test_predictions_{subset}.csv"
        metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
        preds_df.to_csv(preds_path, index=False)
        logger.info(
            "Test [%s | %s] Uncapped: RMSE=%.2f, MAE=%.2f, R2=%.3f, NASA=%.1f | "
            "Capped(<=%d): RMSE=%.2f, MAE=%.2f, R2=%.3f, NASA=%.1f",
            subset,
            model_name,
            eval_res["uncapped"]["rmse"],
            eval_res["uncapped"]["mae"],
            eval_res["uncapped"]["r2"],
            eval_res["uncapped"]["nasa_score"],
            cfg.r_early,
            eval_res["capped"]["rmse"],
            eval_res["capped"]["mae"],
            eval_res["capped"]["r2"],
            eval_res["capped"]["nasa_score"],
        )

    # Compute validation-fold permutation + tree impurity importance if train features exist.
    train_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    if train_path.is_file():
        train_df = pd.read_parquet(train_path)
        compute_feature_importance(
            train_df,
            estimator,
            feature_cols,
            cfg,
            subset=subset,
            model_name=model_name,
            save_outputs=save_outputs,
        )

    return metrics_payload
