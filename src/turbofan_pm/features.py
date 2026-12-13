"""Causal feature engineering for turbofan PHM: rolling stats, physical indicators, Health Index."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from turbofan_pm.config import Config

logger = logging.getLogger(__name__)

PHYSICAL_INDICATOR_NAMES: tuple[str, ...] = (
    "hpc_temp_ratio",
    "hot_section_temp_ratio",
    "hpc_pressure_ratio",
    "total_coolant_bleed",
)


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


def _safe_ratio(num: pd.Series, den: pd.Series, eps: float = 1e-12) -> pd.Series:
    """Compute element-wise ``num / den`` while guarding against near-zero denominators."""
    num_arr = num.to_numpy(dtype="float64")
    den_arr = den.to_numpy(dtype="float64")
    safe = np.abs(den_arr) >= eps
    out = np.zeros_like(num_arr, dtype="float64")
    np.divide(num_arr, den_arr, out=out, where=safe)
    return pd.Series(out, index=num.index, dtype="float64")


def add_physical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add physically interpretable turbofan degradation indicators (SPEC §6).

    Computes thermodynamic and bleed-flow *indicators* (not true isentropic efficiencies)
    exclusively from non-constant FD001 sensors, skipping any indicator whose input sensors
    are absent from ``df``:

      * ``hpc_temp_ratio`` = ``s3 / s2`` (``T30 / T24``): HPC outlet-to-inlet temperature
        rise ratio; increases as HPC aerodynamic efficiency degrades.
      * ``hot_section_temp_ratio`` = ``s4 / s3`` (``T50 / T30``): LPT-to-HPC outlet
        temperature ratio; tracks hot-section thermal loading.
      * ``hpc_pressure_ratio`` = ``s7 / s11`` (``P30 / Ps30``): HPC outlet total-to-static
        pressure ratio; reflects compressor exit flow velocity / dynamic head changes.
      * ``total_coolant_bleed`` = ``s20 + s21`` (``W31 + W32``): combined HPT + LPT turbine
        coolant bleed flow (lbm/s); declines as bleed/clearance losses evolve.

    Notes
    -----
    * ``s12`` (``phi``, fuel flow / ``Ps30``) is already an informative physical ratio and
      is kept directly among selected sensors.
    * ``P30 / P2`` (``s7 / s5``) and ``T24 / T2`` (``s2 / s1``) are intentionally **not**
      computed because ``s1`` (``T2``) and ``s5`` (``P2``) are constant on FD001.
    """
    out = df.copy()
    cols = set(out.columns)
    new_cols: dict[str, pd.Series] = {}

    if {"s3", "s2"} <= cols:
        new_cols["hpc_temp_ratio"] = _safe_ratio(out["s3"], out["s2"])
    if {"s4", "s3"} <= cols:
        new_cols["hot_section_temp_ratio"] = _safe_ratio(out["s4"], out["s3"])
    if {"s7", "s11"} <= cols:
        new_cols["hpc_pressure_ratio"] = _safe_ratio(out["s7"], out["s11"])
    if {"s20", "s21"} <= cols:
        new_cols["total_coolant_bleed"] = (
            out["s20"].astype("float64") + out["s21"].astype("float64")
        )

    if not new_cols:
        return out
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def _linear_unit_health_target(df: pd.DataFrame) -> np.ndarray:
    """Compute a linear ``1.0 -> 0.0`` per-unit health target on run-to-failure training data."""
    _validate_time_columns(df)
    max_cycles = df.groupby("unit_id")["cycle"].transform("max").to_numpy(dtype="float64")
    cycles = df["cycle"].to_numpy(dtype="float64")
    denom = np.maximum(max_cycles - 1.0, 1.0)
    return 1.0 - (cycles - 1.0) / denom


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation, returning ``0.0`` for constant arrays."""
    if np.nanstd(x) < 1e-12 or np.nanstd(y) < 1e-12:
        return 0.0
    corr = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(corr) else corr


class HealthIndexTransformer(BaseEstimator, TransformerMixin):
    """Train-fitted Health Index (HI) transformer mapping sensors to ``[0, 1]``.

    A value near ``1.0`` indicates a healthy engine (early life) and ``0.0`` indicates
    end-of-life failure. Strictly fitted on training data only to prevent data leakage.

    Parameters
    ----------
    sensor_cols:
        Sensor columns used to construct the Health Index. If ``None``, all ``s<int>``
        columns present in ``X`` at fit time are used.
    method:
        * ``"pca"``: ``StandardScaler -> PCA(n_components=1)``, sign-oriented so Spearman
          correlation with RUL is positive (HI decreases with cycles), then min-max mapped
          using training ``[lower_quantile, upper_quantile]`` and clipped to ``[0, 1]``.
        * ``"regression"``: ``StandardScaler -> Ridge`` regressed onto a linear ``1 -> 0``
          per-unit training health target, clipped to ``[0, 1]``.
    output_col:
        Name of the appended Health Index column.
    lower_quantile, upper_quantile:
        Quantiles of the oriented PCA score used to anchor ``0.0`` and ``1.0`` (PCA mode).
    ridge_alpha:
        L2 regularization strength for ``Ridge`` (regression mode).
    random_state:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        sensor_cols: Sequence[str] | None = None,
        method: Literal["pca", "regression"] = "pca",
        output_col: str = "health_index",
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        ridge_alpha: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.sensor_cols = tuple(sensor_cols) if sensor_cols is not None else None
        self.method = method
        self.output_col = output_col
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.ridge_alpha = ridge_alpha
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any = None) -> HealthIndexTransformer:
        """Fit scaler and PCA or Ridge Health Index model strictly on training data."""
        if self.method not in ("pca", "regression"):
            raise ValueError(f"Unsupported HI method '{self.method}'; expected 'pca'/'regression'.")

        if self.sensor_cols is None:
            self.sensor_cols_ = [c for c in X.columns if c.startswith("s") and c[1:].isdigit()]
        else:
            self.sensor_cols_ = [c for c in self.sensor_cols if c in X.columns]
        if not self.sensor_cols_:
            raise ValueError("No valid sensor columns found for HealthIndexTransformer.")

        X_num = X[self.sensor_cols_].to_numpy(dtype="float64")
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_num)

        if self.method == "pca":
            self.pca_ = PCA(n_components=1, random_state=self.random_state)
            raw_pc1 = self.pca_.fit_transform(X_scaled).ravel()

            if y is not None:
                orient_target = np.asarray(y, dtype="float64")
            elif "rul_uncapped" in X.columns:
                orient_target = X["rul_uncapped"].to_numpy(dtype="float64")
            elif "rul" in X.columns:
                orient_target = X["rul"].to_numpy(dtype="float64")
            elif "cycle" in X.columns:
                orient_target = -X["cycle"].to_numpy(dtype="float64")
            else:
                orient_target = np.arange(len(X), 0, -1, dtype="float64")

            rho = _safe_spearman(raw_pc1, orient_target)
            self.sign_: float = -1.0 if rho < 0.0 else 1.0
            oriented = self.sign_ * raw_pc1

            low = float(np.quantile(oriented, self.lower_quantile))
            high = float(np.quantile(oriented, self.upper_quantile))
            if high - low < 1e-12:
                low = float(np.min(oriented))
                high = float(np.max(oriented))
            self.low_ = low
            self.high_ = high
            self.explained_variance_ratio_ = float(self.pca_.explained_variance_ratio_[0])
            self.ridge_: Ridge | None = None
        else:
            if "unit_id" in X.columns and "cycle" in X.columns:
                target = _linear_unit_health_target(X)
            elif y is not None:
                y_arr = np.asarray(y, dtype="float64")
                y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
                target = (y_arr - y_min) / max(y_max - y_min, 1e-12)
            else:
                raise ValueError(
                    "Regression HI requires 'unit_id' & 'cycle' columns in X, or explicit y."
                )
            self.ridge_ = Ridge(alpha=self.ridge_alpha, random_state=self.random_state)
            self.ridge_.fit(X_scaled, target)
            self.pca_ = None
            self.sign_ = 1.0
            self.low_ = 0.0
            self.high_ = 1.0
            self.explained_variance_ratio_ = None

        return self

    def predict_health_index(self, X: pd.DataFrame) -> np.ndarray:
        """Compute bounded ``[0, 1]`` Health Index values for ``X``."""
        check_is_fitted(self, ["sensor_cols_", "scaler_"])
        X_num = X[self.sensor_cols_].to_numpy(dtype="float64")
        X_scaled = self.scaler_.transform(X_num)

        if self.method == "pca":
            assert self.pca_ is not None
            oriented = self.sign_ * self.pca_.transform(X_scaled).ravel()
            span = max(self.high_ - self.low_, 1e-12)
            hi = (oriented - self.low_) / span
        else:
            assert self.ridge_ is not None
            hi = self.ridge_.predict(X_scaled)
        return np.clip(hi, 0.0, 1.0)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` with ``self.output_col`` appended."""
        out = X.copy()
        out[self.output_col] = self.predict_health_index(out)
        return out


def _evaluate_hi_series(df: pd.DataFrame, hi_values: np.ndarray) -> dict[str, float]:
    """Compute Spearman correlations, per-unit monotonicity, smoothness, and regime stats."""
    metrics: dict[str, float] = {}
    if "rul_uncapped" in df.columns:
        metrics["spearman_rul_uncapped"] = round(
            _safe_spearman(hi_values, df["rul_uncapped"].to_numpy(dtype="float64")), 4
        )
    if "rul" in df.columns:
        metrics["spearman_rul_capped"] = round(
            _safe_spearman(hi_values, df["rul"].to_numpy(dtype="float64")), 4
        )

    work = pd.DataFrame(
        {"unit_id": df["unit_id"].to_numpy(), "cycle": df["cycle"].to_numpy(), "hi": hi_values}
    )
    unit_monot: list[float] = []
    unit_step_mad: list[float] = []
    for _, grp in work.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=False):
        h = grp["hi"].to_numpy(dtype="float64")
        c = grp["cycle"].to_numpy(dtype="float64")
        if len(h) >= 3:
            unit_monot.append(_safe_spearman(h, -c))
            unit_step_mad.append(float(np.mean(np.abs(np.diff(h)))))
    metrics["mean_unit_monotonicity"] = round(float(np.mean(unit_monot)), 4) if unit_monot else 0.0
    metrics["mean_abs_step_noise"] = (
        round(float(np.mean(unit_step_mad)), 5) if unit_step_mad else 0.0
    )

    early_mask = df["cycle"].to_numpy() <= 20
    if np.any(early_mask):
        metrics["early_life_mean"] = round(float(np.mean(hi_values[early_mask])), 4)
    if "rul_uncapped" in df.columns:
        fail_mask = df["rul_uncapped"].to_numpy() == 0
        if np.any(fail_mask):
            metrics["failure_mean"] = round(float(np.mean(hi_values[fail_mask])), 4)
            metrics["failure_std"] = round(float(np.std(hi_values[fail_mask], ddof=1)), 4)
    return metrics


def compare_health_indices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sensor_cols: Sequence[str],
    *,
    random_state: int = 42,
    selected_method: Literal["pca", "regression"] = "pca",
) -> dict[str, Any]:
    """Fit both PCA and Regression HI on ``train_df`` and evaluate on train & test."""
    results: dict[str, Any] = {"selected_method": selected_method, "methods": {}}
    for method in ("pca", "regression"):
        hi_tf = HealthIndexTransformer(
            sensor_cols=sensor_cols,
            method=method,
            random_state=random_state,
        ).fit(train_df)
        hi_train = hi_tf.predict_health_index(train_df)
        hi_test = hi_tf.predict_health_index(test_df)

        # Last-cycle test correlation against official test RUL
        test_with_hi = test_df[["unit_id", "cycle", "rul_uncapped", "rul"]].copy()
        test_with_hi["hi"] = hi_test
        last_rows = test_with_hi.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1)

        entry: dict[str, Any] = {
            "train": _evaluate_hi_series(train_df, hi_train),
            "test_all_cycles": _evaluate_hi_series(test_df, hi_test),
            "test_last_cycle": {
                "spearman_rul_uncapped": round(
                    _safe_spearman(
                        last_rows["hi"].to_numpy(), last_rows["rul_uncapped"].to_numpy()
                    ),
                    4,
                ),
                "spearman_rul_capped": round(
                    _safe_spearman(last_rows["hi"].to_numpy(), last_rows["rul"].to_numpy()),
                    4,
                ),
            },
        }
        if method == "pca":
            evr = float(hi_tf.explained_variance_ratio_ or 0.0)
            entry["explained_variance_ratio"] = round(evr, 4)
        results["methods"][method] = entry
    return results


def engineer_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    selected_sensors: Sequence[str],
    cfg: Config,
    *,
    subset: str = "FD001",
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full Phase 2 feature engineering: physical indicators, rolling stats, and HI.

    Fits ``HealthIndexTransformer`` strictly on ``train_df`` and compares PCA vs Regression
    Health Indices. When ``save_outputs=True``, writes:
      * ``reports/metrics/health_index_comparison.json``
      * ``data/processed/train_features_{subset}.parquet``
      * ``data/processed/test_features_{subset}.parquet``
    """
    hi_method: Literal["pca", "regression"] = cfg.features.get("health_index_method", "pca")
    comparison = compare_health_indices(
        train_df,
        test_df,
        selected_sensors,
        random_state=cfg.random_state,
        selected_method=hi_method,
    )
    comparison["subset"] = subset
    comparison["n_selected_sensors"] = len(selected_sensors)

    hi_tf = HealthIndexTransformer(
        sensor_cols=selected_sensors,
        method=hi_method,
        random_state=cfg.random_state,
    ).fit(train_df)

    train_feat = add_physical_indicators(train_df)
    test_feat = add_physical_indicators(test_df)

    train_feat = add_rolling_features(
        train_feat,
        sensor_cols=selected_sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )
    test_feat = add_rolling_features(
        test_feat,
        sensor_cols=selected_sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )

    train_feat = hi_tf.transform(train_feat)
    test_feat = hi_tf.transform(test_feat)

    meta_cols = {"unit_id", "cycle", "rul_uncapped", "rul"}
    n_features = len([c for c in train_feat.columns if c not in meta_cols])
    comparison["n_engineered_features"] = n_features

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        hi_metrics_path = cfg.paths.metrics / "health_index_comparison.json"
        hi_metrics_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

        cfg.paths.processed.mkdir(parents=True, exist_ok=True)
        train_feat.to_parquet(
            cfg.paths.processed / f"train_features_{subset}.parquet", index=False
        )
        test_feat.to_parquet(
            cfg.paths.processed / f"test_features_{subset}.parquet", index=False
        )
        logger.info(
            "Engineered %d features (%s HI) for %s; saved parquets & %s.",
            n_features,
            hi_method,
            subset,
            hi_metrics_path,
        )

    return train_feat, test_feat, comparison
