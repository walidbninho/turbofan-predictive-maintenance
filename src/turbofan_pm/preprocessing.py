"""Preprocessing: RUL label computation, regime normalization, and sensor pruning."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset

logger = logging.getLogger(__name__)


def add_train_rul(train_df: pd.DataFrame, r_early: int = 125) -> pd.DataFrame:
    """Attach uncapped and piecewise-linear capped RUL labels to a training DataFrame.

    For each engine ``unit_id``:
      * ``rul_uncapped = max_cycle(unit_id) - cycle`` (reaches 0 at the failure cycle)
      * ``rul = min(rul_uncapped, r_early)`` (piecewise-linear target; flat plateau early in life)
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    out = train_df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    rul_uncapped = (max_cycles - out["cycle"]).astype("int64")
    out["rul_uncapped"] = rul_uncapped
    out["rul"] = np.minimum(rul_uncapped, int(r_early)).astype("int64")
    return out


def _align_test_rul_series(test_df: pd.DataFrame, rul_series: pd.Series) -> pd.Series:
    """Align ``rul_series`` to sorted unique ``unit_id`` values in ``test_df``."""
    unit_ids = np.sort(test_df["unit_id"].unique())
    if len(rul_series) != len(unit_ids):
        raise ValueError(
            f"Length of rul_series ({len(rul_series)}) != test unit count ({len(unit_ids)})."
        )
    if set(rul_series.index) == set(unit_ids):
        aligned = rul_series.loc[unit_ids].astype("int64")
    else:
        aligned = pd.Series(
            rul_series.to_numpy(dtype="int64"),
            index=pd.Index(unit_ids, name="unit_id"),
            name="rul",
        )
    if (aligned < 0).any():
        raise ValueError("Negative RUL values are not allowed.")
    return aligned


def map_test_last_cycle_rul(
    test_df: pd.DataFrame, rul_series: pd.Series, r_early: int = 125
) -> pd.DataFrame:
    """Map each test engine's last observed cycle to its ground-truth RUL from ``RUL_FD00x.txt``.

    Returns a DataFrame sorted by ``unit_id`` with columns:
    ``['unit_id', 'last_cycle', 'rul_uncapped', 'rul']``.
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    aligned = _align_test_rul_series(test_df, rul_series)
    last_cycles = test_df.groupby("unit_id", sort=True)["cycle"].max().astype("int64")
    rul_uncapped = aligned.to_numpy(dtype="int64")
    return pd.DataFrame(
        {
            "unit_id": last_cycles.index.to_numpy(dtype="int64"),
            "last_cycle": last_cycles.to_numpy(dtype="int64"),
            "rul_uncapped": rul_uncapped,
            "rul": np.minimum(rul_uncapped, int(r_early)).astype("int64"),
        }
    )


def add_test_rul_trajectories(
    test_df: pd.DataFrame, rul_series: pd.Series, r_early: int = 125
) -> pd.DataFrame:
    """Reconstruct full per-cycle ground-truth RUL trajectories on ``test_df``.

    For each test engine:
      * ``rul_uncapped = rul_last + (last_cycle - cycle)``
      * ``rul = min(rul_uncapped, r_early)``

    Notes
    -----
    Used **exclusively** for offline evaluation and tracking visualizations (e.g. GIF 03).
    Never pass these columns as model inputs.
    """
    if r_early <= 0:
        raise ValueError(f"r_early must be positive, got {r_early}.")
    aligned = _align_test_rul_series(test_df, rul_series)
    out = test_df.copy()
    last_cycles = out.groupby("unit_id")["cycle"].transform("max").astype("int64")
    rul_last = out["unit_id"].map(aligned).astype("int64")
    rul_uncapped = (rul_last + (last_cycles - out["cycle"])).astype("int64")
    out["rul_uncapped"] = rul_uncapped
    out["rul"] = np.minimum(rul_uncapped, int(r_early)).astype("int64")
    return out


class RegimeNormalizer(BaseEstimator, TransformerMixin):
    """Per-operating-regime sensor z-score normalizer (train-fitted, leakage-free).

    * On single-regime subsets (``FD001``, ``FD003``, ``multi_regime=False``), this transformer
      is a strict no-op (returns a copy unchanged).
    * On multi-regime subsets (``FD002``, ``FD004``, ``multi_regime=True``), it clusters
      ``op_setting_1..3`` with ``KMeans(n_clusters=n_regimes, random_state=random_state)``
      fitted on training data only, then z-scores each sensor per cluster using training means
      and standard deviations.
    """

    def __init__(
        self,
        op_cols: Sequence[str] = ("op_setting_1", "op_setting_2", "op_setting_3"),
        sensor_cols: Sequence[str] | None = None,
        multi_regime: bool = False,
        n_regimes: int = 6,
        random_state: int = 42,
        eps: float = 1e-8,
    ) -> None:
        self.op_cols = tuple(op_cols)
        self.sensor_cols = tuple(sensor_cols) if sensor_cols is not None else None
        self.multi_regime = multi_regime
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.eps = eps

    def fit(self, X: pd.DataFrame, y: Any = None) -> RegimeNormalizer:
        """Fit regime clusters and per-regime sensor mean/std on training data only."""
        _ = y
        if self.sensor_cols is None:
            self.sensor_cols_ = [
                c for c in X.columns if c.startswith("s") and c[1:].isdigit()
            ]
        else:
            self.sensor_cols_ = [c for c in self.sensor_cols if c in X.columns]

        if not self.multi_regime:
            self.kmeans_: KMeans | None = None
            self.regime_stats_: dict[int, tuple[pd.Series, pd.Series]] = {}
            return self

        op_frame = X[list(self.op_cols)].to_numpy(dtype=float)
        self.kmeans_ = KMeans(
            n_clusters=self.n_regimes, n_init=10, random_state=self.random_state
        )
        regimes = self.kmeans_.fit_predict(op_frame)
        self.regime_stats_ = {}
        for regime_id in range(self.n_regimes):
            mask = regimes == regime_id
            if not np.any(mask):
                continue
            sub = X.loc[mask, self.sensor_cols_]
            means = sub.mean(axis=0)
            stds = sub.std(axis=0, ddof=0)
            self.regime_stats_[regime_id] = (means, stds)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Normalize sensor columns per operating regime (or no-op if single-regime)."""
        check_is_fitted(self, ["sensor_cols_"])
        out = X.copy()
        if not self.multi_regime or self.kmeans_ is None:
            return out

        regimes = self.kmeans_.predict(out[list(self.op_cols)].to_numpy(dtype=float))
        for regime_id, (means, stds) in self.regime_stats_.items():
            mask = regimes == regime_id
            if not np.any(mask):
                continue
            centered = out.loc[mask, self.sensor_cols_] - means
            safe_stds = stds.where(stds >= self.eps, other=np.nan)
            scaled = (centered / safe_stds).fillna(0.0)
            out.loc[mask, self.sensor_cols_] = scaled.to_numpy(dtype=float)
        return out


class SensorPruner(BaseEstimator, TransformerMixin):
    """Drop near-constant sensors (train-fitted σ threshold) and single-regime op settings."""

    def __init__(
        self,
        std_threshold: float = 0.01,
        op_cols: Sequence[str] = ("op_setting_1", "op_setting_2", "op_setting_3"),
        sensor_cols: Sequence[str] | None = None,
        exclude_op_settings: bool = True,
    ) -> None:
        self.std_threshold = std_threshold
        self.op_cols = tuple(op_cols)
        self.sensor_cols = tuple(sensor_cols) if sensor_cols is not None else None
        self.exclude_op_settings = exclude_op_settings

    def fit(self, X: pd.DataFrame, y: Any = None) -> SensorPruner:
        """Compute per-column standard deviations on training data and select informative cols."""
        _ = y
        if self.sensor_cols is None:
            sensor_cols = [c for c in X.columns if c.startswith("s") and c[1:].isdigit()]
        else:
            sensor_cols = [c for c in self.sensor_cols if c in X.columns]
        op_cols = [c for c in self.op_cols if c in X.columns]

        candidate_cols = [*op_cols, *sensor_cols]
        stds = {c: float(X[c].std(ddof=1)) for c in candidate_cols}

        self.column_stds_: dict[str, float] = stds
        self.selected_sensors_: list[str] = [
            c for c in sensor_cols if stds[c] >= self.std_threshold
        ]
        self.pruned_sensors_: list[str] = [
            c for c in sensor_cols if stds[c] < self.std_threshold
        ]
        self.near_constant_cols_: list[str] = [
            c for c in candidate_cols if stds[c] < self.std_threshold
        ]
        if self.exclude_op_settings:
            self.excluded_op_settings_: list[str] = list(op_cols)
        else:
            self.excluded_op_settings_ = [c for c in op_cols if stds[c] < self.std_threshold]

        drop_set = set(self.pruned_sensors_) | set(self.excluded_op_settings_)
        self.dropped_columns_: list[str] = [c for c in candidate_cols if c in drop_set]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop pruned sensors and excluded operating settings from ``X``."""
        check_is_fitted(self, ["selected_sensors_", "dropped_columns_"])
        to_drop = [c for c in self.dropped_columns_ if c in X.columns]
        return X.drop(columns=to_drop).copy()


def _safe_corr(x: pd.Series, y: pd.Series, method: str) -> float | None:
    """Compute Pearson or Spearman correlation, returning None for constant series."""
    if x.nunique(dropna=True) <= 1 or y.nunique(dropna=True) <= 1:
        return None
    val = float(x.corr(y, method=method))
    return None if np.isnan(val) else val


def prepare_dataset(subset: str, cfg: Config) -> dict[str, Any]:
    """Run the full prepare stage: load, label, regime-normalize, prune, and persist outputs.

    Writes:
      * ``reports/metrics/selected_sensors.json``
      * ``data/processed/train_{subset}.parquet``
      * ``data/processed/test_{subset}.parquet``
      * ``data/processed/test_last_rul_{subset}.parquet``
    """
    train_raw, test_raw, rul_series = load_subset(subset, cfg)
    train_labeled = add_train_rul(train_raw, r_early=cfg.r_early)
    test_labeled = add_test_rul_trajectories(test_raw, rul_series, r_early=cfg.r_early)
    test_last_rul = map_test_last_cycle_rul(test_raw, rul_series, r_early=cfg.r_early)

    multi_regime = subset in set(cfg.data.get("multi_regime_subsets", []))
    exclude_ops = (not multi_regime) and bool(
        cfg.preprocessing.get("exclude_op_settings_single_regime", True)
    )
    op_cols = cfg.columns["op_settings"]
    sensor_cols = cfg.columns["sensors"]

    normalizer = RegimeNormalizer(
        op_cols=op_cols,
        sensor_cols=sensor_cols,
        multi_regime=multi_regime,
        n_regimes=int(cfg.preprocessing.get("n_regimes", 6)),
        random_state=cfg.random_state,
    )
    train_norm = normalizer.fit_transform(train_labeled)
    test_norm = normalizer.transform(test_labeled)

    pruner = SensorPruner(
        std_threshold=cfg.std_threshold,
        op_cols=op_cols,
        sensor_cols=sensor_cols,
        exclude_op_settings=exclude_ops,
    )
    train_prepared = pruner.fit_transform(train_norm)
    test_prepared = pruner.transform(test_norm)

    # Per-column statistics (computed strictly on train)
    column_stats: dict[str, dict[str, Any]] = {}
    for col in [*op_cols, *sensor_cols]:
        series = train_norm[col]
        std_val = float(series.std(ddof=1))
        meta = cfg.sensor_metadata.get(col)
        is_selected = col in pruner.selected_sensors_
        if col in pruner.excluded_op_settings_:
            reason = (
                "near_constant_and_op_setting"
                if std_val < cfg.std_threshold
                else "excluded_single_regime_op_setting"
            )
        elif col in pruner.pruned_sensors_:
            reason = "near_constant"
        else:
            reason = "selected"
        column_stats[col] = {
            "std": std_val,
            "mean": float(series.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
            "n_unique": int(series.nunique()),
            "pearson_rul": _safe_corr(series, train_norm["rul"], method="pearson"),
            "spearman_rul": _safe_corr(series, train_norm["rul"], method="spearman"),
            "selected": is_selected,
            "reason": reason,
            "symbol": meta.symbol if meta else col,
            "unit": meta.unit if meta else "–",
            "subsystem": meta.subsystem if meta else "Operating setting",
        }

    train_lifetimes = train_raw.groupby("unit_id")["cycle"].max()
    test_lengths = test_raw.groupby("unit_id")["cycle"].max()

    summary: dict[str, Any] = {
        "subset": subset,
        "multi_regime": multi_regime,
        "std_threshold": cfg.std_threshold,
        "r_early": cfg.r_early,
        "selected_sensors": pruner.selected_sensors_,
        "pruned_sensors": pruner.pruned_sensors_,
        "excluded_op_settings": pruner.excluded_op_settings_,
        "near_constant_columns": pruner.near_constant_cols_,
        "dropped_columns": pruner.dropped_columns_,
        "dataset_metadata": {
            "n_train_rows": int(len(train_raw)),
            "n_train_units": int(train_raw["unit_id"].nunique()),
            "n_test_rows": int(len(test_raw)),
            "n_test_units": int(test_raw["unit_id"].nunique()),
            "train_lifetime_min": int(train_lifetimes.min()),
            "train_lifetime_max": int(train_lifetimes.max()),
            "train_lifetime_mean": round(float(train_lifetimes.mean()), 4),
            "test_length_min": int(test_lengths.min()),
            "test_length_max": int(test_lengths.max()),
            "test_rul_min": int(rul_series.min()),
            "test_rul_max": int(rul_series.max()),
            "test_rul_above_cap": int((rul_series > cfg.r_early).sum()),
        },
        "column_stats": column_stats,
    }

    cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.paths.metrics / "selected_sensors.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    train_prepared.to_parquet(cfg.paths.processed / f"train_{subset}.parquet", index=False)
    test_prepared.to_parquet(cfg.paths.processed / f"test_{subset}.parquet", index=False)
    test_last_rul.to_parquet(
        cfg.paths.processed / f"test_last_rul_{subset}.parquet", index=False
    )

    logger.info(
        "Prepared %s: %d selected sensors, %d pruned sensors; saved to %s and %s.",
        subset,
        len(pruner.selected_sensors_),
        len(pruner.pruned_sensors_),
        metrics_path,
        cfg.paths.processed,
    )
    return summary
