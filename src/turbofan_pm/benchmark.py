"""Multi-regime benchmark across NASA C-MAPSS subsets FD001–FD004 (Stretch S1).

Runs the leakage-free PHM pipeline (train-fitted KMeans regime normalization on
FD002/FD004, train-fitted sensor pruning, causal rolling/EMA/slope features,
physical indicators, and Ridge Health Index) with 5-fold ``GroupKFold(unit_id)``
cross-validation and official last-cycle test evaluation for fast, strong
scikit-learn models (``Ridge`` and ``HistGradientBoosting``).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.evaluation import compute_all_metrics, evaluate_test_last_cycle
from turbofan_pm.features import (
    PHYSICAL_INDICATOR_NAMES,
    HealthIndexTransformer,
    add_physical_indicators,
    add_rolling_features,
)
from turbofan_pm.models import get_feature_columns
from turbofan_pm.preprocessing import (
    RegimeNormalizer,
    SensorPruner,
    add_test_rul_trajectories,
    add_train_rul,
    map_test_last_cycle_rul,
)
from turbofan_pm.reliability import b_life, extract_unit_lifetimes, fit_weibull, mttf
from turbofan_pm.visualization.style import (
    PALETTE,
    add_title_and_caption,
    apply_style,
    save_figure,
)

logger = logging.getLogger(__name__)

SUBSET_METADATA: dict[str, dict[str, Any]] = {
    "FD001": {
        "operating_regimes": 1,
        "fault_modes": "HPC degradation",
        "short_tag": "1 cond · 1 fault",
    },
    "FD002": {
        "operating_regimes": 6,
        "fault_modes": "HPC degradation",
        "short_tag": "6 cond · 1 fault",
    },
    "FD003": {
        "operating_regimes": 1,
        "fault_modes": "HPC + Fan degradation",
        "short_tag": "1 cond · 2 faults",
    },
    "FD004": {
        "operating_regimes": 6,
        "fault_modes": "HPC + Fan degradation",
        "short_tag": "6 cond · 2 faults",
    },
}


def build_benchmark_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Return fast, high-performing sklearn pipelines for multi-subset benchmarking."""
    return {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=random_state)),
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


def prepare_subset_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    rul_series: pd.Series,
    subset: str,
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], bool]:
    """Run leakage-free preprocessing + causal feature engineering for any C-MAPSS subset.

    On multi-regime subsets (``FD002``, ``FD004``), physical indicators are computed on
    positive raw physical units *before* per-regime z-score normalization so ratio
    denominators never cross zero, and both sensors and indicators are normalized per
    KMeans operating cluster fitted strictly on training data.
    """
    train_labeled = add_train_rul(train_raw, r_early=cfg.r_early)
    test_labeled = add_test_rul_trajectories(test_raw, rul_series, r_early=cfg.r_early)
    test_last_rul = map_test_last_cycle_rul(test_raw, rul_series, r_early=cfg.r_early)

    multi_regime = subset in set(cfg.data.get("multi_regime_subsets", []))
    op_cols = cfg.columns["op_settings"]
    sensor_cols = cfg.columns["sensors"]

    if multi_regime:
        # Compute thermodynamic ratios in physical units before per-regime z-scoring
        train_phys = add_physical_indicators(train_labeled)
        test_phys = add_physical_indicators(test_labeled)
        ind_cols = [c for c in PHYSICAL_INDICATOR_NAMES if c in train_phys.columns]

        normalizer = RegimeNormalizer(
            op_cols=op_cols,
            sensor_cols=[*sensor_cols, *ind_cols],
            multi_regime=True,
            n_regimes=int(cfg.preprocessing.get("n_regimes", 6)),
            random_state=cfg.random_state,
        )
        train_norm = normalizer.fit_transform(train_phys)
        test_norm = normalizer.transform(test_phys)

        pruner = SensorPruner(
            std_threshold=cfg.std_threshold,
            op_cols=op_cols,
            sensor_cols=sensor_cols,
            exclude_op_settings=True,
        )
        train_prep = pruner.fit_transform(train_norm)
        test_prep = pruner.transform(test_norm)
        selected_sensors = list(pruner.selected_sensors_)
    else:
        normalizer = RegimeNormalizer(
            op_cols=op_cols,
            sensor_cols=sensor_cols,
            multi_regime=False,
            n_regimes=int(cfg.preprocessing.get("n_regimes", 6)),
            random_state=cfg.random_state,
        )
        train_norm = normalizer.fit_transform(train_labeled)
        test_norm = normalizer.transform(test_labeled)

        pruner = SensorPruner(
            std_threshold=cfg.std_threshold,
            op_cols=op_cols,
            sensor_cols=sensor_cols,
            exclude_op_settings=True,
        )
        train_prep = pruner.fit_transform(train_norm)
        test_prep = pruner.transform(test_norm)
        selected_sensors = list(pruner.selected_sensors_)

        train_prep = add_physical_indicators(train_prep)
        test_prep = add_physical_indicators(test_prep)

    train_feat = add_rolling_features(
        train_prep,
        sensor_cols=selected_sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )
    test_feat = add_rolling_features(
        test_prep,
        sensor_cols=selected_sensors,
        windows=cfg.windows,
        slope_window=cfg.slope_window,
    )

    hi_method: Literal["pca", "regression"] = cfg.features.get("health_index_method", "regression")
    hi_tf = HealthIndexTransformer(
        sensor_cols=selected_sensors,
        method=hi_method,
        random_state=cfg.random_state,
    ).fit(train_feat)
    train_feat = hi_tf.transform(train_feat)
    test_feat = hi_tf.transform(test_feat)

    return train_feat, test_feat, test_last_rul, selected_sensors, multi_regime


def benchmark_subset(
    subset: str,
    cfg: Config,
    *,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Run CV + official last-cycle test evaluation and Weibull fit on one subset."""
    t_sub0 = time.perf_counter()
    train_raw, test_raw, rul_series = load_subset(subset, cfg)
    train_feat, test_feat, test_last_rul, selected_sensors, multi_regime = prepare_subset_features(
        train_raw, test_raw, rul_series, subset, cfg
    )

    # Weibull fleet reliability on complete train run-to-failure lifetimes
    lifetimes = extract_unit_lifetimes(train_raw)
    wb = fit_weibull(lifetimes)
    wb_summary = {
        "beta": round(wb.beta, 4),
        "eta": round(wb.eta, 4),
        "B10": round(b_life(0.10, wb.beta, wb.eta), 2),
        "B50": round(b_life(0.50, wb.beta, wb.eta), 2),
        "MTTF": round(mttf(wb.beta, wb.eta), 2),
        "regime": wb.regime,
    }

    feature_cols = get_feature_columns(train_feat)
    X_train = train_feat[feature_cols].to_numpy(dtype=float)
    y_train = train_feat["rul"].to_numpy(dtype=float)
    groups = train_feat["unit_id"].to_numpy()
    X_test = test_feat[feature_cols].to_numpy(dtype=float)

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(X_train, y_train, groups))
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        overlap = np.intersect1d(groups[tr_idx], groups[va_idx])
        if overlap.size > 0:
            raise RuntimeError(f"Leakage in {subset} fold {fold_idx}: {overlap.tolist()}")

    models = build_benchmark_models(cfg.random_state)
    model_results: dict[str, dict[str, Any]] = {}

    for model_name, pipe in models.items():
        cv_rmses: list[float] = []
        cv_maes: list[float] = []
        cv_r2s: list[float] = []
        cv_nasas: list[float] = []
        t0 = time.perf_counter()
        for tr_idx, va_idx in splits:
            est = clone(pipe).fit(X_train[tr_idx], y_train[tr_idx])
            yp_va = np.clip(est.predict(X_train[va_idx]), 0.0, None)
            m = compute_all_metrics(y_train[va_idx], yp_va)
            cv_rmses.append(m["rmse"])
            cv_maes.append(m["mae"])
            cv_r2s.append(m["r2"])
            cv_nasas.append(m["nasa_score"])
        cv_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        full_est = clone(pipe).fit(X_train, y_train)
        fit_sec = time.perf_counter() - t1
        yp_test = full_est.predict(X_test)
        test_eval = evaluate_test_last_cycle(
            test_feat, yp_test, test_last_rul, r_early=cfg.r_early, clip_zero=True
        )

        model_results[model_name] = {
            "cv": {
                "rmse_mean": round(float(np.mean(cv_rmses)), 4),
                "rmse_std": round(float(np.std(cv_rmses, ddof=1)), 4),
                "mae_mean": round(float(np.mean(cv_maes)), 4),
                "r2_mean": round(float(np.mean(cv_r2s)), 4),
                "nasa_score_mean": round(float(np.mean(cv_nasas)), 2),
                "cv_time_s": round(float(cv_sec), 2),
            },
            "test_uncapped": {k: round(float(v), 4) for k, v in test_eval["uncapped"].items()},
            "test_capped": {k: round(float(v), 4) for k, v in test_eval["capped"].items()},
            "full_fit_time_s": round(float(fit_sec), 2),
        }
        logger.info(
            "[%s | %s] CV RMSE=%.2f±%.2f | Test Uncapped RMSE=%.2f, NASA=%.1f | "
            "Test Capped RMSE=%.2f, NASA=%.1f (%.1fs)",
            subset,
            model_name,
            model_results[model_name]["cv"]["rmse_mean"],
            model_results[model_name]["cv"]["rmse_std"],
            model_results[model_name]["test_uncapped"]["rmse"],
            model_results[model_name]["test_uncapped"]["nasa_score"],
            model_results[model_name]["test_capped"]["rmse"],
            model_results[model_name]["test_capped"]["nasa_score"],
            cv_sec + fit_sec,
        )

    best_model = min(
        model_results, key=lambda m_name: model_results[m_name]["test_uncapped"]["rmse"]
    )
    meta = SUBSET_METADATA.get(
        subset, {"operating_regimes": 6 if multi_regime else 1, "fault_modes": "Unknown"}
    )

    return {
        "subset": subset,
        "operating_regimes": meta["operating_regimes"],
        "fault_modes": meta["fault_modes"],
        "multi_regime_normalization": multi_regime,
        "n_train_units": int(train_raw["unit_id"].nunique()),
        "n_test_units": int(test_raw["unit_id"].nunique()),
        "n_train_rows": int(len(train_raw)),
        "n_test_rows": int(len(test_raw)),
        "n_selected_sensors": len(selected_sensors),
        "selected_sensors": selected_sensors,
        "n_features": len(feature_cols),
        "n_test_units_above_cap": int((rul_series > cfg.r_early).sum()),
        "weibull": wb_summary,
        "best_model_by_test_rmse": best_model,
        "models": model_results,
        "elapsed_seconds": round(time.perf_counter() - t_sub0, 2),
    }


def run_multiregime_benchmark(
    cfg: Config,
    *,
    subsets: Sequence[str] = ("FD001", "FD002", "FD003", "FD004"),
    n_splits: int = 5,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run the multi-regime benchmark across all requested C-MAPSS subsets."""
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for subset in subsets:
        sub_res = benchmark_subset(subset, cfg, n_splits=n_splits)
        results[subset] = sub_res
        for model_name, m_data in sub_res["models"].items():
            csv_rows.append(
                {
                    "subset": subset,
                    "operating_regimes": sub_res["operating_regimes"],
                    "fault_modes": sub_res["fault_modes"],
                    "n_train_units": sub_res["n_train_units"],
                    "n_test_units": sub_res["n_test_units"],
                    "n_selected_sensors": sub_res["n_selected_sensors"],
                    "n_features": sub_res["n_features"],
                    "weibull_beta": sub_res["weibull"]["beta"],
                    "weibull_mttf": sub_res["weibull"]["MTTF"],
                    "model": model_name,
                    "cv_rmse_mean": m_data["cv"]["rmse_mean"],
                    "cv_rmse_std": m_data["cv"]["rmse_std"],
                    "test_uncapped_rmse": m_data["test_uncapped"]["rmse"],
                    "test_uncapped_mae": m_data["test_uncapped"]["mae"],
                    "test_uncapped_r2": m_data["test_uncapped"]["r2"],
                    "test_uncapped_nasa": m_data["test_uncapped"]["nasa_score"],
                    "test_capped_rmse": m_data["test_capped"]["rmse"],
                    "test_capped_mae": m_data["test_capped"]["mae"],
                    "test_capped_r2": m_data["test_capped"]["r2"],
                    "test_capped_nasa": m_data["test_capped"]["nasa_score"],
                    "full_fit_time_s": m_data["full_fit_time_s"],
                }
            )

    payload: dict[str, Any] = {
        "r_early": cfg.r_early,
        "cv_splits": n_splits,
        "n_regimes_kmeans": int(cfg.preprocessing.get("n_regimes", 6)),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "subsets": results,
    }

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        json_path = cfg.paths.metrics / "multiregime_benchmark.json"
        csv_path = cfg.paths.metrics / "multiregime_benchmark.csv"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
        logger.info("Saved multi-regime benchmark to %s and %s", json_path, csv_path)

    return payload


def plot_multiregime_benchmark(
    benchmark_data: dict[str, Any],
    cfg: Config,
    *,
    output_path: Path | None = None,
) -> Path:
    """Plot 10: Multi-regime FD001–FD004 benchmark (Test RMSE & NASA Score, Ridge vs HGB)."""
    apply_style()
    subsets_dict: dict[str, Any] = benchmark_data["subsets"]
    subset_names = list(subsets_dict.keys())
    x = np.arange(len(subset_names))
    width = 0.34

    ridge_rmse_unc = [
        subsets_dict[s]["models"]["Ridge"]["test_uncapped"]["rmse"] for s in subset_names
    ]
    hgb_rmse_unc = [
        subsets_dict[s]["models"]["HistGradientBoosting"]["test_uncapped"]["rmse"]
        for s in subset_names
    ]
    ridge_rmse_cap = [
        subsets_dict[s]["models"]["Ridge"]["test_capped"]["rmse"] for s in subset_names
    ]
    hgb_rmse_cap = [
        subsets_dict[s]["models"]["HistGradientBoosting"]["test_capped"]["rmse"]
        for s in subset_names
    ]
    ridge_nasa = [
        subsets_dict[s]["models"]["Ridge"]["test_uncapped"]["nasa_score"] for s in subset_names
    ]
    hgb_nasa = [
        subsets_dict[s]["models"]["HistGradientBoosting"]["test_uncapped"]["nasa_score"]
        for s in subset_names
    ]

    x_labels = [
        f"{s}\n({SUBSET_METADATA[s]['short_tag']}\nN={subsets_dict[s]['n_test_units']})"
        for s in subset_names
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.19, wspace=0.24)

    # Panel A: Test Uncapped RMSE (bars) + Capped RMSE (diamond markers)
    b1 = ax1.bar(
        x - width / 2,
        ridge_rmse_unc,
        width=width,
        color=PALETTE["blue"],
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        label="Ridge (Uncapped RMSE)",
    )
    b2 = ax1.bar(
        x + width / 2,
        hgb_rmse_unc,
        width=width,
        color=PALETTE["teal"],
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        label="HistGradientBoosting (Uncapped RMSE)",
    )
    ax1.scatter(
        x - width / 2,
        ridge_rmse_cap,
        marker="D",
        s=36,
        color=PALETTE["amber"],
        edgecolors=PALETTE["navy"],
        linewidths=0.6,
        zorder=5,
        label="Capped RMSE (R_early = 125)",
    )
    ax1.scatter(
        x + width / 2,
        hgb_rmse_cap,
        marker="D",
        s=36,
        color=PALETTE["amber"],
        edgecolors=PALETTE["navy"],
        linewidths=0.6,
        zorder=5,
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.65,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=PALETTE["navy"],
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.5)
    ax1.set_ylabel("Official Last-Cycle Test RMSE (cycles)")
    ax1.set_ylim(0, max(max(ridge_rmse_unc), max(hgb_rmse_unc)) * 1.24)
    ax1.set_title("A. Test RMSE Across Operating Regimes & Fault Modes", fontsize=10.6)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Test Uncapped NASA PHM08 Score (log scale)
    n1 = ax2.bar(
        x - width / 2,
        ridge_nasa,
        width=width,
        color=PALETTE["blue"],
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        label="Ridge",
    )
    n2 = ax2.bar(
        x + width / 2,
        hgb_nasa,
        width=width,
        color=PALETTE["teal"],
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        label="HistGradientBoosting",
    )
    ax2.set_yscale("log")
    for bars in (n1, n2):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:,.0f}" if h >= 1000 else f"{h:.0f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.14,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=PALETTE["navy"],
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.5)
    ax2.set_ylabel("Official Test NASA PHM08 Score (log scale, lower is better)")
    ax2.set_ylim(100, max(max(ridge_nasa), max(hgb_nasa)) * 3.0)
    ax2.set_title("B. Asymmetric Test NASA Score (Sum Over Test Fleet)", fontsize=10.6)
    ax2.legend(loc="upper left", fontsize=8.2)

    # Compact Weibull summary strip in bottom-left margin
    wb_parts = [
        f"{s}: β={subsets_dict[s]['weibull']['beta']:.2f}, "
        f"MTTF={subsets_dict[s]['weibull']['MTTF']:.0f} cyc"
        for s in subset_names
    ]
    fig.text(
        0.02,
        0.015,
        "Fleet Weibull (complete train): " + "  |  ".join(wb_parts),
        ha="left",
        va="bottom",
        fontsize=7.9,
        color=PALETTE["slate"],
    )

    add_title_and_caption(
        fig,
        "NASA C-MAPSS Multi-Regime Benchmark (FD001–FD004)",
        subtitle=(
            "Train-fitted KMeans (k=6) regime z-scoring on FD002/FD004 · "
            "Causal features + Ridge HI · Official last-cycle test evaluation"
        ),
        subset="FD001–FD004",
    )

    out = output_path or (cfg.paths.plots / "10_multiregime_benchmark.png")
    return save_figure(
        fig,
        out,
        dpi=180,
        max_mb=float(cfg.viz.get("png_max_mb", 1.5)),
    )
