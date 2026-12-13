"""Static publication-grade PHM plots (Plots 01–09)."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.features import HealthIndexTransformer
from turbofan_pm.preprocessing import SensorPruner, add_train_rul
from turbofan_pm.reliability import (
    b_life,
    bootstrap_weibull_ci,
    extract_unit_lifetimes,
    fit_weibull,
    fit_weibull_censored,
    hazard_h,
    ks_goodness_of_fit,
    mttf,
    reliability_R,
    weibull_probability_plot_data,
)
from turbofan_pm.visualization.style import (
    PALETTE,
    SUBSYSTEM_COLORS,
    add_title_and_caption,
    apply_style,
    save_figure,
)

logger = logging.getLogger(__name__)

# Six physically diverse informative sensors for Plot 02 (covers 5 subsystems & both drift signs)
KEY_TRAJECTORY_SENSORS: tuple[str, ...] = ("s11", "s4", "s12", "s7", "s15", "s21")


def _sensor_label(sensor: str, cfg: Config, *, include_unit: bool = True) -> str:
    """Format a concise physical sensor label like ``s11 (Ps30, psia)``."""
    meta = cfg.sensor_metadata.get(sensor)
    if meta is None:
        return sensor
    if include_unit and meta.unit != "–":
        return f"{sensor} ({meta.symbol}, {meta.unit})"
    return f"{sensor} ({meta.symbol})"


def plot_sensor_overview(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 01: Per-sensor standard deviation (log scale) & correlation with capped RUL."""
    apply_style()
    labeled = train_df if "rul" in train_df.columns else add_train_rul(train_df, cfg.r_early)
    sensors = cfg.columns["sensors"]

    pruner = SensorPruner(
        std_threshold=cfg.std_threshold,
        op_cols=cfg.columns["op_settings"],
        sensor_cols=sensors,
        exclude_op_settings=True,
    ).fit(labeled)

    rows = []
    for s in sensors:
        series = labeled[s]
        std_val = float(series.std(ddof=1))
        is_sel = s in pruner.selected_sensors_
        if series.nunique(dropna=True) > 1:
            spearman = float(series.corr(labeled["rul"], method="spearman"))
            pearson = float(series.corr(labeled["rul"], method="pearson"))
        else:
            spearman = 0.0
            pearson = 0.0
        meta = cfg.sensor_metadata[s]
        rows.append(
            {
                "sensor": s,
                "label": _sensor_label(s, cfg, include_unit=True),
                "symbol": meta.symbol,
                "subsystem": meta.subsystem,
                "std": std_val,
                "spearman": spearman,
                "pearson": pearson,
                "abs_spearman": abs(spearman),
                "selected": is_sel,
            }
        )

    stats_df = pd.DataFrame(rows)
    # Sort: selected sensors by |Spearman| descending, then pruned sensors by std descending
    stats_df = stats_df.sort_values(
        by=["selected", "abs_spearman", "std"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    y_pos = np.arange(len(stats_df))
    colors = [
        SUBSYSTEM_COLORS.get(sub, PALETTE["blue"]) if sel else PALETTE["light_grey"]
        for sub, sel in zip(stats_df["subsystem"], stats_df["selected"], strict=True)
    ]

    fig, (ax_std, ax_corr) = plt.subplots(
        1, 2, figsize=(14.2, 8.6), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15]}
    )
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.19, wspace=0.07)

    # Left panel: Standard deviation (log scale) with floor for σ = 0
    floor_val = 1e-4
    plot_stds = np.maximum(stats_df["std"].to_numpy(), floor_val)
    ax_std.barh(y_pos, plot_stds, color=colors, edgecolor="none", height=0.72)
    ax_std.set_xscale("log")
    ax_std.set_xlim(floor_val * 0.8, max(plot_stds.max() * 4.5, 100.0))
    ax_std.axvline(
        cfg.std_threshold,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.5,
        label=f"Pruning threshold (σ = {cfg.std_threshold})",
    )
    ax_std.set_yticks(y_pos)
    ax_std.set_yticklabels(stats_df["label"])
    ax_std.invert_yaxis()
    ax_std.set_xlabel("Training Standard Deviation σ (log scale, physical units)")
    ax_std.set_title("A. Sensor Variability & Near-Constant Pruning")
    ax_std.legend(loc="lower right")

    for i, row in stats_df.iterrows():
        if not row["selected"]:
            tag = "σ = 0 (pruned)" if row["std"] < 1e-9 else f"σ = {row['std']:.4f} (pruned)"
            ax_std.text(
                max(row["std"], floor_val) * 1.25,
                i,
                tag,
                va="center",
                ha="left",
                fontsize=7.8,
                color=PALETTE["slate"],
                style="italic",
            )
        else:
            ax_std.text(
                row["std"] * 1.18,
                i,
                f"{row['std']:.2f}" if row["std"] >= 0.1 else f"{row['std']:.3f}",
                va="center",
                ha="left",
                fontsize=7.8,
                color=PALETTE["slate"],
            )

    # Right panel: Correlation with capped RUL
    ax_corr.axvline(0.0, color=PALETTE["slate"], linewidth=0.9)
    ax_corr.barh(
        y_pos,
        stats_df["spearman"],
        color=colors,
        alpha=0.88,
        height=0.72,
        label="Spearman ρ (rank)",
    )
    sel_mask = stats_df["selected"].to_numpy()
    ax_corr.scatter(
        stats_df.loc[sel_mask, "pearson"],
        y_pos[sel_mask],
        color=PALETTE["navy"],
        marker="D",
        s=26,
        zorder=5,
        label="Pearson r (linear)",
    )
    ax_corr.set_xlim(-1.12, 1.12)
    ax_corr.set_xlabel(f"Correlation with Capped RUL (R_early = {cfg.r_early} cycles)")
    ax_corr.set_title("B. Monotonic & Linear Correlation with RUL")
    ax_corr.legend(loc="lower left")

    for i, row in stats_df.iterrows():
        if not row["selected"]:
            ax_corr.text(
                0.03,
                i,
                "Pruned (no degradation signal)",
                va="center",
                ha="left",
                fontsize=7.8,
                color=PALETTE["muted"],
                style="italic",
            )
        else:
            val = row["spearman"]
            if val >= 0:
                anchor = max(val, row["pearson"]) + 0.055
                ha = "left"
            else:
                anchor = min(val, row["pearson"]) - 0.055
                ha = "right"
            ax_corr.text(
                anchor,
                i,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=7.8,
                color=PALETTE["navy"],
            )

    # Shared subsystem color legend at bottom
    active_subsystems = list(
        dict.fromkeys(stats_df.loc[stats_df["selected"], "subsystem"].tolist())
    )
    legend_handles = [
        mpatches.Patch(color=SUBSYSTEM_COLORS[sub], label=sub) for sub in active_subsystems
    ]
    legend_handles.append(mpatches.Patch(color=PALETTE["light_grey"], label="Pruned (σ < 0.01)"))
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.042),
        ncol=len(legend_handles),
        frameon=True,
        title="Engine Subsystem",
        title_fontsize=8.8,
        fontsize=8.4,
    )

    n_sel = int(stats_df["selected"].sum())
    n_pruned = len(stats_df) - n_sel
    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Sensor Variability & RUL Correlation Overview",
        subtitle=(
            f"{n_sel} informative sensors retained (colored by subsystem) · "
            f"{n_pruned} near-constant sensors pruned (σ < {cfg.std_threshold})"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "01_sensor_overview.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 180), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_degradation_trajectories(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    sensors: tuple[str, ...] = KEY_TRAJECTORY_SENSORS,
    output_path: Path | None = None,
) -> Path:
    """Plot 02: Multi-panel sensor degradation trajectories aligned to failure cycle."""
    apply_style()
    labeled = (
        train_df if "rul_uncapped" in train_df.columns else add_train_rul(train_df, cfg.r_early)
    )
    df = labeled.copy()
    df["cycles_to_failure"] = -df["rul_uncapped"]

    n_units = int(df["unit_id"].nunique())
    min_support = max(2, min(10, n_units // 2))
    x_min = -min(260, int(df["rul_uncapped"].max()))

    fig, axes = plt.subplots(2, 3, figsize=(14.2, 8.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.155, wspace=0.22, hspace=0.28)

    for ax, sensor in zip(axes.flat, sensors, strict=True):
        meta = cfg.sensor_metadata[sensor]
        color = SUBSYSTEM_COLORS.get(meta.subsystem, PALETTE["blue"])

        # Faint individual engine trajectories
        for _, grp in df.groupby("unit_id", sort=False):
            sub_g = grp[grp["cycles_to_failure"] >= x_min]
            ax.plot(
                sub_g["cycles_to_failure"],
                sub_g[sensor],
                color=color,
                alpha=0.12,
                linewidth=0.75,
            )

        # Fleet mean ± 1σ aligned to failure cycle
        agg = (
            df[df["cycles_to_failure"] >= x_min]
            .groupby("cycles_to_failure")[sensor]
            .agg(["mean", "std", "count"])
        )
        agg = agg[agg["count"] >= min_support]
        if not agg.empty:
            x_vals = agg.index.to_numpy()
            mean_vals = agg["mean"].to_numpy()
            std_vals = agg["std"].fillna(0.0).to_numpy()
            ax.fill_between(
                x_vals,
                mean_vals - std_vals,
                mean_vals + std_vals,
                color=color,
                alpha=0.22,
                linewidth=0,
            )
            ax.plot(x_vals, mean_vals, color=PALETTE["navy"], linewidth=2.0)

        # Vertical knee line at R_early = 125 cycles before failure
        ax.axvline(
            -cfg.r_early,
            color=PALETTE["vermilion"],
            linestyle="--",
            linewidth=1.35,
            alpha=0.9,
        )
        ax.axvline(0, color=PALETTE["slate"], linestyle=":", linewidth=1.0, alpha=0.8)

        unit_str = f" ({meta.unit})" if meta.unit != "–" else ""
        ax.set_title(f"{sensor} — {meta.symbol} [{meta.subsystem}]", color=PALETTE["navy"])
        ax.set_ylabel(f"{meta.symbol}{unit_str}", fontsize=9.2)
        ax.set_xlim(x_min, 5)

    for ax in axes[1, :]:
        ax.set_xlabel("Cycles to Failure (−RUL_uncapped; 0 = failure)")

    # Shared legend
    handles = [
        Line2D(
            [0],
            [0],
            color=PALETTE["blue"],
            alpha=0.35,
            lw=1.2,
            label=f"Individual engines (N = {n_units})",
        ),
        Line2D([0], [0], color=PALETTE["navy"], lw=2.0, label="Fleet mean"),
        mpatches.Patch(color=PALETTE["blue"], alpha=0.22, label="Fleet ±1σ band"),
        Line2D(
            [0],
            [0],
            color=PALETTE["vermilion"],
            ls="--",
            lw=1.4,
            label=f"R_early = {cfg.r_early} cycles (degradation onset knee)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.032),
        ncol=4,
        frameon=True,
    )

    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Key Sensor Degradation Trajectories Aligned to Failure",
        subtitle=(
            "Sensors remain nearly flat during early healthy operation and accelerate "
            f"monotonically within the last ~{cfg.r_early} cycles before failure"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "02_degradation_trajectories.png")
    return save_figure(
        fig, out, dpi=int(cfg.viz.get("dpi", 150)), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_rul_target_piecewise(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 03: Educational comparison of raw linear RUL vs piecewise-linear capped RUL."""
    apply_style()
    labeled = train_df if "rul" in train_df.columns else add_train_rul(train_df, cfg.r_early)
    lifetimes = labeled.groupby("unit_id")["cycle"].max().sort_values()

    # Select short-, medium-, and long-life representative units
    short_id = int(lifetimes.index[0])
    med_id = int(lifetimes.index[len(lifetimes) // 2])
    long_id = int(lifetimes.index[-1])
    sample_specs = [
        (short_id, "Short-life engine", PALETTE["vermilion"]),
        (med_id, "Median-life engine", PALETTE["blue"]),
        (long_id, "Long-life engine", PALETTE["teal"]),
    ]

    fig, (ax_rul, ax_hist) = plt.subplots(
        1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.16, wspace=0.22)

    # Left panel: raw linear vs piecewise-linear capped RUL
    max_life = int(lifetimes.max())
    ax_rul.axhspan(
        cfg.r_early,
        max_life * 1.04,
        color=PALETTE["panel_bg"],
        alpha=0.85,
        zorder=0,
    )
    ax_rul.axhline(
        cfg.r_early,
        color=PALETTE["amber"],
        linestyle="--",
        linewidth=1.6,
        label=f"Piecewise cap R_early = {cfg.r_early} cycles",
    )

    for unit_id, role, color in sample_specs:
        grp = labeled[labeled["unit_id"] == unit_id]
        life = int(grp["cycle"].max())
        ax_rul.plot(
            grp["cycle"],
            grp["rul_uncapped"],
            color=color,
            linestyle=":",
            linewidth=1.5,
            alpha=0.75,
        )
        ax_rul.plot(
            grp["cycle"],
            grp["rul"],
            color=color,
            linestyle="-",
            linewidth=2.3,
            label=f"Unit {unit_id} ({role}, life = {life} cyc)",
        )

    ax_rul.annotate(
        "Healthy cruise plateau\n(degradation unobservable;\ntarget capped at 125)",
        xy=(max_life * 0.25, cfg.r_early + 2),
        xytext=(max_life * 0.27, max_life * 0.78),
        fontsize=8.6,
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFFFF", "ec": PALETTE["light_grey"]},
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.1},
    )
    ax_rul.annotate(
        "Active wear-out ramp\n(linear 125 → 0)",
        xy=(max_life - 60, 60),
        xytext=(max_life * 0.62, 195),
        fontsize=8.6,
        color=PALETTE["navy"],
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFFFF", "ec": PALETTE["light_grey"]},
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.1},
    )

    ax_rul.set_xlim(0, max_life * 1.03)
    ax_rul.set_ylim(-5, max_life * 1.04)
    ax_rul.set_xlabel("Operating Cycle")
    ax_rul.set_ylabel("Remaining Useful Life (cycles)")
    ax_rul.set_title("A. Raw Linear (dotted) vs Piecewise-Linear Capped RUL (solid)")
    ax_rul.legend(loc="upper right", fontsize=8.3)

    # Right panel: Fleet lifetime distribution showing why R_early = 125 < min lifetime
    bins = min(20, max(6, len(lifetimes) // 5))
    ax_hist.hist(
        lifetimes.to_numpy(),
        bins=bins,
        color=PALETTE["sky"],
        edgecolor=PALETTE["navy"],
        alpha=0.78,
        linewidth=0.7,
    )
    mean_life = float(lifetimes.mean())
    min_life = int(lifetimes.min())
    ax_hist.axvline(
        cfg.r_early,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.8,
        label=f"R_early cap = {cfg.r_early} cyc",
    )
    ax_hist.axvline(
        mean_life,
        color=PALETTE["navy"],
        linestyle="-",
        linewidth=1.8,
        label=f"Fleet mean = {mean_life:.1f} cyc",
    )
    ax_hist.set_xlabel("Engine Run-to-Failure Lifetime (cycles)")
    ax_hist.set_ylabel("Number of Engines")
    ax_hist.set_title(f"B. Train Lifetime Distribution (N = {len(lifetimes)}, min = {min_life})")
    ax_hist.legend(loc="upper right", fontsize=8.5)

    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Piecewise-Linear RUL Target Formulation",
        subtitle=(
            f"Capping early-life RUL at R_early = {cfg.r_early} cycles reflects physical "
            f"unobservability of wear before onset (min train life = {min_life} > {cfg.r_early})"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "03_rul_target_piecewise.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 180), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_health_index(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 04: Fleet Health Index HI(t) trajectories & early-life vs failure distributions."""
    apply_style()
    df = train_df if "rul_uncapped" in train_df.columns else add_train_rul(train_df, cfg.r_early)
    hi_method = cfg.features.get("health_index_method", "regression")

    if "health_index" not in df.columns:
        pruner = SensorPruner(
            std_threshold=cfg.std_threshold,
            op_cols=cfg.columns["op_settings"],
            sensor_cols=cfg.columns["sensors"],
            exclude_op_settings=True,
        ).fit(df)
        hi_tf = HealthIndexTransformer(
            sensor_cols=pruner.selected_sensors_,
            method=hi_method,
            random_state=cfg.random_state,
        )
        df = hi_tf.fit_transform(df)

    lifetimes = df.groupby("unit_id")["cycle"].max().sort_values()
    n_units = int(len(lifetimes))
    min_support = max(2, min(10, n_units // 2))

    short_id = int(lifetimes.index[0])
    med_id = int(lifetimes.index[n_units // 2])
    long_id = int(lifetimes.index[-1])
    sample_specs = [
        (short_id, "Short-life", PALETTE["vermilion"]),
        (med_id, "Median-life", PALETTE["blue"]),
        (long_id, "Long-life", PALETTE["teal"]),
    ]

    fig, (ax_traj, ax_dist) = plt.subplots(
        1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.81, bottom=0.16, wspace=0.22)

    # Panel A: HI(t) trajectories for all units + fleet mean ± 1σ + 3 sample engines
    for _, grp in df.groupby("unit_id", sort=False):
        ax_traj.plot(
            grp["cycle"],
            grp["health_index"],
            color=PALETTE["sky"],
            alpha=0.16,
            linewidth=0.75,
        )

    agg = df.groupby("cycle")["health_index"].agg(["mean", "std", "count"])
    agg = agg[agg["count"] >= min_support]
    if not agg.empty:
        cyc = agg.index.to_numpy()
        mu = agg["mean"].to_numpy()
        sd = agg["std"].fillna(0.0).to_numpy()
        ax_traj.fill_between(
            cyc,
            np.clip(mu - sd, 0.0, 1.0),
            np.clip(mu + sd, 0.0, 1.0),
            color=PALETTE["navy"],
            alpha=0.14,
            linewidth=0,
            label="Fleet mean ±1σ",
        )
        ax_traj.plot(cyc, mu, color=PALETTE["navy"], linewidth=2.1, label="Fleet mean HI")

    for unit_id, role, color in sample_specs:
        grp = df[df["unit_id"] == unit_id].sort_values("cycle")
        life = int(grp["cycle"].max())
        ax_traj.plot(
            grp["cycle"],
            grp["health_index"],
            color=color,
            linewidth=1.9,
            label=f"Unit {unit_id} ({role}, {life} cyc)",
        )
        ax_traj.scatter(
            [life],
            [float(grp["health_index"].iloc[-1])],
            color=color,
            marker="X",
            s=46,
            zorder=6,
            edgecolors="#FFFFFF",
            linewidths=0.6,
        )

    ax_traj.axhline(
        0.0, color=PALETTE["slate"], linestyle=":", linewidth=1.0, alpha=0.7
    )
    ax_traj.set_xlim(0, int(lifetimes.max()) * 1.03)
    ax_traj.set_ylim(-0.04, 1.04)
    ax_traj.set_xlabel("Operating Cycle")
    ax_traj.set_ylabel("Health Index HI(t) [1 = healthy → 0 = failure]")
    ax_traj.set_title(f"A. Fleet Health Index Trajectories (N = {n_units} train engines)")
    ax_traj.legend(loc="upper right", fontsize=8.2)

    # Panel B: Early-life (cycle <= 20) vs Failure (RUL == 0) HI distributions
    early_hi = df.loc[df["cycle"] <= 20, "health_index"].to_numpy()
    fail_hi = df.loc[df["rul_uncapped"] == 0, "health_index"].to_numpy()
    bins = np.linspace(0.0, 1.0, 26)

    ax_dist.hist(
        early_hi,
        bins=bins,
        density=True,
        color=PALETTE["teal"],
        alpha=0.55,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        label=f"Early life (cycle ≤ 20)\nμ = {early_hi.mean():.2f} ± {early_hi.std():.2f}",
    )
    ax_dist.hist(
        fail_hi,
        bins=bins,
        density=True,
        color=PALETTE["vermilion"],
        alpha=0.72,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        label=f"At failure (RUL = 0)\nμ = {fail_hi.mean():.2f} ± {fail_hi.std():.2f}",
    )
    ax_dist.axvline(early_hi.mean(), color=PALETTE["teal"], linestyle="--", linewidth=1.6)
    ax_dist.axvline(fail_hi.mean(), color=PALETTE["vermilion"], linestyle="--", linewidth=1.6)

    ax_dist.set_xlim(-0.03, 1.03)
    ax_dist.set_xlabel("Health Index HI")
    ax_dist.set_ylabel("Probability Density")
    ax_dist.set_title("B. HI Separation: Early Life vs Failure")
    ax_dist.legend(loc="upper center", fontsize=8.5)

    method_label = "Ridge Regression HI" if hi_method == "regression" else "PCA (PC1) HI"
    rho_rul = float(df["health_index"].corr(df["rul_uncapped"], method="spearman"))
    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Engineered Health Index ({method_label})",
        subtitle=(
            f"Train-fitted composite degradation indicator bounded in [0, 1] · "
            f"Spearman ρ(HI, RUL) = {rho_rul:+.3f} across all cycles"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "04_health_index.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 180), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_weibull_reliability(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    n_bootstrap: int | None = None,
    output_path: Path | None = None,
) -> Path:
    """Plot 05: 3-panel Weibull reliability dashboard (probability plot, R(t), and hazard h(t))."""
    apply_style()
    train_ttf = extract_unit_lifetimes(train_df)
    test_censor = extract_unit_lifetimes(test_df)

    n_boot = (
        int(n_bootstrap)
        if n_bootstrap is not None
        else int(cfg.reliability.get("n_bootstrap", 1000))
    )
    ci_level = float(cfg.reliability.get("ci_level", 0.90))
    ci_pct = int(round(ci_level * 100))

    comp_fit = fit_weibull(train_ttf)
    cens_fit = fit_weibull_censored(train_ttf, test_censor)
    boot = bootstrap_weibull_ci(
        train_ttf,
        n_bootstrap=n_boot,
        ci_level=ci_level,
        random_state=cfg.random_state,
    )
    ks = ks_goodness_of_fit(train_ttf, comp_fit)
    pp = weibull_probability_plot_data(train_ttf, comp_fit)

    b10 = b_life(0.10, comp_fit.beta, comp_fit.eta)
    b50 = b_life(0.50, comp_fit.beta, comp_fit.eta)
    mttf_val = mttf(comp_fit.beta, comp_fit.eta)

    t_max = max(float(np.max(train_ttf)) * 1.08, comp_fit.eta * 1.65)
    t_grid = np.linspace(0.0, t_max, 300)
    r_comp = reliability_R(t_grid, comp_fit.beta, comp_fit.eta)
    r_lo, r_hi = boot.survival_band(t_grid)
    r_cens = reliability_R(t_grid, cens_fit.beta, cens_fit.eta)

    h_comp = hazard_h(t_grid, comp_fit.beta, comp_fit.eta)
    h_cens = hazard_h(t_grid, cens_fit.beta, cens_fit.eta)

    fig, (ax_pp, ax_surv, ax_haz) = plt.subplots(1, 3, figsize=(16.2, 5.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.16, wspace=0.25)

    # Panel A: Weibull Probability Plot (Bernard median ranks)
    ax_pp.scatter(
        pp.x_ln_t,
        pp.y_weibull,
        s=22,
        color=PALETTE["blue"],
        alpha=0.78,
        edgecolors="#FFFFFF",
        linewidths=0.35,
        zorder=4,
        label=f"Empirical ranks (N = {comp_fit.n_failures})",
    )
    ax_pp.plot(
        pp.x_ln_t,
        pp.y_fitted,
        color=PALETTE["vermilion"],
        linewidth=2.0,
        zorder=5,
        label=f"MLE line (β = {comp_fit.beta:.2f})",
    )
    for prob, tag, side in (
        (0.10, "10%", "right"),
        (0.50, "50%", "left"),
        (1.0 - math.exp(-1.0), "63.2% (η)", "left"),
    ):
        y_ref = math.log(-math.log(1.0 - prob))
        ax_pp.axhline(y_ref, color=PALETTE["light_grey"], linestyle=":", linewidth=0.9, zorder=1)
        x_anchor = float(pp.x_ln_t.max()) if side == "right" else float(pp.x_ln_t.min())
        ax_pp.text(
            x_anchor,
            y_ref + 0.08,
            f"F = {tag}",
            fontsize=7.6,
            color=PALETTE["slate"],
            va="bottom",
            ha=side,
        )

    pp_box = (
        f"β = {comp_fit.beta:.2f}  ({ci_pct}% CI: {boot.intervals['beta'][0]:.2f}–"
        f"{boot.intervals['beta'][1]:.2f})\n"
        f"η = {comp_fit.eta:.1f} cyc  ({boot.intervals['eta'][0]:.1f}–"
        f"{boot.intervals['eta'][1]:.1f})\n"
        f"R² (linearity) = {pp.r_squared:.3f}\n"
        f"KS (approx.) = {ks.statistic:.3f} (p = {ks.p_value:.3f})"
    )
    ax_pp.text(
        0.04,
        0.96,
        pp_box,
        transform=ax_pp.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color=PALETTE["navy"],
        bbox={
            "boxstyle": "round,pad=0.4",
            "fc": "#FFFFFF",
            "ec": PALETTE["light_grey"],
            "alpha": 0.94,
        },
    )
    ax_pp.set_xlabel("ln(Lifetime t)  [ln(cycles)]")
    ax_pp.set_ylabel("Weibull Scale  ln(−ln(1 − F(t)))")
    ax_pp.set_title("A. Weibull Probability Plot (Bernard Ranks)")
    ax_pp.legend(loc="lower right", fontsize=8.2)

    # Panel B: Survival Curve R(t) with 90% bootstrap band + right-censored comparison
    ax_surv.fill_between(
        t_grid,
        r_lo,
        r_hi,
        color=PALETTE["sky"],
        alpha=0.28,
        linewidth=0,
        label=f"{ci_pct}% bootstrap band ({n_boot} resamples)",
    )
    ax_surv.plot(
        t_grid,
        r_comp,
        color=PALETTE["navy"],
        linewidth=2.2,
        label=f"Complete MLE (N = {comp_fit.n_failures} failures)",
    )
    ax_surv.plot(
        t_grid,
        r_cens,
        color=PALETTE["teal"],
        linestyle="--",
        linewidth=2.0,
        label=f"+ Right-censored test (N = {cens_fit.n_failures}+{cens_fit.n_censored})",
    )

    # Subtle horizontal guides for R=0.90 (B10) and R=0.50 (B50)
    ax_surv.axhline(0.90, color=PALETTE["light_grey"], linestyle=":", linewidth=0.9)
    ax_surv.axhline(0.50, color=PALETTE["light_grey"], linestyle=":", linewidth=0.9)

    r_mttf = float(reliability_R(mttf_val, comp_fit.beta, comp_fit.eta))
    markers = [
        (b10, 0.90, f"B10\n{b10:.0f} cyc", PALETTE["amber"], (-42, -32)),
        (b50, 0.50, f"B50\n{b50:.0f} cyc", PALETTE["blue"], (-48, -28)),
        (mttf_val, r_mttf, f"MTTF\n{mttf_val:.0f} cyc", PALETTE["vermilion"], (46, 26)),
    ]
    for x_m, y_m, label_txt, col, offset in markers:
        ax_surv.vlines(x_m, 0.0, y_m, color=col, linestyle=":", linewidth=1.3, alpha=0.85)
        ax_surv.scatter(
            [x_m], [y_m], color=col, s=42, zorder=6, edgecolors="#FFFFFF", linewidths=0.7
        )
        ax_surv.annotate(
            label_txt,
            xy=(x_m, y_m),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=col,
            ha="center",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": col, "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.0},
        )

    ax_surv.set_xlim(0.0, t_max)
    ax_surv.set_ylim(-0.02, 1.04)
    ax_surv.set_xlabel("Operating Cycle t")
    ax_surv.set_ylabel("Survival Probability R(t)")
    ax_surv.set_title("B. Fleet Survival R(t): Complete vs Censored")
    ax_surv.legend(loc="lower left", fontsize=7.9)

    # Panel C: Increasing Hazard Rate h(t) (Wear-out regime)
    ax_haz.fill_between(t_grid, 0.0, h_comp, color=PALETTE["vermilion"], alpha=0.14, linewidth=0)
    ax_haz.plot(
        t_grid,
        h_comp,
        color=PALETTE["vermilion"],
        linewidth=2.2,
        label=f"Complete MLE (β = {comp_fit.beta:.2f})",
    )
    ax_haz.plot(
        t_grid,
        h_cens,
        color=PALETTE["teal"],
        linestyle="--",
        linewidth=2.0,
        label=f"+ Right-censored (β = {cens_fit.beta:.2f})",
    )
    ax_haz.axvline(
        mttf_val,
        color=PALETTE["navy"],
        linestyle=":",
        linewidth=1.3,
        zorder=2,
        label=f"MTTF = {mttf_val:.1f} cyc",
    )

    wear_note = (
        f"Wear-out regime (β = {comp_fit.beta:.2f} > 1)\n"
        "Hazard rate h(t) increases monotonically\n"
        "with operating cycles → motivates\n"
        "condition-based predictive maintenance"
    )
    ax_haz.text(
        0.04,
        0.95,
        wear_note,
        transform=ax_haz.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color=PALETTE["navy"],
        zorder=7,
        bbox={
            "boxstyle": "round,pad=0.4",
            "fc": "#FFFFFF",
            "ec": PALETTE["vermilion"],
            "alpha": 0.96,
        },
    )
    ax_haz.set_xlim(0.0, t_max)
    ax_haz.set_ylim(0.0, max(float(np.max(h_comp)), float(np.max(h_cens))) * 1.12)
    ax_haz.set_xlabel("Operating Cycle t")
    ax_haz.set_ylabel("Instantaneous Hazard Rate h(t) (failures / cycle)")
    ax_haz.set_title("C. Hazard Rate h(t) — Wear-Out Regime")
    ax_haz.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=8.0)

    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: 2-Parameter Weibull Fleet Reliability Analysis",
        subtitle=(
            f"Run-to-failure non-repairable fleet (MTTF = {mttf_val:.1f}, B10 = {b10:.1f}, "
            f"B50 = {b50:.1f} cyc) · Censored fit includes {cens_fit.n_censored} "
            "surviving test units"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "05_weibull_reliability.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 170), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_cv_model_benchmark(
    cv_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 06: 5-fold GroupKFold CV benchmark across all 6 models (RMSE, MAE, NASA, Fit Time)."""
    apply_style()
    df = cv_df.sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    models = df["model"].tolist()
    y_pos = np.arange(len(models))

    colors = []
    for i, m in enumerate(models):
        if m == "DummyMean":
            colors.append(PALETTE["muted"])
        elif i == 0:
            colors.append(PALETTE["teal"])
        elif i == 1:
            colors.append(PALETTE["blue"])
        else:
            colors.append(PALETTE["sky"])

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.84, bottom=0.10, wspace=0.34, hspace=0.36)
    ax_rmse, ax_mae, ax_nasa, ax_time = axes.flat

    # Panel A: CV RMSE ± std
    ax_rmse.barh(
        y_pos,
        df["rmse_mean"],
        xerr=df["rmse_std"],
        color=colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        height=0.64,
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": PALETTE["navy"]},
    )
    xmax_rmse = float((df["rmse_mean"] + df["rmse_std"]).max()) * 1.24
    ax_rmse.set_xlim(0, xmax_rmse)
    for i, (mu, sd) in enumerate(zip(df["rmse_mean"], df["rmse_std"], strict=True)):
        ax_rmse.text(
            mu + sd + xmax_rmse * 0.015,
            i,
            f"{mu:.2f} ± {sd:.2f}",
            va="center",
            fontsize=8.3,
            color=PALETTE["navy"],
            fontweight="bold" if i == 0 else "normal",
        )
    ax_rmse.set_yticks(y_pos)
    ax_rmse.set_yticklabels(models)
    ax_rmse.invert_yaxis()
    ax_rmse.set_xlabel("CV RMSE (cycles, lower is better)")
    ax_rmse.set_title("A. 5-Fold GroupKFold RMSE")

    # Panel B: CV MAE ± std
    ax_mae.barh(
        y_pos,
        df["mae_mean"],
        xerr=df["mae_std"],
        color=colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        height=0.64,
        capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": PALETTE["navy"]},
    )
    xmax_mae = float((df["mae_mean"] + df["mae_std"]).max()) * 1.24
    ax_mae.set_xlim(0, xmax_mae)
    for i, (mu, sd) in enumerate(zip(df["mae_mean"], df["mae_std"], strict=True)):
        ax_mae.text(
            mu + sd + xmax_mae * 0.015,
            i,
            f"{mu:.2f} ± {sd:.2f}",
            va="center",
            fontsize=8.3,
            color=PALETTE["navy"],
        )
    ax_mae.set_yticks(y_pos)
    ax_mae.set_yticklabels(models)
    ax_mae.invert_yaxis()
    ax_mae.set_xlabel("CV MAE (cycles, lower is better)")
    ax_mae.set_title("B. 5-Fold GroupKFold MAE")

    # Panel C: NASA PHM08 Score (log scale)
    nasa_vals = np.maximum(df["nasa_score_mean"].to_numpy(dtype=float), 1.0)
    ax_nasa.barh(
        y_pos,
        nasa_vals,
        color=colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        height=0.64,
    )
    ax_nasa.set_xscale("log")
    ax_nasa.set_xlim(max(1.0, float(nasa_vals.min()) * 0.4), float(nasa_vals.max()) * 4.5)
    for i, val in enumerate(nasa_vals):
        label = f"{val:,.0f}" if val >= 100 else f"{val:.1f}"
        ax_nasa.text(
            val * 1.15,
            i,
            label,
            va="center",
            fontsize=8.3,
            color=PALETTE["navy"],
            fontweight="bold" if i == 0 else "normal",
        )
    ax_nasa.set_yticks(y_pos)
    ax_nasa.set_yticklabels(models)
    ax_nasa.invert_yaxis()
    ax_nasa.set_xlabel("Mean Fold NASA PHM08 Score (log scale, lower is better)")
    ax_nasa.set_title("C. Asymmetric NASA PHM08 Penalty")

    # Panel D: Total 5-Fold Fit Time (log scale)
    time_vals = np.maximum(df["fit_time_total_s"].to_numpy(dtype=float), 1e-3)
    ax_time.barh(
        y_pos,
        time_vals,
        color=colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.7,
        height=0.64,
    )
    ax_time.set_xscale("log")
    ax_time.set_xlim(max(1e-3, float(time_vals.min()) * 0.4), float(time_vals.max()) * 5.0)
    for i, val in enumerate(time_vals):
        ax_time.text(
            val * 1.18,
            i,
            f"{val:.2f} s",
            va="center",
            fontsize=8.3,
            color=PALETTE["navy"],
        )
    ax_time.set_yticks(y_pos)
    ax_time.set_yticklabels(models)
    ax_time.invert_yaxis()
    ax_time.set_xlabel("Total 5-Fold Training Time (seconds, log scale)")
    ax_time.set_title("D. Computational Cost (5 Folds)")

    best_name = str(df.loc[0, "model"])
    best_rmse = float(df.loc[0, "rmse_mean"])
    best_r2 = float(df.loc[0, "r2_mean"])
    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Leakage-Free 5-Fold GroupKFold Model Benchmark",
        subtitle=(
            f"Grouped strictly by unit_id · Best untuned CV: {best_name} "
            f"(RMSE = {best_rmse:.2f} cyc, R² = {best_r2:.3f}) · "
            "SVR_RBF trained on deterministic 5,000-row subsample/fold"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "06_cv_model_benchmark.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 170), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_test_parity_residuals(
    preds_df: pd.DataFrame,
    test_metrics: dict[str, Any],
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 07: Test last-cycle parity scatter (early/late zones) + residual distribution."""
    apply_style()
    y_true = preds_df["rul_true_uncapped"].to_numpy(dtype=float)
    y_pred = preds_df["rul_pred"].to_numpy(dtype=float)
    residuals = y_pred - y_true
    r_early = int(test_metrics.get("r_early", cfg.r_early))

    fig, (ax_par, ax_res) = plt.subplots(
        1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(left=0.07, right=0.96, top=0.81, bottom=0.15, wspace=0.25)

    # Panel A: Parity plot with early (safe) vs late (dangerous) shaded zones
    lim_max = max(float(y_true.max()), float(y_pred.max()), float(r_early)) * 1.07
    grid = np.linspace(0.0, lim_max, 200)
    ax_par.fill_between(
        grid, 0.0, grid, color=PALETTE["teal"], alpha=0.09, label="Early / Conservative (d < 0)"
    )
    ax_par.fill_between(
        grid,
        grid,
        lim_max,
        color=PALETTE["vermilion"],
        alpha=0.10,
        label="Late / Dangerous (d > 0, high NASA penalty)",
    )
    ax_par.plot(
        [0.0, lim_max], [0.0, lim_max], color=PALETTE["navy"], ls="--", lw=1.5, label="y = x"
    )
    ax_par.axvline(
        r_early,
        color=PALETTE["amber"],
        ls=":",
        lw=1.4,
        label=f"Training cap R_early = {r_early} cyc",
    )

    early_mask = residuals <= 0.0
    ax_par.scatter(
        y_true[early_mask],
        y_pred[early_mask],
        s=36,
        color=PALETTE["teal"],
        edgecolors=PALETTE["navy"],
        linewidths=0.5,
        alpha=0.88,
        zorder=5,
    )
    ax_par.scatter(
        y_true[~early_mask],
        y_pred[~early_mask],
        s=36,
        color=PALETTE["vermilion"],
        edgecolors=PALETTE["navy"],
        linewidths=0.5,
        alpha=0.88,
        zorder=5,
    )

    unc = test_metrics["uncapped"]
    cap = test_metrics["capped"]
    metrics_box = (
        f"Uncapped Test (N = {len(preds_df)}):\n"
        f"  RMSE = {unc['rmse']:.2f} cyc | MAE = {unc['mae']:.2f}\n"
        f"  R² = {unc['r2']:.3f} | NASA = {unc['nasa_score']:.1f}\n"
        f"Capped (≤ {r_early} cyc):\n"
        f"  RMSE = {cap['rmse']:.2f} cyc | R² = {cap['r2']:.3f} | NASA = {cap['nasa_score']:.1f}"
    )
    ax_par.text(
        0.03,
        0.97,
        metrics_box,
        transform=ax_par.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color=PALETTE["navy"],
        zorder=7,
        bbox={"boxstyle": "round,pad=0.4", "fc": "#FFFFFF", "ec": PALETTE["blue"], "alpha": 0.94},
    )
    ax_par.set_xlim(0.0, lim_max)
    ax_par.set_ylim(0.0, lim_max)
    ax_par.set_xlabel("True Uncapped RUL at Last Cycle (cycles)")
    ax_par.set_ylabel("Predicted RUL (cycles)")
    ax_par.set_title("A. Predicted vs True RUL (Parity & Risk Zones)")
    ax_par.legend(loc="lower right", fontsize=7.8)

    # Panel B: Residual histogram (d = y_pred - y_true)
    res_lim = max(abs(float(residuals.min())), abs(float(residuals.max())), 35.0) * 1.12
    bins = np.linspace(-res_lim, res_lim, 24)
    ax_res.axvspan(-res_lim, 0.0, color=PALETTE["teal"], alpha=0.07)
    ax_res.axvspan(0.0, res_lim, color=PALETTE["vermilion"], alpha=0.08)
    ax_res.hist(
        residuals[early_mask],
        bins=bins,
        color=PALETTE["teal"],
        alpha=0.72,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        label=f"Early (d ≤ 0): {int(early_mask.sum())}/{len(residuals)} "
        f"({100.0 * early_mask.mean():.0f}%)",
    )
    ax_res.hist(
        residuals[~early_mask],
        bins=bins,
        color=PALETTE["vermilion"],
        alpha=0.78,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        label=f"Late (d > 0): {int((~early_mask).sum())}/{len(residuals)} "
        f"({100.0 * (~early_mask).mean():.0f}%)",
    )
    ax_res.axvline(0.0, color=PALETTE["navy"], ls="--", lw=1.5)
    ax_res.axvline(
        float(residuals.mean()),
        color=PALETTE["amber"],
        ls="-",
        lw=1.8,
        label=f"Mean bias = {residuals.mean():+.1f} cyc (σ = {residuals.std():.1f})",
    )
    ax_res.set_xlim(-res_lim, res_lim)
    _, res_ymax = ax_res.get_ylim()
    ax_res.set_ylim(0.0, res_ymax * 1.28)
    ax_res.set_xlabel("Prediction Residual d = RUL_pred − RUL_true (cycles)")
    ax_res.set_ylabel("Number of Test Engines")
    ax_res.set_title("B. Test Residual Distribution (Early vs Late Errors)")
    ax_res.legend(loc="upper left", fontsize=8.0)

    model_name = str(test_metrics.get("model", "Best Model"))
    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Official Test Set Evaluation — {model_name}",
        subtitle=(
            f"Last-cycle protocol on {len(preds_df)} unseen test engines · "
            f"Uncapped RMSE = {unc['rmse']:.2f} cyc | Capped RMSE = {cap['rmse']:.2f} cyc"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "07_test_parity_residuals.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 170), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_feature_importance_subsystem(
    importance_payload: dict[str, Any],
    cfg: Config,
    *,
    subset: str = "FD001",
    top_n: int = 15,
    output_path: Path | None = None,
) -> Path:
    """Plot 08: Top-N features (permutation importance ± std) + subsystem aggregation."""
    apply_style()
    features = importance_payload["features"][:top_n]
    subsystems = importance_payload["by_subsystem"]

    fig, (ax_feat, ax_sub) = plt.subplots(
        1, 2, figsize=(14.0, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(left=0.15, right=0.96, top=0.81, bottom=0.14, wspace=0.34)

    # Panel A: Top-N individual features colored by subsystem
    f_names = [f["feature"] for f in features]
    f_means = np.array([float(f["perm_importance_mean"]) for f in features])
    f_stds = np.array([float(f["perm_importance_std"]) for f in features])
    f_subs = [str(f["subsystem"]) for f in features]
    f_colors = [SUBSYSTEM_COLORS.get(s, PALETTE["slate"]) for s in f_subs]
    y_f = np.arange(len(f_names))

    ax_feat.barh(
        y_f,
        f_means,
        xerr=f_stds,
        color=f_colors,
        edgecolor=PALETTE["navy"],
        linewidth=0.6,
        height=0.70,
        capsize=2.5,
        error_kw={"elinewidth": 0.9, "ecolor": PALETTE["navy"]},
    )
    ax_feat.set_yticks(y_f)
    ax_feat.set_yticklabels(f_names, fontsize=8.5)
    ax_feat.invert_yaxis()
    ax_feat.set_xlabel("Validation Permutation Importance (ΔRMSE, cycles)")
    ax_feat.set_title(f"A. Top-{len(f_names)} Features (Out-of-Fold Permutation)")

    # Legend for subsystems appearing in Top-N
    seen_subs: list[str] = []
    for s in f_subs:
        if s not in seen_subs:
            seen_subs.append(s)
    handles = [
        Patch(
            facecolor=SUBSYSTEM_COLORS.get(s, PALETTE["slate"]),
            edgecolor=PALETTE["navy"],
            label=s,
        )
        for s in seen_subs
    ]
    ax_feat.legend(
        handles=handles, loc="lower right", fontsize=7.6, title="Subsystem", title_fontsize=8.0
    )

    # Panel B: Aggregated importance by turbofan subsystem (Permutation vs RF Impurity)
    s_names = [str(s["subsystem"]) for s in subsystems]
    s_perm = np.array([float(s["perm_share_pct"]) for s in subsystems])
    s_imp = np.array([float(s["impurity_share_pct"]) for s in subsystems])
    y_s = np.arange(len(s_names))
    bar_h = 0.36

    ax_sub.barh(
        y_s - bar_h / 2,
        s_perm,
        height=bar_h,
        color=PALETTE["blue"],
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        label=f"Permutation ({importance_payload.get('model', 'Best')})",
    )
    ax_sub.barh(
        y_s + bar_h / 2,
        s_imp,
        height=bar_h,
        color=PALETTE["amber"],
        edgecolor=PALETTE["navy"],
        linewidth=0.5,
        alpha=0.88,
        label="Tree Impurity (Ref. RF)",
    )
    xmax_s = max(float(s_perm.max()), float(s_imp.max())) * 1.24
    ax_sub.set_xlim(0.0, xmax_s)
    for i, (p_val, i_val) in enumerate(zip(s_perm, s_imp, strict=True)):
        ax_sub.text(
            p_val + 0.6,
            i - bar_h / 2,
            f"{p_val:.1f}%",
            va="center",
            fontsize=7.6,
            color=PALETTE["navy"],
        )
        ax_sub.text(
            i_val + 0.6,
            i + bar_h / 2,
            f"{i_val:.1f}%",
            va="center",
            fontsize=7.6,
            color=PALETTE["slate"],
        )

    ax_sub.set_yticks(y_s)
    ax_sub.set_yticklabels(s_names, fontsize=8.8)
    ax_sub.invert_yaxis()
    ax_sub.set_xlabel("Share of Total Importance (%)")
    ax_sub.set_title("B. Aggregated Importance by Turbofan Subsystem")
    ax_sub.legend(loc="lower right", fontsize=8.0)

    top_sub = s_names[0] if s_names else "N/A"
    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Physical Feature & Subsystem Interpretability",
        subtitle=(
            f"5-fold GroupKFold permutation importance ({importance_payload.get('model', 'Best')}) "
            f"vs reference RandomForest impurity · Top subsystem: {top_sub} ({s_perm[0]:.1f}%)"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "08_feature_importance_subsystem.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 170), max_mb=float(cfg.viz["png_max_mb"])
    )


def plot_prediction_intervals(
    preds_df: pd.DataFrame,
    test_metrics: dict[str, Any],
    cfg: Config,
    *,
    subset: str = "FD001",
    output_path: Path | None = None,
) -> Path:
    """Plot 09: All test engines sorted by true RUL with 95% quantile prediction intervals."""
    apply_style()
    required = {"rul_true_uncapped", "rul_pred", "pi_low", "pi_high"}
    if not required.issubset(preds_df.columns):
        raise ValueError(f"preds_df must contain columns {sorted(required)} for Plot 09.")

    df = preds_df.sort_values("rul_true_uncapped", ascending=True).reset_index(drop=True)
    idx = np.arange(1, len(df) + 1)
    y_true = df["rul_true_uncapped"].to_numpy(dtype=float)
    y_pred = df["rul_pred"].to_numpy(dtype=float)
    pi_low = df["pi_low"].to_numpy(dtype=float)
    pi_high = df["pi_high"].to_numpy(dtype=float)
    in_unc = (y_true >= pi_low) & (y_true <= pi_high)
    r_early = int(test_metrics.get("r_early", cfg.r_early))

    fig, ax = plt.subplots(figsize=(13.6, 5.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.14)

    # Shaded 95% prediction interval band + per-unit range bars
    ax.fill_between(
        idx,
        pi_low,
        pi_high,
        color=PALETTE["sky"],
        alpha=0.25,
        linewidth=0,
        label="95% Prediction Interval (2.5%–97.5% Quantile GBR)",
    )
    ax.vlines(idx, pi_low, pi_high, color=PALETTE["blue"], alpha=0.30, linewidth=1.1)
    ax.plot(
        idx,
        y_pred,
        color=PALETTE["navy"],
        linewidth=1.6,
        alpha=0.90,
        label=f"Point Prediction ({test_metrics.get('model', 'Best')})",
        zorder=4,
    )
    ax.scatter(
        idx[in_unc],
        y_true[in_unc],
        s=28,
        color=PALETTE["teal"],
        edgecolors="#FFFFFF",
        linewidths=0.4,
        zorder=5,
        label=f"True RUL inside 95% PI ({int(in_unc.sum())}/{len(df)})",
    )
    ax.scatter(
        idx[~in_unc],
        y_true[~in_unc],
        s=36,
        marker="D",
        color=PALETTE["vermilion"],
        edgecolors=PALETTE["navy"],
        linewidths=0.5,
        zorder=6,
        label=f"True RUL outside 95% PI ({int((~in_unc).sum())}/{len(df)})",
    )
    ax.axhline(
        r_early,
        color=PALETTE["amber"],
        ls="--",
        lw=1.4,
        label=f"Training cap R_early = {r_early} cyc",
    )

    pi_info = test_metrics.get("prediction_interval", {})
    cov_unc = float(pi_info.get("empirical_coverage_uncapped", float(np.mean(in_unc))))
    y_cap = np.minimum(y_true, r_early)
    cov_cap = float(
        pi_info.get(
            "empirical_coverage_capped",
            float(np.mean((y_cap >= pi_low) & (y_cap <= pi_high))),
        )
    )
    mean_w = float(pi_info.get("mean_width", float(np.mean(pi_high - pi_low))))

    summary_text = (
        "95% Prediction Interval Summary:\n"
        f"  Capped coverage (≤ {r_early}): {100.0 * cov_cap:.1f}%\n"
        f"  Uncapped coverage:         {100.0 * cov_unc:.1f}%\n"
        f"  Mean interval width:       {mean_w:.1f} cycles"
    )
    ax.text(
        0.02,
        0.96,
        summary_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.4,
        color=PALETTE["navy"],
        zorder=7,
        bbox={"boxstyle": "round,pad=0.42", "fc": "#FFFFFF", "ec": PALETTE["blue"], "alpha": 0.95},
    )

    ax.set_xlim(0, len(df) + 1)
    ax.set_ylim(-3.0, max(float(y_true.max()), float(pi_high.max())) * 1.08)
    ax.set_xlabel(
        f"Test Engines Sorted by True Uncapped RUL "
        f"(1 = shortest remaining life, {len(df)} = healthiest)"
    )
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title("95% Prediction Intervals vs True Last-Cycle RUL Across All Test Engines")
    ax.legend(loc="lower right", fontsize=8.2, ncol=2)

    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Uncertainty Quantification via 95% Prediction Intervals",
        subtitle=(
            "Quantile Gradient Boosting (α = 0.025 / 0.975) · "
            f"Empirical coverage = {100.0 * cov_cap:.1f}% (capped) / "
            f"{100.0 * cov_unc:.1f}% (uncapped) · "
            f"Mean width = {mean_w:.1f} cycles"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "09_prediction_intervals.png")
    return save_figure(
        fig, out, dpi=max(int(cfg.viz.get("dpi", 150)), 170), max_mb=float(cfg.viz["png_max_mb"])
    )


def generate_phase1_plots(cfg: Config, subset: str = "FD001") -> list[Path]:
    """Generate Phase 1 static plots (01–03) for ``subset`` and return their file paths."""
    train_df, _, _ = load_subset(subset, cfg)
    train_labeled = add_train_rul(train_df, r_early=cfg.r_early)
    paths = [
        plot_sensor_overview(train_labeled, cfg, subset=subset),
        plot_degradation_trajectories(train_labeled, cfg, subset=subset),
        plot_rul_target_piecewise(train_labeled, cfg, subset=subset),
    ]
    for p in paths:
        size_kb = p.stat().st_size / 1024
        logger.info("Saved %s (%.1f KB)", p.name, size_kb)
    return paths


def generate_plots(cfg: Config, subset: str = "FD001") -> list[Path]:
    """Generate all implemented static plots (01–05) for ``subset``."""
    paths = generate_phase1_plots(cfg, subset=subset)
    feat_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    train_raw, test_raw, _ = load_subset(subset, cfg)
    if feat_path.is_file():
        train_feat = pd.read_parquet(feat_path)
    else:
        train_feat = add_train_rul(train_raw, r_early=cfg.r_early)
    p04 = plot_health_index(train_feat, cfg, subset=subset)
    logger.info("Saved %s (%.1f KB)", p04.name, p04.stat().st_size / 1024)
    paths.append(p04)

    p05 = plot_weibull_reliability(train_raw, test_raw, cfg, subset=subset)
    logger.info("Saved %s (%.1f KB)", p05.name, p05.stat().st_size / 1024)
    paths.append(p05)

    # Phase 4 plots (06–09) when modelling metrics artifacts are available.
    cv_path = cfg.paths.metrics / "cv_results.csv"
    if cv_path.is_file():
        p06 = plot_cv_model_benchmark(pd.read_csv(cv_path), cfg, subset=subset)
        logger.info("Saved %s (%.1f KB)", p06.name, p06.stat().st_size / 1024)
        paths.append(p06)

    test_metrics_path = cfg.paths.metrics / "test_metrics.json"
    test_preds_path = cfg.paths.metrics / f"test_predictions_{subset}.csv"
    if test_metrics_path.is_file() and test_preds_path.is_file():
        test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        preds_df = pd.read_csv(test_preds_path)
        p07 = plot_test_parity_residuals(preds_df, test_metrics, cfg, subset=subset)
        logger.info("Saved %s (%.1f KB)", p07.name, p07.stat().st_size / 1024)
        paths.append(p07)

        if {"pi_low", "pi_high"}.issubset(preds_df.columns):
            p09 = plot_prediction_intervals(preds_df, test_metrics, cfg, subset=subset)
            logger.info("Saved %s (%.1f KB)", p09.name, p09.stat().st_size / 1024)
            paths.append(p09)

    imp_path = cfg.paths.metrics / f"feature_importance_{subset}.json"
    if imp_path.is_file():
        imp_payload = json.loads(imp_path.read_text(encoding="utf-8"))
        p08 = plot_feature_importance_subsystem(imp_payload, cfg, subset=subset)
        logger.info("Saved %s (%.1f KB)", p08.name, p08.stat().st_size / 1024)
        paths.append(p08)

    return paths
