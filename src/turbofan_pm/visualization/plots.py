"""Static publication-grade PHM plots (Plots 01–04)."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.features import HealthIndexTransformer
from turbofan_pm.preprocessing import SensorPruner, add_train_rul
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
    """Generate all implemented static plots (01–04) for ``subset``."""
    paths = generate_phase1_plots(cfg, subset=subset)
    feat_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    if feat_path.is_file():
        train_feat = pd.read_parquet(feat_path)
    else:
        train_raw, _, _ = load_subset(subset, cfg)
        train_feat = add_train_rul(train_raw, r_early=cfg.r_early)
    p04 = plot_health_index(train_feat, cfg, subset=subset)
    logger.info("Saved %s (%.1f KB)", p04.name, p04.stat().st_size / 1024)
    paths.append(p04)
    return paths
