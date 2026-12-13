"""Animated educational GIF generators for turbofan PHM (GIF 01–GIF 04)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.animation as animation
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.evaluation import nasa_phm08_score, rmse
from turbofan_pm.features import HealthIndexTransformer, add_rolling_features
from turbofan_pm.models import get_feature_columns, predict_prediction_intervals
from turbofan_pm.preprocessing import SensorPruner, add_train_rul
from turbofan_pm.reliability import (
    b_life,
    extract_unit_lifetimes,
    fit_weibull,
    hazard_h,
    mttf,
    reliability_R,
)
from turbofan_pm.visualization.style import PALETTE, apply_style, source_caption

logger = logging.getLogger(__name__)

STAGE_TITLES: tuple[str, ...] = (
    "Stage 1 / 4 — Raw Noisy Sensor Stream & Flat Constant Channels",
    "Stage 2 / 4 — Near-Constant Sensor Pruning (21 → 14 Active Sensors)",
    "Stage 3 / 4 — Causal Rolling Mean & EMA Smoothing (w = 15, Zero Leakage)",
    "Stage 4 / 4 — Piecewise-Linear RUL Target (R_early = 125) & Health Index HI(t)",
)

STAGE_SHORT_LABELS: tuple[str, ...] = (
    "1. Raw Sensors",
    "2. Prune (21→14)",
    "3. Causal Smooth",
    "4. RUL Cap & HI",
)


def _select_demo_unit(train_df: pd.DataFrame, target_life: int = 220) -> int:
    """Pick the training engine whose lifetime is closest to ``target_life`` cycles."""
    lifetimes = train_df.groupby("unit_id")["cycle"].max()
    return int((lifetimes - target_life).abs().idxmin())


def _draw_stage_banner(fig: plt.Figure, stage_idx: int, unit_id: int, life: int) -> None:
    """Render the top title and 4-step pipeline progress indicator."""
    fig.text(
        0.5,
        0.965,
        STAGE_TITLES[stage_idx],
        ha="center",
        va="top",
        fontsize=11.8,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    xs = [0.16, 0.385, 0.615, 0.84]
    for i, (x, label) in enumerate(zip(xs, STAGE_SHORT_LABELS, strict=True)):
        active = i == stage_idx
        done = i < stage_idx
        fc = PALETTE["navy"] if active else (PALETTE["teal"] if done else PALETTE["panel_bg"])
        tc = "#FFFFFF" if (active or done) else PALETTE["slate"]
        ec = PALETTE["navy"] if active else PALETTE["light_grey"]
        fig.text(
            x,
            0.905,
            label,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold" if active else "normal",
            color=tc,
            bbox={"boxstyle": "round,pad=0.30", "fc": fc, "ec": ec, "lw": 0.9},
        )
    fig.text(
        0.02,
        0.015,
        f"Demo Engine: Train Unit {unit_id} (lifetime = {life} cycles)",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=PALETTE["slate"],
    )
    fig.text(
        0.98,
        0.015,
        source_caption("FD001"),
        ha="right",
        va="bottom",
        fontsize=8.0,
        style="italic",
        color=PALETTE["slate"],
    )


def animate_data_cleaning(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    unit_id: int | None = None,
    output_path: Path | None = None,
    frames_per_stage: tuple[int, int, int, int] = (22, 20, 34, 32),
) -> Path:
    """Generate GIF 01 (``01_data_cleaning.gif``): 4-stage PHM data cleaning & feature pipeline.

    Enforces SPEC §5/§9 limits: ≤ 100 DPI, ≤ 900 px wide, 10–15 FPS, ≤ 8 MB, infinite loop.
    """
    apply_style()
    labeled = (
        train_df if "rul_uncapped" in train_df.columns else add_train_rul(train_df, cfg.r_early)
    )
    sensors = cfg.columns["sensors"]

    pruner = SensorPruner(
        std_threshold=cfg.std_threshold,
        op_cols=cfg.columns["op_settings"],
        sensor_cols=sensors,
        exclude_op_settings=True,
    ).fit(labeled)
    selected_sensors = pruner.selected_sensors_
    pruned_sensors = pruner.pruned_sensors_

    hi_method = cfg.features.get("health_index_method", "regression")
    hi_tf = HealthIndexTransformer(
        sensor_cols=selected_sensors,
        method=hi_method,
        random_state=cfg.random_state,
    ).fit(labeled)
    with_hi = hi_tf.transform(labeled)

    chosen_unit = unit_id if unit_id is not None else _select_demo_unit(with_hi, target_life=220)
    u_df = with_hi[with_hi["unit_id"] == chosen_unit].sort_values("cycle").reset_index(drop=True)
    u_df = add_rolling_features(u_df, sensor_cols=["s11", "s4"], windows=[15], slope_window=15)

    cycles = u_df["cycle"].to_numpy()
    life = int(cycles[-1])
    s11 = u_df["s11"].to_numpy()
    s4 = u_df["s4"].to_numpy()
    s11_mean = u_df["s11_roll_mean_15"].to_numpy()
    s11_ema = u_df["s11_ema_15"].to_numpy()
    s4_mean = u_df["s4_roll_mean_15"].to_numpy()
    s4_ema = u_df["s4_ema_15"].to_numpy()
    rul_raw = u_df["rul_uncapped"].to_numpy()
    rul_cap = u_df["rul"].to_numpy()
    hi_vals = u_df["health_index"].to_numpy()

    # Precompute sensor stds for Stage 2 bar chart
    std_items = [(s, float(labeled[s].std(ddof=1)), s in selected_sensors) for s in sensors]
    std_items.sort(key=lambda t: (not t[2], -t[1]))
    std_names = [t[0] for t in std_items]
    std_vals = np.maximum(np.array([t[1] for t in std_items], dtype=float), 1e-4)
    std_sel = np.array([t[2] for t in std_items], dtype=bool)

    # Flat constant sensor examples for Stage 1 right panel
    flat_examples = [s for s in ("s1", "s5", "s10", "s16", "s18", "s19", "s6") if s in u_df.columns]
    flat_examples = flat_examples[:4]

    n1, n2, n3, n4 = frames_per_stage
    total_frames = n1 + n2 + n3 + n4
    c1_end = n1
    c2_end = n1 + n2
    c3_end = n1 + n2 + n3

    dpi = min(int(cfg.viz.get("gif_dpi", 90)), 100)
    fps = int(cfg.viz.get("gif_fps", 12))
    max_w_px = int(cfg.viz.get("gif_max_width_px", 900))
    fig_w = min(9.5, max_w_px / dpi)
    fig_h = 5.2

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def _render_frame(frame_idx: int) -> None:
        fig.clf()
        if frame_idx < c1_end:
            stage_idx = 0
            p = (frame_idx + 1) / n1
            k = max(2, int(round(p * life)))
            _draw_stage_banner(fig, stage_idx, chosen_unit, life)

            ax1 = fig.add_axes([0.08, 0.14, 0.42, 0.66])
            ax2 = fig.add_axes([0.58, 0.14, 0.39, 0.66])

            ax1.plot(
                cycles[:k], s11[:k], color=PALETTE["blue"], lw=1.3, alpha=0.88, label="s11 (Ps30)"
            )
            ax1_t = ax1.twinx()
            ax1_t.spines["top"].set_visible(False)
            ax1_t.plot(
                cycles[:k], s4[:k], color=PALETTE["vermilion"], lw=1.1, alpha=0.72, label="s4 (T50)"
            )
            ax1.set_xlim(0, life * 1.03)
            ax1.set_ylim(s11.min() - 0.15, s11.max() + 0.15)
            ax1_t.set_ylim(s4.min() - 4.0, s4.max() + 4.0)
            ax1.set_xlabel("Operating Cycle")
            ax1.set_ylabel("s11 — Ps30 (psia)", color=PALETTE["blue"])
            ax1_t.set_ylabel("s4 — T50 (°R)", color=PALETTE["vermilion"])
            ax1.set_title("Informative Raw Sensors (Noisy Drift)", fontsize=9.8)

            # Right panel: flat uninformative sensors normalized around 0
            offsets = np.arange(len(flat_examples))
            for idx_f, s in enumerate(flat_examples):
                vals = u_df[s].to_numpy()[:k]
                centered = vals - vals[0] + idx_f * 1.0
                ax2.plot(cycles[:k], centered, color=PALETTE["vermilion"], lw=1.8, alpha=0.75)
                meta = cfg.sensor_metadata[s]
                ax2.text(
                    life * 0.03,
                    idx_f + 0.18,
                    f"{s} ({meta.symbol}) — constant (σ ≈ 0)",
                    fontsize=8.0,
                    color=PALETTE["slate"],
                )
            ax2.set_xlim(0, life * 1.03)
            ax2.set_ylim(-0.5, len(flat_examples) - 0.2)
            ax2.set_yticks(offsets)
            ax2.set_yticklabels(flat_examples)
            ax2.set_xlabel("Operating Cycle")
            ax2.set_title(
                f"Uninformative Channels ({len(pruned_sensors)} flat / near-constant)",
                fontsize=9.8,
                color=PALETTE["vermilion"],
            )

        elif frame_idx < c2_end:
            stage_idx = 1
            p = (frame_idx - c1_end + 1) / n2
            _draw_stage_banner(fig, stage_idx, chosen_unit, life)

            ax1 = fig.add_axes([0.08, 0.14, 0.45, 0.66])
            ax2 = fig.add_axes([0.60, 0.14, 0.37, 0.66])

            y = np.arange(len(std_names))
            pruned_alpha = max(0.18, 1.0 - 0.85 * p)
            bar_colors = [
                PALETTE["blue"] if sel else PALETTE["vermilion"] for sel in std_sel
            ]
            bars = ax1.barh(y, std_vals, color=bar_colors, height=0.72)
            for bar, sel in zip(bars, std_sel, strict=True):
                if not sel:
                    bar.set_alpha(pruned_alpha)
                    if p > 0.55:
                        bar.set_color(PALETTE["light_grey"])
            ax1.set_xscale("log")
            ax1.set_xlim(8e-5, max(std_vals.max() * 3.0, 100.0))
            ax1.axvline(
                cfg.std_threshold,
                color=PALETTE["vermilion"],
                ls="--",
                lw=1.6,
                label=f"σ = {cfg.std_threshold}",
            )
            ax1.set_yticks(y[::2])
            ax1.set_yticklabels([std_names[i] for i in range(0, len(std_names), 2)], fontsize=7.8)
            ax1.invert_yaxis()
            ax1.set_xlabel("Training Std Dev σ (log scale)")
            ax1.set_title("Pruning Rule: Keep σ ≥ 0.01", fontsize=9.8)
            ax1.legend(loc="lower right", fontsize=8.0)

            # Right panel: clean active sensors kept
            ax2.plot(cycles, s11, color=PALETTE["blue"], lw=1.2, alpha=0.85, label="s11 (Ps30)")
            ax2.set_xlim(0, life * 1.03)
            ax2.set_ylim(s11.min() - 0.15, s11.max() + 0.15)
            ax2.set_xlabel("Operating Cycle")
            ax2.set_ylabel("s11 — Ps30 (psia)")
            ax2.set_title("Retained Active Sensors", fontsize=9.8)
            ax2.text(
                0.5,
                0.86,
                f"21 raw → {len(selected_sensors)} active sensors\n"
                f"({len(pruned_sensors)} pruned + 3 op settings dropped)",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=PALETTE["navy"],
                bbox={
                    "boxstyle": "round,pad=0.38",
                    "fc": PALETTE["panel_bg"],
                    "ec": PALETTE["teal"],
                    "lw": 1.2,
                },
            )

        elif frame_idx < c3_end:
            stage_idx = 2
            p = (frame_idx - c2_end + 1) / n3
            k = max(2, int(round(min(1.0, p * 1.12) * life)))
            _draw_stage_banner(fig, stage_idx, chosen_unit, life)

            ax1 = fig.add_axes([0.08, 0.14, 0.41, 0.66])
            ax2 = fig.add_axes([0.57, 0.14, 0.40, 0.66])

            # Left: s11 Ps30 raw vs causal rolling mean & EMA
            ax1.plot(cycles, s11, color=PALETTE["light_grey"], lw=0.9, label="Raw s11")
            ax1.plot(
                cycles[:k], s11_mean[:k], color=PALETTE["blue"], lw=2.0, label="Roll Mean (w=15)"
            )
            ax1.plot(
                cycles[:k], s11_ema[:k], color=PALETTE["amber"], lw=1.8, ls="--", label="EMA (15)"
            )
            ax1.axvline(cycles[k - 1], color=PALETTE["slate"], ls=":", lw=1.0, alpha=0.8)
            ax1.set_xlim(0, life * 1.03)
            ax1.set_ylim(s11.min() - 0.12, s11.max() + 0.12)
            ax1.set_xlabel("Operating Cycle")
            ax1.set_ylabel("s11 — Ps30 (psia)")
            ax1.set_title("HPC Static Pressure (s11): Causal Smoothing", fontsize=9.6)
            ax1.legend(loc="upper left", fontsize=7.8)

            # Right: s4 T50 raw vs causal rolling mean & EMA
            ax2.plot(cycles, s4, color=PALETTE["light_grey"], lw=0.9, label="Raw s4")
            ax2.plot(
                cycles[:k],
                s4_mean[:k],
                color=PALETTE["vermilion"],
                lw=2.0,
                label="Roll Mean (w=15)",
            )
            ax2.plot(
                cycles[:k], s4_ema[:k], color=PALETTE["teal"], lw=1.8, ls="--", label="EMA (15)"
            )
            ax2.axvline(cycles[k - 1], color=PALETTE["slate"], ls=":", lw=1.0, alpha=0.8)
            ax2.set_xlim(0, life * 1.03)
            ax2.set_ylim(s4.min() - 3.5, s4.max() + 3.5)
            ax2.set_xlabel("Operating Cycle")
            ax2.set_ylabel("s4 — T50 (°R)")
            ax2.set_title("LPT Outlet Temp (s4): Causal Smoothing", fontsize=9.6)
            ax2.legend(loc="upper left", fontsize=7.8)

        else:
            stage_idx = 3
            p = (frame_idx - c3_end + 1) / n4
            k = max(2, int(round(min(1.0, p * 1.18) * life)))
            _draw_stage_banner(fig, stage_idx, chosen_unit, life)

            ax1 = fig.add_axes([0.08, 0.14, 0.41, 0.66])
            ax2 = fig.add_axes([0.57, 0.14, 0.40, 0.66])

            # Left: Raw linear RUL vs Piecewise-linear capped RUL
            ax1.axhline(
                cfg.r_early,
                color=PALETTE["amber"],
                ls="--",
                lw=1.3,
                label=f"Cap R_early = {cfg.r_early}",
            )
            ax1.plot(
                cycles[:k],
                rul_raw[:k],
                color=PALETTE["muted"],
                ls=":",
                lw=1.6,
                label="Uncapped RUL",
            )
            ax1.plot(
                cycles[:k],
                rul_cap[:k],
                color=PALETTE["blue"],
                lw=2.3,
                label="Piecewise-Linear RUL",
            )
            ax1.set_xlim(0, life * 1.03)
            ax1.set_ylim(-6, life * 1.05)
            ax1.set_xlabel("Operating Cycle")
            ax1.set_ylabel("Remaining Useful Life (cycles)")
            ax1.set_title("Target Formulation: R_early = 125 Cap", fontsize=9.6)
            ax1.legend(loc="upper right", fontsize=7.8)

            # Right: Engineered Health Index HI(t)
            ax2.axhspan(0.0, 0.2, color=PALETTE["vermilion"], alpha=0.09)
            ax2.plot(
                cycles[:k],
                hi_vals[:k],
                color=PALETTE["teal"],
                lw=2.1,
                label="Health Index HI(t)",
            )
            if k == life:
                ax2.scatter(
                    [cycles[-1]],
                    [hi_vals[-1]],
                    color=PALETTE["vermilion"],
                    marker="X",
                    s=55,
                    zorder=6,
                    label="Failure (RUL = 0)",
                )
            ax2.set_xlim(0, life * 1.03)
            ax2.set_ylim(-0.05, 1.05)
            ax2.set_xlabel("Operating Cycle")
            ax2.set_ylabel("Health Index HI(t) [1 → 0]")
            ax2.set_title("Engineered Health Index (Ridge HI)", fontsize=9.6)
            ax2.legend(loc="upper right", fontsize=7.8)

    anim = animation.FuncAnimation(fig, _render_frame, frames=total_frames, interval=1000 / fps)

    out = output_path or (cfg.paths.animations / "01_data_cleaning.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Failed to write non-empty GIF: {out}")
    size_mb = out.stat().st_size / (1024 * 1024)
    max_mb = float(cfg.viz.get("gif_max_mb", 8.0))
    if size_mb > max_mb:
        raise ValueError(f"GIF {out.name} is {size_mb:.2f} MB, exceeding limit {max_mb:.2f} MB.")

    logger.info("Saved %s (%.2f MB, %d frames @ %d FPS)", out.name, size_mb, total_frames, fps)
    return out


def animate_learning_curve(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    n_estimators: int = 300,
    n_frames: int = 52,
    hold_frames: int = 10,
    output_path: Path | None = None,
) -> Path:
    """GIF 02: Gradient Boosting staged learning curve (Underfitting -> Optimal -> Overfitting).

    Uses a strictly grouped train/validation split (``GroupShuffleSplit`` by ``unit_id``)
    and ``GradientBoostingRegressor.staged_predict`` to animate Train vs Validation RMSE
    and Validation NASA PHM08 Score across boosting iterations ``1..n_estimators``.
    """
    apply_style()
    feat_cols = get_feature_columns(train_df)
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["rul"].to_numpy(dtype=float)
    groups = train_df["unit_id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=cfg.random_state)
    tr_idx, va_idx = next(gss.split(X, y, groups))
    n_tr_units = int(len(np.unique(groups[tr_idx])))
    n_va_units = int(len(np.unique(groups[va_idx])))

    gbr = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        max_features="sqrt",
        random_state=cfg.random_state,
    )
    gbr.fit(X[tr_idx], y[tr_idx])

    iters = np.arange(1, n_estimators + 1)
    tr_rmse = np.empty(n_estimators, dtype=float)
    va_rmse = np.empty(n_estimators, dtype=float)
    va_nasa = np.empty(n_estimators, dtype=float)

    for i, yp in enumerate(gbr.staged_predict(X[tr_idx])):
        tr_rmse[i] = rmse(y[tr_idx], np.clip(yp, 0.0, None))
    for i, yp in enumerate(gbr.staged_predict(X[va_idx])):
        yp_c = np.clip(yp, 0.0, None)
        va_rmse[i] = rmse(y[va_idx], yp_c)
        va_nasa[i] = nasa_phm08_score(y[va_idx], yp_c)

    best_idx = int(np.argmin(va_rmse))
    best_iter = int(iters[best_idx])
    best_val_rmse = float(va_rmse[best_idx])
    best_val_nasa = float(va_nasa[best_idx])

    # Build frame schedule (smoothly sampled iterations + final pause)
    step_indices = np.unique(
        np.round(np.linspace(0, n_estimators - 1, max(4, n_frames))).astype(int)
    )
    frame_schedule = list(step_indices) + [n_estimators - 1] * max(1, hold_frames)

    dpi = min(int(cfg.viz.get("gif_dpi", 90)), 100)
    fps = min(int(cfg.viz.get("gif_fps", 12)), 12)
    max_w_px = int(cfg.viz.get("gif_max_width_px", 900))
    fig_w = min(9.5, max_w_px / dpi)
    fig_h = 5.2

    rmse_ymax = max(float(tr_rmse.max()), float(va_rmse.max())) * 1.08
    nasa_ymin = max(1.0, float(va_nasa.min()) * 0.72)
    nasa_ymax = float(va_nasa.max()) * 1.35

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def _regime_info(curr_iter: int) -> tuple[str, str]:
        if curr_iter < max(15, int(best_iter * 0.65)):
            return (
                "UNDERFITTING — High bias, model still learning degradation trend",
                PALETTE["amber"],
            )
        if curr_iter <= int(best_iter * 1.25):
            return (
                f"OPTIMAL GENERALIZATION — Best Val RMSE = {best_val_rmse:.2f} cyc "
                f"@ iter {best_iter}",
                PALETTE["teal"],
            )
        return (
            "OVERFITTING REGIME — Train RMSE drops while Val RMSE plateaus/rises",
            PALETTE["vermilion"],
        )

    def _render_frame(frame_i: int) -> None:
        fig.clear()
        idx = frame_schedule[frame_i]
        curr_iter = int(iters[idx])
        k = idx + 1

        regime_text, regime_color = _regime_info(curr_iter)

        # Header + regime banner
        fig.text(
            0.5,
            0.965,
            f"NASA C-MAPSS {subset}: Gradient Boosting Learning Curve "
            f"(Iteration {curr_iter} / {n_estimators})",
            ha="center",
            va="top",
            fontsize=11.0,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        fig.text(
            0.5,
            0.905,
            regime_text,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color="#FFFFFF",
            bbox={
                "boxstyle": "round,pad=0.28",
                "fc": regime_color,
                "ec": "none",
            },
        )
        fig.text(
            0.985,
            0.015,
            f"{source_caption(subset)} | Grouped split: "
            f"{n_tr_units} train / {n_va_units} val units",
            ha="right",
            va="bottom",
            fontsize=7.4,
            style="italic",
            color=PALETTE["slate"],
        )

        ax1 = fig.add_axes([0.08, 0.16, 0.41, 0.64])
        ax2 = fig.add_axes([0.57, 0.16, 0.40, 0.64])

        # Panel A: Train vs Validation RMSE
        ax1.axvspan(1, max(15, int(best_iter * 0.65)), color=PALETTE["amber"], alpha=0.07)
        ax1.axvspan(int(best_iter * 1.25), n_estimators, color=PALETTE["vermilion"], alpha=0.06)
        ax1.plot(
            iters[:k],
            tr_rmse[:k],
            color=PALETTE["blue"],
            lw=2.0,
            label=f"Train RMSE ({tr_rmse[idx]:.2f} cyc)",
        )
        ax1.plot(
            iters[:k],
            va_rmse[:k],
            color=PALETTE["vermilion"],
            lw=2.2,
            label=f"Val RMSE ({va_rmse[idx]:.2f} cyc)",
        )
        if k > best_idx:
            ax1.axvline(best_iter, color=PALETTE["teal"], ls="--", lw=1.3, alpha=0.85)
            ax1.scatter(
                [best_iter],
                [best_val_rmse],
                marker="*",
                s=110,
                color=PALETTE["teal"],
                edgecolors=PALETTE["navy"],
                linewidths=0.6,
                zorder=6,
                label=f"Best Val ({best_val_rmse:.2f} @ {best_iter})",
            )
        ax1.set_xlim(1, n_estimators)
        ax1.set_ylim(0.0, rmse_ymax)
        ax1.set_xlabel("Boosting Iterations (Number of Trees)")
        ax1.set_ylabel("RMSE (cycles)")
        ax1.set_title("A. Train vs Validation RMSE", fontsize=9.8)
        ax1.legend(loc="upper right", fontsize=7.6)

        # Panel B: Validation NASA PHM08 Score (log scale)
        ax2.plot(
            iters[:k],
            va_nasa[:k],
            color=PALETTE["navy"],
            lw=2.1,
            label=f"Val NASA Score ({va_nasa[idx]:,.0f})",
        )
        if k > best_idx:
            ax2.axvline(best_iter, color=PALETTE["teal"], ls="--", lw=1.3, alpha=0.85)
            ax2.scatter(
                [best_iter],
                [best_val_nasa],
                marker="*",
                s=110,
                color=PALETTE["teal"],
                edgecolors=PALETTE["navy"],
                linewidths=0.6,
                zorder=6,
                label=f"At Best RMSE ({best_val_nasa:,.0f})",
            )
        ax2.set_yscale("log")
        ax2.set_xlim(1, n_estimators)
        ax2.set_ylim(nasa_ymin, nasa_ymax)
        ax2.set_xlabel("Boosting Iterations (Number of Trees)")
        ax2.set_ylabel("Validation NASA PHM08 Score (log)")
        ax2.set_title("B. Validation Asymmetric NASA Penalty", fontsize=9.8)
        ax2.legend(loc="upper right", fontsize=7.6)

    anim = animation.FuncAnimation(
        fig, _render_frame, frames=len(frame_schedule), interval=1000 / fps
    )

    out = output_path or (cfg.paths.animations / "02_learning_curve.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Failed to write non-empty GIF: {out}")
    size_mb = out.stat().st_size / (1024 * 1024)
    max_mb = float(cfg.viz.get("gif_max_mb", 8.0))
    if size_mb > max_mb:
        raise ValueError(f"GIF {out.name} is {size_mb:.2f} MB, exceeding limit {max_mb:.2f} MB.")

    logger.info(
        "Saved %s (%.2f MB, %d frames @ %d FPS; best val RMSE=%.2f @ iter %d)",
        out.name,
        size_mb,
        len(frame_schedule),
        fps,
        best_val_rmse,
        best_iter,
    )
    return out


def _select_tracking_unit(
    test_df: pd.DataFrame,
    *,
    min_cycles: int = 180,
    max_final_rul: float = 20.0,
) -> int:
    """Select a compelling test engine with a long trajectory degrading past alert threshold.

    Filters test units with ``max_cycle >= min_cycles`` and final ``rul_uncapped <= max_final_rul``,
    then returns the longest trajectory (tie-breaking by lowest ``unit_id``). Falls back to the
    longest available unit when running on small synthetic fixtures.
    """
    summary = (
        test_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .agg(
            max_cycle=("cycle", "max"),
            final_rul=("rul_uncapped" if "rul_uncapped" in test_df.columns else "rul", "last"),
        )
    )
    candidates = summary[
        (summary["max_cycle"] >= min_cycles) & (summary["final_rul"] <= max_final_rul)
    ]
    pool = candidates if not candidates.empty else summary
    chosen = pool.sort_values(["max_cycle", "unit_id"], ascending=[False, True]).iloc[0]
    return int(chosen["unit_id"])


def generate_engine_rul_tracking_gif(
    test_df: pd.DataFrame,
    estimator: Any,
    feature_cols: list[str],
    q_bundle: dict[str, Any],
    cfg: Config,
    *,
    subset: str = "FD001",
    unit_id: int | None = None,
    n_frames: int = 66,
    hold_frames: int = 14,
    output_path: Path | None = None,
) -> Path:
    """GIF 03 (``03_engine_rul_tracking.gif``): real-time cockpit RUL tracking dashboard.

    Animates a single test turbofan cycle-by-cycle with:
    - Main panel: predicted RUL curve, shaded 95% prediction interval, true RUL (capped +
      uncapped dashed), maintenance alert threshold line, and vertical cycle cursor.
    - Right-top panel: live Health Index ``HI(t)`` gauge (``1.0`` Healthy -> ``0.0`` Worn)
      and numeric RUL/PI/error telemetry readout.
    - Right-bottom panel: ``HI(t)`` degradation mini-trend.
    - Dynamic status banner: ``NOMINAL OPERATION`` -> ``WEAR ONSET — MONITOR`` ->
      ``SCHEDULE SHOP VISIT`` showing the exact alert-trigger cycle.
    """
    apply_style()
    chosen_unit = unit_id if unit_id is not None else _select_tracking_unit(test_df)
    u_df = (
        test_df[test_df["unit_id"] == chosen_unit]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    if u_df.empty:
        raise ValueError(f"Unit {chosen_unit} not found in test_df.")

    cycles = u_df["cycle"].to_numpy(dtype=int)
    max_cycle = int(cycles[-1])
    X_unit = u_df[feature_cols].to_numpy(dtype=float)
    pred_rul = np.clip(np.asarray(estimator.predict(X_unit), dtype=float), 0.0, None)

    q_cols = list(q_bundle["feature_columns"])
    X_q = u_df[q_cols].to_numpy(dtype=float)
    pi_low, pi_high = predict_prediction_intervals(q_bundle, X_q, clip_zero=True)

    true_cap = (
        u_df["rul"].to_numpy(dtype=float)
        if "rul" in u_df.columns
        else np.minimum(u_df["rul_uncapped"].to_numpy(dtype=float), float(cfg.r_early))
    )
    true_unc = (
        u_df["rul_uncapped"].to_numpy(dtype=float)
        if "rul_uncapped" in u_df.columns
        else true_cap.copy()
    )
    hi_vals = (
        u_df["health_index"].to_numpy(dtype=float)
        if "health_index" in u_df.columns
        else np.clip(pred_rul / max(float(cfg.r_early), 1.0), 0.0, 1.0)
    )

    alert_thr = int(cfg.alert_threshold)
    monitor_thr = max(alert_thr * 2, 60)
    alert_hits = np.flatnonzero(pred_rul <= float(alert_thr))
    alert_idx: int | None = int(alert_hits[0]) if alert_hits.size > 0 else None
    alert_cycle: int | None = int(cycles[alert_idx]) if alert_idx is not None else None

    # Build smooth frame schedule guaranteeing inclusion of alert_idx and final cycle
    base_indices = np.round(np.linspace(0, len(cycles) - 1, max(4, n_frames))).astype(int)
    if alert_idx is not None:
        base_indices = np.append(base_indices, alert_idx)
    step_indices = np.unique(base_indices)
    frame_schedule = list(step_indices) + [len(cycles) - 1] * max(1, hold_frames)

    dpi = min(int(cfg.viz.get("gif_dpi", 90)), 100)
    fps = min(int(cfg.viz.get("gif_fps", 12)), 12)
    max_w_px = int(cfg.viz.get("gif_max_width_px", 900))
    fig_w = min(9.5, max_w_px / dpi)
    fig_h = 5.4
    y_max = max(float(cfg.r_early) + 32.0, float(np.max(pi_high)) * 1.05)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def _status_banner(curr_pred: float, curr_cycle: int) -> tuple[str, str]:
        if curr_pred <= float(alert_thr) or (
            alert_cycle is not None and curr_cycle >= alert_cycle
        ):
            trig = f" @ CYCLE {alert_cycle}" if alert_cycle is not None else ""
            return (
                f"SCHEDULE SHOP VISIT — ALERT TRIGGERED{trig} "
                f"(Pred RUL <= {alert_thr} cycles)",
                PALETTE["vermilion"],
            )
        if curr_pred <= float(monitor_thr):
            return (
                f"WEAR ONSET — MONITOR CLOSELY "
                f"({alert_thr} < Pred RUL <= {monitor_thr} cycles)",
                PALETTE["amber"],
            )
        return (
            f"NOMINAL OPERATION — HEALTHY FLEET ENVELOPE (Pred RUL > {monitor_thr} cycles)",
            PALETTE["teal"],
        )

    def _render_frame(frame_i: int) -> None:
        fig.clear()
        idx = frame_schedule[frame_i]
        k = idx + 1
        curr_cyc = int(cycles[idx])
        curr_pred = float(pred_rul[idx])
        curr_lo = float(pi_low[idx])
        curr_hi_pi = float(pi_high[idx])
        curr_true = float(true_cap[idx])
        curr_true_unc = float(true_unc[idx])
        curr_err = curr_pred - curr_true
        curr_hi = float(hi_vals[idx])

        banner_text, banner_color = _status_banner(curr_pred, curr_cyc)

        # Header & dynamic maintenance status banner
        fig.text(
            0.5,
            0.968,
            f"NASA C-MAPSS {subset} — Real-Time Prognostics Dashboard "
            f"(Test Engine #{chosen_unit} | Cycle {curr_cyc} / {max_cycle})",
            ha="center",
            va="top",
            fontsize=10.8,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        fig.text(
            0.5,
            0.908,
            banner_text,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.28", "fc": banner_color, "ec": "none"},
        )

        # Main Panel: Cycle-by-cycle RUL tracking with 95% PI
        ax_main = fig.add_axes([0.075, 0.14, 0.585, 0.68])
        ax_main.axhspan(0.0, float(alert_thr), color=PALETTE["vermilion"], alpha=0.09, zorder=0)
        ax_main.axhline(
            float(alert_thr),
            color=PALETTE["vermilion"],
            ls="--",
            lw=1.4,
            zorder=2,
            label=f"Alert Threshold ({alert_thr} cyc)",
        )
        ax_main.fill_between(
            cycles[:k],
            pi_low[:k],
            pi_high[:k],
            color=PALETTE["sky"],
            alpha=0.28,
            zorder=1,
            label="95% Prediction Interval",
        )
        ax_main.plot(
            cycles[:k],
            true_unc[:k],
            color=PALETTE["muted"],
            ls="--",
            lw=1.2,
            alpha=0.85,
            zorder=2,
            label="True RUL (uncapped)",
        )
        ax_main.plot(
            cycles[:k],
            true_cap[:k],
            color=PALETTE["navy"],
            lw=1.9,
            zorder=3,
            label=f"True RUL (capped <= {cfg.r_early})",
        )
        ax_main.plot(
            cycles[:k],
            pred_rul[:k],
            color=PALETTE["blue"],
            lw=2.3,
            zorder=4,
            label="Predicted RUL (Ridge)",
        )
        ax_main.axvline(curr_cyc, color=PALETTE["slate"], ls=":", lw=1.1, alpha=0.85, zorder=3)
        ax_main.scatter(
            [curr_cyc],
            [curr_pred],
            color=banner_color,
            edgecolors="#FFFFFF",
            linewidths=1.0,
            s=62,
            zorder=6,
        )

        if alert_idx is not None and idx >= alert_idx and alert_cycle is not None:
            ax_main.scatter(
                [alert_cycle],
                [float(pred_rul[alert_idx])],
                marker="*",
                s=135,
                color=PALETTE["vermilion"],
                edgecolors=PALETTE["navy"],
                linewidths=0.7,
                zorder=7,
            )
            ax_main.annotate(
                f"Alert @ cyc {alert_cycle}",
                xy=(alert_cycle, float(pred_rul[alert_idx])),
                xytext=(max(10, alert_cycle - int(max_cycle * 0.34)), float(alert_thr) + 18.0),
                fontsize=7.9,
                fontweight="bold",
                color=PALETTE["vermilion"],
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "fc": "#FFFFFF",
                    "ec": PALETTE["vermilion"],
                    "lw": 0.9,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": PALETTE["vermilion"],
                    "lw": 1.1,
                },
                zorder=8,
            )

        ax_main.set_xlim(0, max_cycle * 1.03)
        ax_main.set_ylim(-4.0, y_max)
        ax_main.set_xlabel("Operating Cycle")
        ax_main.set_ylabel("Remaining Useful Life (cycles)")
        ax_main.set_title("Cycle-by-Cycle RUL Forecast & 95% Prediction Interval", fontsize=9.6)
        ax_main.legend(loc="lower left", fontsize=7.2, framealpha=0.92, ncol=2)

        # Right-Top Panel: Health Index Gauge + Live Telemetry Readout
        ax_gauge = fig.add_axes([0.71, 0.50, 0.265, 0.32])
        ax_gauge.set_xlim(0.0, 1.0)
        ax_gauge.set_ylim(0.0, 1.0)
        ax_gauge.axis("off")

        card = mpatches.FancyBboxPatch(
            (0.0, 0.0),
            1.0,
            1.0,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=PALETTE["panel_bg"],
            edgecolor=PALETTE["light_grey"],
            linewidth=1.0,
        )
        ax_gauge.add_patch(card)
        ax_gauge.text(
            0.5,
            0.91,
            "HEALTH INDEX GAUGE  HI(t)",
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )

        # Segmented horizontal gauge bar (0.0 Worn -> 1.0 Healthy)
        bar_x0, bar_y0, bar_w, bar_h = 0.07, 0.66, 0.86, 0.13
        ax_gauge.add_patch(
            mpatches.Rectangle(
                (bar_x0, bar_y0), bar_w * 0.25, bar_h, fc=PALETTE["vermilion"], alpha=0.25
            )
        )
        ax_gauge.add_patch(
            mpatches.Rectangle(
                (bar_x0 + bar_w * 0.25, bar_y0),
                bar_w * 0.30,
                bar_h,
                fc=PALETTE["amber"],
                alpha=0.25,
            )
        )
        ax_gauge.add_patch(
            mpatches.Rectangle(
                (bar_x0 + bar_w * 0.55, bar_y0),
                bar_w * 0.45,
                bar_h,
                fc=PALETTE["teal"],
                alpha=0.25,
            )
        )
        hi_color = (
            PALETTE["vermilion"]
            if curr_hi <= 0.25
            else (PALETTE["amber"] if curr_hi <= 0.55 else PALETTE["teal"])
        )
        ax_gauge.add_patch(
            mpatches.Rectangle(
                (bar_x0, bar_y0),
                bar_w * float(np.clip(curr_hi, 0.0, 1.0)),
                bar_h,
                fc=hi_color,
                alpha=0.92,
            )
        )
        ax_gauge.add_patch(
            mpatches.Rectangle(
                (bar_x0, bar_y0), bar_w, bar_h, fill=False, ec=PALETTE["navy"], lw=0.9
            )
        )
        ax_gauge.text(bar_x0, bar_y0 - 0.03, "0.0 Worn", ha="left", va="top", fontsize=6.8)
        ax_gauge.text(
            bar_x0 + bar_w, bar_y0 - 0.03, "1.0 Healthy", ha="right", va="top", fontsize=6.8
        )
        ax_gauge.text(
            0.5,
            0.54,
            f"HI = {curr_hi:.2f}",
            ha="center",
            va="top",
            fontsize=11.0,
            fontweight="bold",
            color=hi_color,
        )

        # Live telemetry text rows inside card
        readout_lines = [
            f"Pred RUL : {curr_pred:5.1f} cyc",
            f"95% PI   : [{curr_lo:4.1f}, {curr_hi_pi:5.1f}]",
            f"True RUL : {curr_true_unc:5.0f} (cap {curr_true:.0f})",
            f"Error    : {curr_err:+5.1f} cyc",
        ]
        ax_gauge.text(
            0.08,
            0.39,
            "\n".join(readout_lines),
            ha="left",
            va="top",
            fontsize=7.6,
            family="monospace",
            color=PALETTE["navy"],
            linespacing=1.35,
        )

        # Right-Bottom Panel: Health Index Mini-Trend
        ax_hi = fig.add_axes([0.725, 0.14, 0.25, 0.29])
        ax_hi.axhspan(0.0, 0.25, color=PALETTE["vermilion"], alpha=0.09, zorder=0)
        ax_hi.plot(cycles[:k], hi_vals[:k], color=PALETTE["teal"], lw=1.9, zorder=3)
        ax_hi.axvline(curr_cyc, color=PALETTE["slate"], ls=":", lw=1.0, alpha=0.8)
        ax_hi.scatter(
            [curr_cyc],
            [curr_hi],
            color=hi_color,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            s=42,
            zorder=5,
        )
        ax_hi.set_xlim(0, max_cycle * 1.03)
        ax_hi.set_ylim(-0.04, 1.04)
        ax_hi.set_xlabel("Cycle", fontsize=8.0)
        ax_hi.set_ylabel("HI(t)", fontsize=8.0)
        ax_hi.set_title("Health Index Trend", fontsize=8.8)
        ax_hi.tick_params(labelsize=7.5)

        # Footer
        fig.text(
            0.02,
            0.015,
            f"Engine #{chosen_unit} | Final true RUL = {true_unc[-1]:.0f} cyc | "
            f"Final pred RUL = {pred_rul[-1]:.1f} cyc",
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["slate"],
        )
        fig.text(
            0.985,
            0.015,
            source_caption(subset),
            ha="right",
            va="bottom",
            fontsize=7.6,
            style="italic",
            color=PALETTE["slate"],
        )

    anim = animation.FuncAnimation(
        fig, _render_frame, frames=len(frame_schedule), interval=1000 / fps
    )

    out = output_path or (cfg.paths.animations / "03_engine_rul_tracking.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Failed to write non-empty GIF: {out}")
    size_mb = out.stat().st_size / (1024 * 1024)
    max_mb = float(cfg.viz.get("gif_max_mb", 8.0))
    if size_mb > max_mb:
        raise ValueError(f"GIF {out.name} is {size_mb:.2f} MB, exceeding limit {max_mb:.2f} MB.")

    logger.info(
        "Saved %s (%.2f MB, %d frames @ %d FPS; Unit %d, len=%d, alert_cycle=%s, "
        "final true=%.0f / pred=%.1f)",
        out.name,
        size_mb,
        len(frame_schedule),
        fps,
        chosen_unit,
        max_cycle,
        alert_cycle,
        float(true_unc[-1]),
        float(pred_rul[-1]),
    )
    return out


def generate_weibull_fleet_gif(
    train_df: pd.DataFrame,
    cfg: Config,
    *,
    subset: str = "FD001",
    n_frames: int = 64,
    hold_frames: int = 14,
    output_path: Path | None = None,
) -> Path:
    """GIF 04 (``04_weibull_fleet.gif``): Weibull fleet survival emerging as engines fail.

    Animates chronological run-to-failure events across the training fleet with:
    - Panel A: Empirical Kaplan-Meier step survival curve + Bernard median-rank failure
      markers emerging alongside the fitted 2-parameter Weibull ``R(t)`` curve, with
      ``B10``, ``MTTF``, and ``B50`` milestones lighting up as fleet survival crosses 90% & 50%.
    - Panel B: Live 10x10 fleet status grid showing surviving (teal) vs failed (vermilion)
      engines and a live survivor counter.
    - Panel C: Increasing wear-out hazard rate ``h(t)`` (``beta > 1``) unfolding with cycles.
    """
    apply_style()
    lifetimes = np.sort(extract_unit_lifetimes(train_df))
    n_fleet = int(len(lifetimes))
    min_life = float(lifetimes[0])
    max_life = float(lifetimes[-1])

    wb = fit_weibull(lifetimes)
    b10_val = b_life(0.10, wb.beta, wb.eta)
    b50_val = b_life(0.50, wb.beta, wb.eta)
    mttf_val = mttf(wb.beta, wb.eta)

    # Bernard median-rank empirical survival at each ordered failure time
    ranks = np.arange(1, n_fleet + 1, dtype=float)
    bernard_surv = 1.0 - (ranks - 0.3) / (n_fleet + 0.4)

    # Smooth grid for theoretical Weibull R(t) and hazard h(t)
    t_grid = np.linspace(0.0, max_life * 1.04, 300)
    r_grid = reliability_R(t_grid, wb.beta, wb.eta)
    h_grid = hazard_h(t_grid, wb.beta, wb.eta) * 100.0  # failures per 100 cycles

    # Build chronological cycle schedule: fast sweep through early zero-failure zone,
    # dense coverage across [min_life - 10, max_life], guaranteeing milestone hits
    early_t = np.linspace(0.0, max(0.0, min_life - 8.0), max(4, n_frames // 8), endpoint=False)
    active_t = np.linspace(max(1.0, min_life - 8.0), max_life, max(10, n_frames - len(early_t)))
    milestones = np.array([min_life, b10_val, mttf_val, b50_val, max_life], dtype=float)
    t_steps = np.unique(np.round(np.concatenate([early_t, active_t, milestones]), 1))
    frame_schedule = list(t_steps) + [max_life] * max(1, hold_frames)

    # Grid dimensions for fleet status matrix (10x10 for FD001)
    n_cols_grid = int(np.ceil(np.sqrt(n_fleet)))
    n_rows_grid = int(np.ceil(n_fleet / n_cols_grid))

    dpi = min(int(cfg.viz.get("gif_dpi", 90)), 100)
    fps = min(int(cfg.viz.get("gif_fps", 12)), 12)
    max_w_px = int(cfg.viz.get("gif_max_width_px", 900))
    fig_w = min(9.5, max_w_px / dpi)
    fig_h = 5.4

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)

    def _fleet_banner(curr_t: float, n_failed: int) -> tuple[str, str]:
        if n_failed == 0:
            return (
                f"EARLY LIFE — ZERO FAILURES ({n_fleet}/{n_fleet} Engines Active | "
                f"First failure @ cycle {int(min_life)})",
                PALETTE["teal"],
            )
        if curr_t < b50_val:
            return (
                f"WEAR-OUT ONSET — B10 = {b10_val:.1f} cyc CROSSED | "
                f"Fleet Surviving: {n_fleet - n_failed}/{n_fleet} "
                f"({100.0 * (n_fleet - n_failed) / n_fleet:.0f}%)",
                PALETTE["amber"],
            )
        return (
            f"ACCELERATED WEAR-OUT — MTTF = {mttf_val:.1f} & B50 = {b50_val:.1f} cyc CROSSED | "
            f"Fleet Surviving: {n_fleet - n_failed}/{n_fleet} "
            f"({100.0 * (n_fleet - n_failed) / n_fleet:.0f}%)",
            PALETTE["vermilion"],
        )

    def _render_frame(frame_i: int) -> None:
        fig.clear()
        curr_t = float(frame_schedule[frame_i])
        failed_mask = lifetimes <= curr_t
        n_failed = int(np.sum(failed_mask))
        n_surv = n_fleet - n_failed
        emp_surv_now = n_surv / n_fleet
        wb_surv_now = float(reliability_R(curr_t, wb.beta, wb.eta))

        banner_text, banner_color = _fleet_banner(curr_t, n_failed)

        # Header + live wear-out banner
        fig.text(
            0.5,
            0.972,
            f"NASA C-MAPSS {subset}: Weibull Fleet Survival Replay — "
            f"Cycle {curr_t:5.1f} / {int(max_life)}  (β = {wb.beta:.2f}, η = {wb.eta:.1f} cyc)",
            ha="center",
            va="top",
            fontsize=10.8,
            fontweight="bold",
            color=PALETTE["navy"],
        )
        fig.text(
            0.5,
            0.916,
            banner_text,
            ha="center",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color="#FFFFFF",
            bbox={"boxstyle": "round,pad=0.26", "fc": banner_color, "ec": "none"},
        )

        ax_surv = fig.add_axes([0.075, 0.145, 0.56, 0.675])
        ax_grid = fig.add_axes([0.695, 0.485, 0.275, 0.335])
        ax_haz = fig.add_axes([0.695, 0.145, 0.275, 0.245])

        # --- Panel A: Empirical Kaplan-Meier + Bernard + Weibull R(t) ---
        ax_surv.plot(
            t_grid,
            r_grid * 100.0,
            color=PALETTE["light_grey"],
            ls="--",
            lw=1.3,
            label="Weibull R(t) (full horizon)",
        )
        g_mask = t_grid <= curr_t
        if np.any(g_mask):
            ax_surv.plot(
                t_grid[g_mask],
                r_grid[g_mask] * 100.0,
                color=PALETTE["navy"],
                lw=2.3,
                label=f"Fitted Weibull R(t) ({wb_surv_now * 100.0:.1f}%)",
            )

        # Empirical Kaplan-Meier step function up to curr_t
        km_t = [0.0]
        km_s = [100.0]
        if n_failed > 0:
            failed_times = lifetimes[failed_mask]
            for idx_f, ft in enumerate(failed_times):
                km_t.append(float(ft))
                km_s.append(100.0 * (n_fleet - (idx_f + 1)) / n_fleet)
            ax_surv.scatter(
                failed_times,
                bernard_surv[failed_mask] * 100.0,
                s=16,
                color=PALETTE["vermilion"],
                alpha=0.72,
                zorder=4,
                label="Bernard median ranks",
            )
        km_t.append(curr_t)
        km_s.append(emp_surv_now * 100.0)
        ax_surv.step(
            km_t,
            km_s,
            where="post",
            color=PALETTE["blue"],
            lw=2.0,
            zorder=5,
            label=f"Empirical K-M ({emp_surv_now * 100.0:.0f}%)",
        )

        # Current cycle cursor
        ax_surv.axvline(curr_t, color=PALETTE["slate"], ls=":", lw=1.2, alpha=0.85)
        ax_surv.scatter(
            [curr_t],
            [wb_surv_now * 100.0],
            s=42,
            color=PALETTE["navy"],
            zorder=7,
        )

        # Dynamic milestone callouts (B10 @ 90%, MTTF, B50 @ 50%)
        if curr_t >= b10_val:
            ax_surv.axhline(90.0, color=PALETTE["amber"], ls=":", lw=0.9, alpha=0.7)
            ax_surv.axvline(b10_val, color=PALETTE["amber"], ls="--", lw=1.3, alpha=0.9)
            ax_surv.scatter(
                [b10_val],
                [90.0],
                marker="D",
                s=52,
                color=PALETTE["amber"],
                edgecolors=PALETTE["navy"],
                linewidths=0.7,
                zorder=8,
            )
            ax_surv.text(
                b10_val - 6.0,
                92.5,
                f"B10 = {b10_val:.1f}",
                ha="right",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#9A5B00",
            )

        if curr_t >= mttf_val:
            r_mttf = float(reliability_R(mttf_val, wb.beta, wb.eta)) * 100.0
            ax_surv.axvline(mttf_val, color=PALETTE["teal"], ls="--", lw=1.2, alpha=0.85)
            ax_surv.scatter(
                [mttf_val],
                [r_mttf],
                marker="*",
                s=85,
                color=PALETTE["teal"],
                edgecolors=PALETTE["navy"],
                linewidths=0.6,
                zorder=8,
            )
            ax_surv.text(
                mttf_val + 6.0,
                r_mttf + 4.0,
                f"MTTF = {mttf_val:.1f}",
                ha="left",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["teal"],
            )

        if curr_t >= b50_val:
            ax_surv.axhline(50.0, color=PALETTE["vermilion"], ls=":", lw=0.9, alpha=0.7)
            ax_surv.axvline(b50_val, color=PALETTE["vermilion"], ls="--", lw=1.2, alpha=0.85)
            ax_surv.scatter(
                [b50_val],
                [50.0],
                marker="D",
                s=52,
                color=PALETTE["vermilion"],
                edgecolors=PALETTE["navy"],
                linewidths=0.7,
                zorder=8,
            )
            ax_surv.text(
                b50_val + 6.0,
                43.0,
                f"B50 = {b50_val:.1f}",
                ha="left",
                va="top",
                fontsize=7.8,
                fontweight="bold",
                color=PALETTE["vermilion"],
            )

        ax_surv.set_xlim(0.0, max_life * 1.04)
        ax_surv.set_ylim(-3.0, 105.0)
        ax_surv.set_xlabel("Operating Cycles (t)")
        ax_surv.set_ylabel("Fleet Survival Probability R(t) (%)")
        ax_surv.set_title("A. Empirical Fleet Survival vs Fitted Weibull R(t)", fontsize=9.8)
        ax_surv.legend(loc="lower left", fontsize=7.4)

        # --- Panel B: Live Fleet Status Grid (10x10 engines) ---
        ax_grid.set_xlim(-0.5, n_cols_grid - 0.5)
        ax_grid.set_ylim(-0.5, n_rows_grid - 0.5)
        ax_grid.invert_yaxis()
        ax_grid.set_xticks([])
        ax_grid.set_yticks([])
        ax_grid.grid(False)
        for spine in ax_grid.spines.values():
            spine.set_visible(False)

        for idx_u in range(n_fleet):
            r_i = idx_u // n_cols_grid
            c_i = idx_u % n_cols_grid
            is_failed = bool(failed_mask[idx_u])
            fc = PALETTE["vermilion"] if is_failed else PALETTE["teal"]
            rect = mpatches.FancyBboxPatch(
                (c_i - 0.40, r_i - 0.40),
                0.80,
                0.80,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=fc,
                edgecolor="#FFFFFF",
                linewidth=0.6,
                alpha=0.88 if not is_failed else 0.78,
            )
            ax_grid.add_patch(rect)

        ax_grid.set_title(
            f"B. Fleet Status: {n_surv} Active / {n_failed} Failed",
            fontsize=9.2,
            color=PALETTE["navy"],
        )

        # --- Panel C: Instantaneous Wear-Out Hazard Rate h(t) ---
        ax_haz.plot(t_grid, h_grid, color=PALETTE["light_grey"], ls="--", lw=1.1)
        if np.any(g_mask):
            ax_haz.fill_between(
                t_grid[g_mask],
                0.0,
                h_grid[g_mask],
                color=PALETTE["vermilion"],
                alpha=0.15,
            )
            ax_haz.plot(t_grid[g_mask], h_grid[g_mask], color=PALETTE["vermilion"], lw=1.9)
        ax_haz.axvline(curr_t, color=PALETTE["slate"], ls=":", lw=1.0, alpha=0.8)
        ax_haz.set_xlim(0.0, max_life * 1.04)
        ax_haz.set_ylim(0.0, float(np.max(h_grid)) * 1.12)
        ax_haz.set_xlabel("Cycle", fontsize=8.4)
        ax_haz.set_ylabel("h(t) (%/cyc)", fontsize=8.2)
        ax_haz.set_title(f"C. Wear-Out Hazard (β = {wb.beta:.2f} > 1)", fontsize=9.0)
        ax_haz.tick_params(labelsize=7.8)

        # Footer
        fig.text(
            0.02,
            0.015,
            f"Complete Run-to-Failure Fleet: N = {n_fleet} engines | "
            f"B10 = {b10_val:.1f} · MTTF = {mttf_val:.1f} · B50 = {b50_val:.1f} cycles",
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=PALETTE["slate"],
        )
        fig.text(
            0.985,
            0.015,
            source_caption(subset),
            ha="right",
            va="bottom",
            fontsize=7.6,
            style="italic",
            color=PALETTE["slate"],
        )

    anim = animation.FuncAnimation(
        fig, _render_frame, frames=len(frame_schedule), interval=1000 / fps
    )

    out = output_path or (cfg.paths.animations / "04_weibull_fleet.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.PillowWriter(fps=fps)
    anim.save(out, writer=writer, dpi=dpi)
    plt.close(fig)

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Failed to write non-empty GIF: {out}")
    size_mb = out.stat().st_size / (1024 * 1024)
    max_mb = float(cfg.viz.get("gif_max_mb", 8.0))
    if size_mb > max_mb:
        raise ValueError(f"GIF {out.name} is {size_mb:.2f} MB, exceeding limit {max_mb:.2f} MB.")

    logger.info(
        "Saved %s (%.2f MB, %d frames @ %d FPS; N=%d, beta=%.2f, MTTF=%.1f)",
        out.name,
        size_mb,
        len(frame_schedule),
        fps,
        n_fleet,
        wb.beta,
        mttf_val,
    )
    return out


def generate_animations(cfg: Config, subset: str = "FD001") -> list[Path]:
    """Generate all animations (GIF 01, GIF 02, GIF 03, GIF 04) for ``subset``."""
    train_df, _, _ = load_subset(subset, cfg)
    train_labeled = add_train_rul(train_df, r_early=cfg.r_early)
    paths = [
        animate_data_cleaning(train_labeled, cfg, subset=subset),
        generate_weibull_fleet_gif(train_labeled, cfg, subset=subset),
    ]

    feat_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    if feat_path.is_file():
        train_feat = pd.read_parquet(feat_path)
        paths.append(animate_learning_curve(train_feat, cfg, subset=subset))

    test_feat_path = cfg.paths.processed / f"test_features_{subset}.parquet"
    model_path = cfg.paths.models / f"best_model_{subset}.joblib"
    quantile_path = cfg.paths.models / f"quantile_models_{subset}.joblib"
    if test_feat_path.is_file() and model_path.is_file() and quantile_path.is_file():
        test_feat = pd.read_parquet(test_feat_path)
        bundle = joblib.load(model_path)
        q_bundle = joblib.load(quantile_path)
        paths.append(
            generate_engine_rul_tracking_gif(
                test_feat,
                bundle["estimator"],
                list(bundle["feature_columns"]),
                q_bundle,
                cfg,
                subset=subset,
            )
        )
    return paths
