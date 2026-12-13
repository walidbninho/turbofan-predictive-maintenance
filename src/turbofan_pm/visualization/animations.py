"""Animated educational GIF generators for turbofan PHM (GIF 01 & GIF 02)."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset
from turbofan_pm.evaluation import nasa_phm08_score, rmse
from turbofan_pm.features import HealthIndexTransformer, add_rolling_features
from turbofan_pm.models import get_feature_columns
from turbofan_pm.preprocessing import SensorPruner, add_train_rul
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


def generate_animations(cfg: Config, subset: str = "FD001") -> list[Path]:
    """Generate implemented animations (GIF 01 & GIF 02) for ``subset``."""
    train_df, _, _ = load_subset(subset, cfg)
    train_labeled = add_train_rul(train_df, r_early=cfg.r_early)
    paths = [animate_data_cleaning(train_labeled, cfg, subset=subset)]

    feat_path = cfg.paths.processed / f"train_features_{subset}.parquet"
    if feat_path.is_file():
        train_feat = pd.read_parquet(feat_path)
        paths.append(animate_learning_curve(train_feat, cfg, subset=subset))
    return paths
