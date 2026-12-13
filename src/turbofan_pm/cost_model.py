"""Aerospace maintenance economics & alert-threshold optimization model (Stretch S4).

Evaluates expected fleet maintenance cost per engine as a function of the predictive
maintenance alert threshold ``T_alert`` (cycles) using the empirical test-set RUL
prediction error distribution ``e_i = RUL_pred_i - RUL_true_i``:

- **Unplanned in-service failure / AOG** (late prediction ``e_i >= T_alert``):
  incurs ``C_unplanned`` (default ``$500k`` = 5x planned shop visit).
- **Planned shop visit** (timely alert ``e_i < T_alert``):
  incurs ``C_planned`` (default ``$100k``) plus wasted useful-life opportunity cost
  ``C_waste * (T_alert - e_i)`` (default ``$1k`` per unused flight cycle).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from turbofan_pm.config import Config
from turbofan_pm.visualization.style import (
    PALETTE,
    add_title_and_caption,
    apply_style,
    save_figure,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostParameters:
    """Aerospace engine maintenance cost structure (all values in thousands of USD, $k)."""

    c_planned_k: float = 100.0
    c_unplanned_k: float = 500.0
    c_waste_per_cycle_k: float = 1.0

    def __post_init__(self) -> None:
        if self.c_planned_k <= 0.0:
            raise ValueError(f"c_planned_k must be > 0, got {self.c_planned_k}")
        if self.c_unplanned_k <= self.c_planned_k:
            raise ValueError(
                f"c_unplanned_k ({self.c_unplanned_k}) must exceed c_planned_k ({self.c_planned_k})"
            )
        if self.c_waste_per_cycle_k < 0.0:
            raise ValueError(f"c_waste_per_cycle_k must be >= 0, got {self.c_waste_per_cycle_k}")

    @property
    def cost_ratio(self) -> float:
        """Ratio of unplanned AOG failure cost to planned shop-visit cost."""
        return self.c_unplanned_k / self.c_planned_k


def evaluate_threshold_cost(
    errors: ArrayLike,
    t_alert: float,
    params: CostParameters,
) -> dict[str, float]:
    """Compute expected cost per engine ($k) and failure rate at a given alert threshold.

    Parameters
    ----------
    errors:
        1D array of prediction errors ``e_i = RUL_pred_i - RUL_true_i`` (cycles).
        Positive errors are dangerous *late* predictions; negative errors are *early*.
    t_alert:
        Maintenance alert threshold in cycles (``T_alert > 0``).
    params:
        Maintenance cost parameters in ``$k``.
    """
    err = np.asarray(errors, dtype=float).ravel()
    if err.size == 0:
        raise ValueError("errors array must not be empty.")
    if t_alert <= 0.0:
        raise ValueError(f"t_alert must be > 0, got {t_alert}.")

    unplanned_mask = err >= float(t_alert)
    planned_mask = ~unplanned_mask

    # Remaining useful cycles sacrificed when alert fires early (always >= 0 on planned_mask)
    wasted_cycles = np.where(planned_mask, float(t_alert) - err, 0.0)

    planned_cost = float(np.mean(planned_mask) * params.c_planned_k)
    waste_cost = float(np.mean(wasted_cycles) * params.c_waste_per_cycle_k)
    unplanned_cost = float(np.mean(unplanned_mask) * params.c_unplanned_k)
    total_cost = planned_cost + waste_cost + unplanned_cost

    return {
        "t_alert": float(t_alert),
        "total_cost_k": total_cost,
        "planned_cost_k": planned_cost,
        "waste_cost_k": waste_cost,
        "unplanned_cost_k": unplanned_cost,
        "unplanned_rate": float(np.mean(unplanned_mask)),
        "mean_wasted_cycles": float(np.mean(wasted_cycles)),
    }


def sweep_alert_thresholds(
    errors: ArrayLike,
    params: CostParameters,
    thresholds: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Evaluate expected cost per engine across a grid of alert thresholds."""
    grid = list(thresholds) if thresholds is not None else list(range(5, 81))
    rows = [evaluate_threshold_cost(errors, float(t), params) for t in grid]
    return pd.DataFrame(rows)


def find_optimal_threshold(
    errors: ArrayLike,
    params: CostParameters,
    thresholds: Sequence[int] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Return the cost-minimizing threshold summary and the full sweep DataFrame."""
    sweep_df = sweep_alert_thresholds(errors, params, thresholds=thresholds)
    best_idx = int(sweep_df["total_cost_k"].idxmin())
    best_row = {k: float(v) for k, v in sweep_df.iloc[best_idx].to_dict().items()}
    return best_row, sweep_df


def run_cost_optimization(
    cfg: Config,
    *,
    subset: str = "FD001",
    c_planned_k: float = 100.0,
    c_waste_per_cycle_k: float = 1.0,
    cost_ratios: Sequence[float] = (3.0, 5.0, 10.0),
    baseline_ratio: float = 5.0,
    thresholds: Sequence[int] | None = None,
    save_outputs: bool = True,
) -> tuple[dict[str, Any], dict[float, pd.DataFrame]]:
    """Run maintenance cost optimization on FD001 test predictions across cost ratios.

    Uses ``error_capped = rul_pred - rul_true_capped`` from
    ``reports/metrics/test_predictions_<subset>.csv`` so early-life plateau units
    (``RUL > 125``) do not artificially skew near-failure alert economics.
    """
    preds_path = cfg.paths.metrics / f"test_predictions_{subset}.csv"
    if not preds_path.is_file():
        raise FileNotFoundError(
            f"Missing test predictions: {preds_path}. Run --stage evaluate first."
        )
    preds_df = pd.read_csv(preds_path)
    errors = preds_df["error_capped"].to_numpy(dtype=float)

    grid = list(thresholds) if thresholds is not None else list(range(5, 81))
    fixed_t = int(cfg.alert_threshold)

    sweeps: dict[float, pd.DataFrame] = {}
    sensitivity: dict[str, dict[str, Any]] = {}

    for ratio in cost_ratios:
        params = CostParameters(
            c_planned_k=c_planned_k,
            c_unplanned_k=c_planned_k * float(ratio),
            c_waste_per_cycle_k=c_waste_per_cycle_k,
        )
        opt_row, sweep_df = find_optimal_threshold(errors, params, thresholds=grid)
        fixed_row = evaluate_threshold_cost(errors, float(fixed_t), params)
        reactive_cost_k = params.c_unplanned_k

        sweeps[float(ratio)] = sweep_df
        sensitivity[f"{int(ratio)}x"] = {
            "cost_ratio": float(ratio),
            "c_planned_k": c_planned_k,
            "c_unplanned_k": params.c_unplanned_k,
            "c_waste_per_cycle_k": c_waste_per_cycle_k,
            "optimal_t_alert": int(round(opt_row["t_alert"])),
            "optimal_cost_k": round(opt_row["total_cost_k"], 2),
            "optimal_planned_cost_k": round(opt_row["planned_cost_k"], 2),
            "optimal_waste_cost_k": round(opt_row["waste_cost_k"], 2),
            "optimal_unplanned_cost_k": round(opt_row["unplanned_cost_k"], 2),
            "optimal_unplanned_rate_pct": round(100.0 * opt_row["unplanned_rate"], 2),
            "fixed_policy_t_alert": fixed_t,
            "fixed_policy_cost_k": round(fixed_row["total_cost_k"], 2),
            "fixed_policy_unplanned_rate_pct": round(100.0 * fixed_row["unplanned_rate"], 2),
            "reactive_cost_k": round(reactive_cost_k, 2),
            "savings_vs_reactive_k": round(reactive_cost_k - opt_row["total_cost_k"], 2),
            "savings_vs_reactive_pct": round(
                100.0 * (reactive_cost_k - opt_row["total_cost_k"]) / reactive_cost_k, 2
            ),
            "savings_vs_fixed_k": round(fixed_row["total_cost_k"] - opt_row["total_cost_k"], 2),
        }

    base_key = f"{int(baseline_ratio)}x"
    payload: dict[str, Any] = {
        "subset": subset,
        "n_test_engines": int(len(errors)),
        "error_basis": "error_capped (rul_pred - min(rul_true, R_early))",
        "threshold_range": [int(grid[0]), int(grid[-1])],
        "baseline_ratio_key": base_key,
        "baseline": sensitivity[base_key],
        "sensitivity": sensitivity,
    }

    if save_outputs:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        out_path = cfg.paths.metrics / f"cost_optimization_{subset}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(
            "Saved cost optimization (%s baseline %s: T_alert*=%d cyc, $%.1fk/eng vs "
            "$%.1fk reactive, %.1f%% savings) to %s",
            subset,
            base_key,
            payload["baseline"]["optimal_t_alert"],
            payload["baseline"]["optimal_cost_k"],
            payload["baseline"]["reactive_cost_k"],
            payload["baseline"]["savings_vs_reactive_pct"],
            out_path,
        )

    return payload, sweeps


def plot_cost_optimization(
    cost_payload: dict[str, Any],
    sweeps: dict[float, pd.DataFrame],
    cfg: Config,
    *,
    output_path: Path | None = None,
) -> Path:
    """Plot 11: Maintenance cost decomposition & sensitivity across AOG cost ratios."""
    apply_style()
    subset = str(cost_payload["subset"])
    base_info = cost_payload["baseline"]
    base_ratio = float(base_info["cost_ratio"])
    base_df = sweeps[base_ratio]
    fixed_t = int(base_info["fixed_policy_t_alert"])
    opt_t = int(base_info["optimal_t_alert"])
    opt_cost = float(base_info["optimal_cost_k"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))
    fig.subplots_adjust(left=0.07, right=0.925, top=0.80, bottom=0.14, wspace=0.25)

    # Panel A: Baseline (5x) Total Cost & Component Breakdown
    t_vals = base_df["t_alert"].to_numpy()
    ax1.fill_between(
        t_vals,
        0.0,
        base_df["planned_cost_k"],
        color=PALETTE["blue"],
        alpha=0.18,
        label=f"Planned Shop Visit (${base_info['c_planned_k']:.0f}k)",
    )
    ax1.fill_between(
        t_vals,
        base_df["planned_cost_k"],
        base_df["planned_cost_k"] + base_df["waste_cost_k"],
        color=PALETTE["amber"],
        alpha=0.25,
        label=f"Wasted Useful Life (${base_info['c_waste_per_cycle_k']:.0f}k/cyc)",
    )
    ax1.fill_between(
        t_vals,
        base_df["planned_cost_k"] + base_df["waste_cost_k"],
        base_df["total_cost_k"],
        color=PALETTE["vermilion"],
        alpha=0.25,
        label=f"Unplanned AOG Risk (${base_info['c_unplanned_k']:.0f}k)",
    )
    ax1.plot(
        t_vals,
        base_df["total_cost_k"],
        color=PALETTE["navy"],
        lw=2.5,
        label="Total Expected Cost ($k/engine)",
    )
    ax1.axvline(
        fixed_t,
        color=PALETTE["slate"],
        ls="--",
        lw=1.3,
        label=f"Fixed Policy (T={fixed_t}: ${base_info['fixed_policy_cost_k']:.1f}k)",
    )
    ax1.scatter(
        [opt_t],
        [opt_cost],
        marker="*",
        s=165,
        color=PALETTE["teal"],
        edgecolors=PALETTE["navy"],
        linewidths=0.8,
        zorder=7,
        label=(
            f"Optimal T*={opt_t} cyc "
            rf"(\${opt_cost:.1f}k | -{base_info['savings_vs_reactive_pct']:.1f}% vs Reactive)"
        ),
    )
    ax1.set_xlim(float(t_vals[0]), float(t_vals[-1]))
    ax1.set_ylim(0.0, max(float(base_df["total_cost_k"].max()) * 1.15, 240.0))
    ax1.set_xlabel("Alert Threshold T_alert (cycles)")
    ax1.set_ylabel("Expected Maintenance Cost per Engine ($k)")
    ax1.set_title(f"A. Cost Decomposition ({int(base_ratio)}× AOG/Planned Ratio)", fontsize=10.6)
    ax1.legend(loc="upper right", fontsize=7.6)

    # Panel B: Sensitivity across 3x, 5x, 10x cost ratios + AOG failure rate
    ratio_colors = {3.0: PALETTE["teal"], 5.0: PALETTE["blue"], 10.0: PALETTE["vermilion"]}
    for ratio in sorted(sweeps.keys()):
        sdf = sweeps[ratio]
        r_key = f"{int(ratio)}x"
        r_info = cost_payload["sensitivity"][r_key]
        color = ratio_colors.get(ratio, PALETTE["navy"])
        ax2.plot(
            sdf["t_alert"],
            sdf["total_cost_k"],
            color=color,
            lw=2.2,
            label=(
                rf"{r_key} AOG (\${r_info['c_unplanned_k']:.0f}k) → "
                rf"T*={r_info['optimal_t_alert']} cyc (\${r_info['optimal_cost_k']:.1f}k)"
            ),
        )
        ax2.scatter(
            [r_info["optimal_t_alert"]],
            [r_info["optimal_cost_k"]],
            marker="*",
            s=130,
            color=color,
            edgecolors=PALETTE["navy"],
            linewidths=0.7,
            zorder=7,
        )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(
        t_vals,
        base_df["unplanned_rate"] * 100.0,
        color=PALETTE["slate"],
        ls=":",
        lw=1.6,
        alpha=0.85,
        label="Empirical AOG Rate (%)",
    )
    ax2_r.set_ylabel("Empirical In-Service AOG Rate (%)", color=PALETTE["slate"])
    ax2_r.set_ylim(-1.0, max(float(base_df["unplanned_rate"].max()) * 120.0, 25.0))
    ax2_r.tick_params(axis="y", colors=PALETTE["slate"])

    ax2.set_xlim(float(t_vals[0]), float(t_vals[-1]))
    ax2.set_ylim(0.0, max(float(s["total_cost_k"].max()) for s in sweeps.values()) * 1.12)
    ax2.set_xlabel("Alert Threshold T_alert (cycles)")
    ax2.set_ylabel("Expected Maintenance Cost per Engine ($k)")
    ax2.set_title("B. Sensitivity to Unplanned AOG Penalty Ratio (3× / 5× / 10×)", fontsize=10.6)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)

    add_title_and_caption(
        fig,
        f"NASA C-MAPSS {subset}: Maintenance Alert Threshold Cost Optimization",
        subtitle=(
            f"Ridge test error distribution (N={cost_payload['n_test_engines']} engines) · "
            rf"Baseline 5× optimal T* = {opt_t} cyc (\${opt_cost:.1f}k vs "
            rf"\${base_info['reactive_cost_k']:.0f}k reactive)"
        ),
        subset=subset,
    )

    out = output_path or (cfg.paths.plots / "11_maintenance_cost_optimization.png")
    return save_figure(
        fig,
        out,
        dpi=180,
        max_mb=float(cfg.viz.get("png_max_mb", 1.5)),
    )
