"""Unit tests for maintenance cost optimization model (Stretch S4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from turbofan_pm.config import Config
from turbofan_pm.cost_model import (
    CostParameters,
    evaluate_threshold_cost,
    find_optimal_threshold,
    plot_cost_optimization,
    sweep_alert_thresholds,
)


def test_monotonic_tradeoffs_as_threshold_increases() -> None:
    """Higher T_alert strictly reduces/maintains AOG rate while increasing wasted-life cost."""
    rng = np.random.default_rng(42)
    errors = rng.normal(loc=0.0, scale=12.0, size=500)
    params = CostParameters(c_planned_k=100.0, c_unplanned_k=500.0, c_waste_per_cycle_k=1.0)

    df = sweep_alert_thresholds(errors, params, thresholds=range(5, 61, 5))
    # Unplanned AOG rate is monotonically non-increasing with T_alert
    assert np.all(np.diff(df["unplanned_rate"].to_numpy()) <= 1e-12)
    # Wasted useful-life cost is monotonically non-decreasing with T_alert
    assert np.all(np.diff(df["waste_cost_k"].to_numpy()) >= -1e-12)
    # Total cost equals exact sum of its three components
    recomputed = df["planned_cost_k"] + df["waste_cost_k"] + df["unplanned_cost_k"]
    assert np.allclose(df["total_cost_k"], recomputed, atol=1e-9)


def test_higher_aog_penalty_shifts_optimal_threshold_upward() -> None:
    """Increasing AOG-to-planned cost ratio shifts T_alert* to be >= lower ratio's T_alert*."""
    rng = np.random.default_rng(42)
    errors = rng.normal(loc=0.0, scale=14.0, size=1000)

    opt_3x, _ = find_optimal_threshold(
        errors, CostParameters(100.0, 300.0, 1.0), thresholds=range(5, 70)
    )
    opt_10x, _ = find_optimal_threshold(
        errors, CostParameters(100.0, 1000.0, 1.0), thresholds=range(5, 70)
    )
    assert opt_10x["t_alert"] >= opt_3x["t_alert"]
    # Optimal predictive maintenance must beat purely reactive maintenance
    assert opt_3x["total_cost_k"] < 300.0
    assert opt_10x["total_cost_k"] < 1000.0


def test_cost_parameters_validation() -> None:
    """Invalid cost parameters raise ValueError."""
    with pytest.raises(ValueError):
        CostParameters(c_planned_k=100.0, c_unplanned_k=80.0, c_waste_per_cycle_k=1.0)
    with pytest.raises(ValueError):
        evaluate_threshold_cost([0.0, 5.0], t_alert=0.0, params=CostParameters())


def test_plot_cost_optimization_creates_valid_png(cfg: Config, tmp_path: Path) -> None:
    """Plot 11 renders a valid non-empty PNG offline on synthetic errors."""
    rng = np.random.default_rng(42)
    errors = rng.normal(loc=0.0, scale=12.0, size=100)
    sweeps = {}
    sensitivity = {}
    for ratio in (3.0, 5.0, 10.0):
        params = CostParameters(100.0, 100.0 * ratio, 1.0)
        opt, df = find_optimal_threshold(errors, params, thresholds=range(5, 61))
        fixed = evaluate_threshold_cost(errors, 30.0, params)
        sweeps[ratio] = df
        sensitivity[f"{int(ratio)}x"] = {
            "cost_ratio": ratio,
            "c_planned_k": 100.0,
            "c_unplanned_k": 100.0 * ratio,
            "c_waste_per_cycle_k": 1.0,
            "optimal_t_alert": int(opt["t_alert"]),
            "optimal_cost_k": opt["total_cost_k"],
            "fixed_policy_t_alert": 30,
            "fixed_policy_cost_k": fixed["total_cost_k"],
            "reactive_cost_k": 100.0 * ratio,
            "savings_vs_reactive_pct": 100.0 * (1.0 - opt["total_cost_k"] / (100.0 * ratio)),
        }
    payload = {
        "subset": "FD001",
        "n_test_engines": 100,
        "baseline": sensitivity["5x"],
        "sensitivity": sensitivity,
    }
    out = plot_cost_optimization(payload, sweeps, cfg, output_path=tmp_path / "p11.png")
    assert out.is_file()
    assert out.stat().st_size > 10_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
