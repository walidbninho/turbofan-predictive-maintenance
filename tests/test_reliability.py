"""Unit tests for Weibull reliability analysis (Phase 3)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats

from turbofan_pm.config import DEFAULT_CONFIG_PATH, load_config
from turbofan_pm.reliability import (
    WeibullFit,
    b_life,
    bootstrap_weibull_ci,
    cdf_F,
    compare_complete_vs_censored,
    extract_unit_lifetimes,
    fit_weibull,
    fit_weibull_censored,
    hazard_h,
    ks_goodness_of_fit,
    mttf,
    reliability_R,
    run_reliability_analysis,
    weibull_probability_plot_data,
)


def test_weibull_mle_synthetic_recovery() -> None:
    """SPEC §10: MLE recovers (beta=2.5, eta=200.0) within 5% on n=5000 seeded samples."""
    true_beta = 2.5
    true_eta = 200.0
    rng = np.random.default_rng(42)
    samples = stats.weibull_min.rvs(true_beta, loc=0.0, scale=true_eta, size=5000, random_state=rng)

    fit = fit_weibull(samples)
    assert isinstance(fit, WeibullFit)
    assert fit.n_failures == 5000
    assert fit.n_censored == 0
    assert fit.regime == "wear-out"
    assert abs(fit.beta - true_beta) / true_beta < 0.05
    assert abs(fit.eta - true_eta) / true_eta < 0.05


def test_weibull_functions_identities_and_mttf() -> None:
    """Verify R(t) + F(t) == 1, B-life inversion, hazard monotonicity, and exact MTTF formula."""
    beta, eta = 2.5, 200.0
    t = np.array([0.0, 50.0, 100.0, 200.0, 350.0])

    r_vals = reliability_R(t, beta, eta)
    f_vals = cdf_F(t, beta, eta)
    np.testing.assert_allclose(r_vals + f_vals, 1.0, atol=1e-12)
    assert math.isclose(float(r_vals[0]), 1.0, rel_tol=1e-12)
    assert math.isclose(float(r_vals[3]), math.exp(-1.0), rel_tol=1e-12)

    # B10 and B50 satisfy R(B_p) == 1 - p
    b10 = b_life(0.10, beta, eta)
    b50 = b_life(0.50, beta, eta)
    assert 0.0 < b10 < b50 < eta
    assert math.isclose(float(reliability_R(b10, beta, eta)), 0.90, rel_tol=1e-12)
    assert math.isclose(float(reliability_R(b50, beta, eta)), 0.50, rel_tol=1e-12)

    # MTTF formula matches eta * Gamma(1 + 1/beta) and scipy mean
    expected_mttf = eta * float(special.gamma(1.0 + 1.0 / beta))
    scipy_mean = float(stats.weibull_min.mean(beta, loc=0.0, scale=eta))
    assert math.isclose(mttf(beta, eta), expected_mttf, rel_tol=1e-12)
    assert math.isclose(mttf(beta, eta), scipy_mean, rel_tol=1e-12)
    # Exponential special case (beta=1): MTTF == eta
    assert math.isclose(mttf(1.0, eta), eta, rel_tol=1e-12)

    # Hazard rate regime: increasing for beta > 1, constant for beta == 1, decreasing for beta < 1
    h_wear = hazard_h(t, beta=2.5, eta=eta)
    assert h_wear[0] == 0.0
    assert np.all(np.diff(h_wear) > 0.0)

    h_const = hazard_h(t, beta=1.0, eta=eta)
    np.testing.assert_allclose(h_const, 1.0 / eta, rtol=1e-12)

    h_infant = hazard_h(t[1:], beta=0.7, eta=eta)
    assert np.all(np.diff(h_infant) < 0.0)


def test_weibull_validation_and_lifetime_extraction(synthetic_train) -> None:
    """Validate error guards and per-unit lifetime extraction."""
    lifetimes = extract_unit_lifetimes(synthetic_train)
    assert lifetimes.shape == (5,)
    assert np.all(lifetimes > 0)

    with pytest.raises(ValueError):
        fit_weibull([100.0])
    with pytest.raises(ValueError):
        fit_weibull([-5.0, 100.0, 150.0])
    with pytest.raises(ValueError):
        reliability_R(-1.0, 2.0, 100.0)
    with pytest.raises(ValueError):
        b_life(1.0, 2.0, 100.0)
    with pytest.raises(ValueError):
        mttf(0.0, 100.0)


def test_bootstrap_ci_reproducibility_and_bracketing() -> None:
    """Seeded bootstrap CIs bracket point estimates, repeat identically, and bound R(t)."""
    rng = np.random.default_rng(42)
    samples = stats.weibull_min.rvs(3.5, loc=0.0, scale=220.0, size=100, random_state=rng)
    fit = fit_weibull(samples)

    boot_a = bootstrap_weibull_ci(samples, n_bootstrap=200, ci_level=0.90, random_state=42)
    boot_b = bootstrap_weibull_ci(samples, n_bootstrap=200, ci_level=0.90, random_state=42)

    assert set(boot_a.intervals.keys()) == {"beta", "eta", "B10", "B50", "MTTF"}
    for key in boot_a.intervals:
        assert boot_a.intervals[key] == boot_b.intervals[key]
        lo, hi = boot_a.intervals[key]
        assert lo < hi

    point_estimates = {
        "beta": fit.beta,
        "eta": fit.eta,
        "B10": b_life(0.10, fit.beta, fit.eta),
        "B50": b_life(0.50, fit.beta, fit.eta),
        "MTTF": mttf(fit.beta, fit.eta),
    }
    for key, val in point_estimates.items():
        lo, hi = boot_a.intervals[key]
        assert lo <= val <= hi, f"{key}={val} not in CI [{lo}, {hi}]"

    t_grid = np.linspace(0.0, 350.0, 50)
    r_lo, r_hi = boot_a.survival_band(t_grid)
    assert r_lo.shape == t_grid.shape
    assert np.all((r_lo >= 0.0) & (r_lo <= r_hi) & (r_hi <= 1.0))


def test_bernard_probability_plot_and_ks_goodness_of_fit() -> None:
    """Bernard median ranks lie in (0, 1), probability plot is linear, KS is approximate."""
    rng = np.random.default_rng(42)
    samples = stats.weibull_min.rvs(3.0, loc=0.0, scale=210.0, size=150, random_state=rng)
    fit = fit_weibull(samples)

    pp = weibull_probability_plot_data(samples, fit)
    assert pp.median_ranks.shape == (150,)
    assert np.all((pp.median_ranks > 0.0) & (pp.median_ranks < 1.0))
    assert np.all(np.diff(pp.median_ranks) > 0.0)
    assert np.all(np.diff(pp.t_sorted) >= 0.0)
    assert pp.r_squared > 0.98

    ks = ks_goodness_of_fit(samples, fit)
    assert ks.is_approximate is True
    assert "approximate" in ks.note.lower()
    assert 0.0 <= ks.statistic <= 1.0
    assert 0.05 < ks.p_value <= 1.0


def test_right_censored_weibull_fit_does_not_treat_censored_as_failures() -> None:
    """Right-censored MLE recovers true parameters under non-informative censoring."""
    true_beta = 4.0
    true_eta = 220.0
    rng = np.random.default_rng(42)

    # Independent non-informative right-censoring: observe min(T, C)
    true_lifetimes = stats.weibull_min.rvs(
        true_beta, loc=0.0, scale=true_eta, size=1000, random_state=rng
    )
    censor_limits = rng.uniform(120.0, 280.0, size=1000)
    failed_mask = true_lifetimes <= censor_limits
    uncensored = true_lifetimes[failed_mask]
    censor_times = censor_limits[~failed_mask]

    censored_fit = fit_weibull_censored(uncensored, censor_times)
    naive_wrong_fit = fit_weibull(np.concatenate([uncensored, censor_times]))
    complete_only_fit = fit_weibull(uncensored)

    assert censored_fit.n_failures == int(uncensored.size)
    assert censored_fit.n_censored == int(censor_times.size)
    # Properly right-censored fit recovers true eta & beta well (within 5% / 8%)
    assert abs(censored_fit.eta - true_eta) / true_eta < 0.05
    assert abs(censored_fit.beta - true_beta) / true_beta < 0.08
    # Treating censored units as failures severely underestimates eta and MTTF
    assert censored_fit.eta > naive_wrong_fit.eta + 15.0
    assert mttf(censored_fit.beta, censored_fit.eta) > mttf(
        naive_wrong_fit.beta, naive_wrong_fit.eta
    ) + 15.0

    comp = compare_complete_vs_censored(complete_only_fit, censored_fit)
    assert set(comp["deltas_censored_minus_complete"].keys()) == {
        "beta",
        "eta",
        "B10",
        "B50",
        "MTTF",
    }


def test_run_reliability_analysis_saves_weibull_json_offline(
    synthetic_train, tmp_path: Path
) -> None:
    """run_reliability_analysis writes a complete weibull.json report offline on synthetic data."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    # Truncate synthetic units at 70% of their lifetime to simulate right-censored test units
    max_cycles = synthetic_train.groupby("unit_id")["cycle"].transform("max")
    synthetic_test = synthetic_train[synthetic_train["cycle"] <= (max_cycles * 0.7).astype(int)]

    report = run_reliability_analysis(
        cfg,
        subset="FD001",
        train_df=synthetic_train,
        test_df=synthetic_test,
        save_outputs=True,
    )
    out_file = cfg.paths.metrics / "weibull.json"
    assert out_file.is_file()
    assert report["complete_fit"]["n_failures"] == 5
    assert report["censored_fit"]["n_censored"] == 5
    assert report["goodness_of_fit"]["ks_is_approximate"] is True
    assert "MTTF" in report["complete_fit"]
    assert "MTBF" not in report["complete_fit"]
    assert "simulated" in report["methodological_caveat"].lower()
