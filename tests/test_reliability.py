"""Unit tests for Weibull reliability analysis (Phase 3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special, stats

from turbofan_pm.reliability import (
    WeibullFit,
    b_life,
    cdf_F,
    extract_unit_lifetimes,
    fit_weibull,
    hazard_h,
    mttf,
    reliability_R,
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
