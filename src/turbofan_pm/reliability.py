"""Classical 2-parameter Weibull reliability analysis for run-to-failure turbofan fleets.

All lifetime summaries use **MTTF** (Mean Time To Failure) rather than MTBF because
C-MAPSS run-to-failure trajectories model non-repairable failure-to-retirement events.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats

from turbofan_pm.config import Config
from turbofan_pm.data_loader import load_subset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WeibullFit:
    """Parameters and sample summary of a 2-parameter Weibull MLE fit (``loc = 0``)."""

    beta: float
    eta: float
    n_failures: int
    n_censored: int = 0

    @property
    def regime(self) -> str:
        """Failure-rate regime implied by the Weibull shape parameter ``beta``."""
        if self.beta > 1.05:
            return "wear-out"
        if self.beta < 0.95:
            return "infant-mortality"
        return "constant-hazard"


def _validate_weibull_params(beta: float, eta: float) -> None:
    if not (np.isfinite(beta) and beta > 0.0):
        raise ValueError(f"Weibull shape beta must be finite and > 0, got {beta}.")
    if not (np.isfinite(eta) and eta > 0.0):
        raise ValueError(f"Weibull scale eta must be finite and > 0, got {eta}.")


def _validate_positive_times(values: ArrayLike, name: str = "ttf") -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"All values in {name} must be finite and strictly positive.")
    return arr


def extract_unit_lifetimes(df: pd.DataFrame) -> NDArray[np.float64]:
    """Return each unit's maximum observed cycle (lifetime or censoring time)."""
    if "unit_id" not in df.columns or "cycle" not in df.columns:
        raise ValueError("DataFrame must contain 'unit_id' and 'cycle' columns.")
    lifetimes = df.groupby("unit_id", sort=True)["cycle"].max().to_numpy(dtype=float)
    return _validate_positive_times(lifetimes, name="unit lifetimes")


def fit_weibull(ttf: ArrayLike) -> WeibullFit:
    """Fit a 2-parameter Weibull distribution (``floc=0``) by MLE to complete failure times."""
    arr = _validate_positive_times(ttf, name="ttf")
    if arr.size < 2:
        raise ValueError(f"At least 2 failure times are required to fit Weibull, got {arr.size}.")
    beta, _, eta = stats.weibull_min.fit(arr, floc=0.0)
    return WeibullFit(beta=float(beta), eta=float(eta), n_failures=int(arr.size), n_censored=0)


def reliability_R(t: ArrayLike, beta: float, eta: float) -> NDArray[np.float64]:
    """Weibull survival / reliability function ``R(t) = exp(-(t / eta) ** beta)``."""
    _validate_weibull_params(beta, eta)
    t_arr = np.asarray(t, dtype=float)
    if np.any(t_arr < 0.0):
        raise ValueError("Time values t must be >= 0.")
    return np.exp(-np.power(t_arr / eta, beta))


def cdf_F(t: ArrayLike, beta: float, eta: float) -> NDArray[np.float64]:
    """Weibull cumulative failure probability ``F(t) = 1 - R(t)``."""
    return 1.0 - reliability_R(t, beta, eta)


def hazard_h(t: ArrayLike, beta: float, eta: float) -> NDArray[np.float64]:
    """Weibull instantaneous hazard rate ``h(t) = (beta / eta) * (t / eta) ** (beta - 1)``."""
    _validate_weibull_params(beta, eta)
    t_arr = np.asarray(t, dtype=float)
    if np.any(t_arr < 0.0):
        raise ValueError("Time values t must be >= 0.")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = t_arr / eta
        h = (beta / eta) * np.power(ratio, beta - 1.0)

    if np.any(t_arr == 0.0):
        zero_val = 0.0 if beta > 1.0 else (1.0 / eta if math.isclose(beta, 1.0) else np.inf)
        h = np.where(t_arr == 0.0, zero_val, h)
    return np.asarray(h, dtype=float)


def b_life(p: float, beta: float, eta: float) -> float:
    """Return B-life quantile ``B_p = eta * (-ln(1 - p)) ** (1 / beta)`` (e.g. B10 at p=0.10)."""
    _validate_weibull_params(beta, eta)
    if not (0.0 < p < 1.0):
        raise ValueError(f"Failure probability p must be in (0, 1), got {p}.")
    return float(eta * ((-math.log(1.0 - p)) ** (1.0 / beta)))


def mttf(beta: float, eta: float) -> float:
    """Mean Time To Failure ``MTTF = eta * Gamma(1 + 1 / beta)`` (non-repairable asset)."""
    _validate_weibull_params(beta, eta)
    return float(eta * special.gamma(1.0 + 1.0 / beta))


@dataclass(frozen=True)
class WeibullBootstrapResult:
    """Seeded non-parametric percentile bootstrap results for a 2-parameter Weibull fit."""

    ci_level: float
    n_bootstrap: int
    random_state: int
    intervals: dict[str, tuple[float, float]]
    beta_samples: NDArray[np.float64]
    eta_samples: NDArray[np.float64]

    def survival_band(
        self, t_grid: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute pointwise ``ci_level`` percentile confidence band for ``R(t)`` on ``t_grid``."""
        t_arr = np.asarray(t_grid, dtype=float)
        if np.any(t_arr < 0.0):
            raise ValueError("Time grid values must be >= 0.")
        alpha = 1.0 - self.ci_level
        # Shape: (n_bootstrap, len(t_arr))
        r_matrix = np.exp(
            -np.power(t_arr[None, :] / self.eta_samples[:, None], self.beta_samples[:, None])
        )
        q_bounds = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
        low, high = np.percentile(r_matrix, q_bounds, axis=0)
        return np.asarray(low, dtype=float), np.asarray(high, dtype=float)


@dataclass(frozen=True)
class KSTestResult:
    """Approximate Kolmogorov-Smirnov goodness-of-fit result for a fitted Weibull model."""

    statistic: float
    p_value: float
    is_approximate: bool = True
    note: str = (
        "Approximate KS p-value: Weibull parameters (beta, eta) were estimated from the same "
        "sample, so the standard KS null distribution is conservative."
    )


@dataclass(frozen=True)
class ProbabilityPlotData:
    """Weibull probability plot coordinates using Bernard's median ranks approximation."""

    t_sorted: NDArray[np.float64]
    median_ranks: NDArray[np.float64]
    x_ln_t: NDArray[np.float64]
    y_weibull: NDArray[np.float64]
    y_fitted: NDArray[np.float64]
    r_squared: float
    beta: float
    eta: float


def bootstrap_weibull_ci(
    ttf: ArrayLike,
    *,
    n_bootstrap: int = 1000,
    ci_level: float = 0.90,
    random_state: int = 42,
) -> WeibullBootstrapResult:
    """Estimate percentile confidence intervals for beta, eta, B10, B50, and MTTF via bootstrap."""
    arr = _validate_positive_times(ttf, name="ttf")
    if arr.size < 2:
        raise ValueError("At least 2 failure times are required for bootstrap CI.")
    if n_bootstrap < 10:
        raise ValueError(f"n_bootstrap must be >= 10, got {n_bootstrap}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}.")

    rng = np.random.default_rng(random_state)
    n = arr.size
    betas = np.empty(n_bootstrap, dtype=float)
    etas = np.empty(n_bootstrap, dtype=float)
    b10s = np.empty(n_bootstrap, dtype=float)
    b50s = np.empty(n_bootstrap, dtype=float)
    mttfs = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        # Guard against degenerate all-identical resample
        if np.all(sample == sample[0]):
            sample = arr
        b_i, _, e_i = stats.weibull_min.fit(sample, floc=0.0)
        betas[i] = b_i
        etas[i] = e_i
        b10s[i] = b_life(0.10, b_i, e_i)
        b50s[i] = b_life(0.50, b_i, e_i)
        mttfs[i] = mttf(b_i, e_i)

    alpha = 1.0 - ci_level
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    def _ci(vals: NDArray[np.float64]) -> tuple[float, float]:
        lo, hi = np.percentile(vals, [q_low, q_high])
        return (float(lo), float(hi))

    intervals = {
        "beta": _ci(betas),
        "eta": _ci(etas),
        "B10": _ci(b10s),
        "B50": _ci(b50s),
        "MTTF": _ci(mttfs),
    }
    return WeibullBootstrapResult(
        ci_level=float(ci_level),
        n_bootstrap=int(n_bootstrap),
        random_state=int(random_state),
        intervals=intervals,
        beta_samples=betas,
        eta_samples=etas,
    )


def ks_goodness_of_fit(ttf: ArrayLike, fit: WeibullFit) -> KSTestResult:
    """Run an approximate one-sample KS test against the fitted 2-parameter Weibull model."""
    arr = _validate_positive_times(ttf, name="ttf")
    _validate_weibull_params(fit.beta, fit.eta)
    res: Any = stats.kstest(arr, "weibull_min", args=(fit.beta, 0.0, fit.eta))
    return KSTestResult(
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        is_approximate=True,
    )


def weibull_probability_plot_data(
    ttf: ArrayLike,
    fit: WeibullFit | None = None,
) -> ProbabilityPlotData:
    """Compute Weibull probability plot coordinates using Bernard's median ranks.

    Uses ``F_i = (i - 0.3) / (n + 0.4)``, ``x_i = ln(t_i)``, ``y_i = ln(-ln(1 - F_i))``,
    and the MLE straight line ``y = beta * (x - ln(eta))`` with linearity score ``R^2``.
    """
    arr = _validate_positive_times(ttf, name="ttf")
    model = fit if fit is not None else fit_weibull(arr)
    _validate_weibull_params(model.beta, model.eta)

    t_sorted = np.sort(arr)
    n = t_sorted.size
    ranks = np.arange(1, n + 1, dtype=float)
    median_ranks = (ranks - 0.3) / (n + 0.4)
    x_ln_t = np.log(t_sorted)
    y_weibull = np.log(-np.log(1.0 - median_ranks))
    y_fitted = model.beta * (x_ln_t - math.log(model.eta))

    ss_res = float(np.sum((y_weibull - y_fitted) ** 2))
    ss_tot = float(np.sum((y_weibull - np.mean(y_weibull)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    return ProbabilityPlotData(
        t_sorted=t_sorted,
        median_ranks=median_ranks,
        x_ln_t=x_ln_t,
        y_weibull=y_weibull,
        y_fitted=y_fitted,
        r_squared=float(r_squared),
        beta=model.beta,
        eta=model.eta,
    )


def fit_weibull_censored(
    uncensored_ttf: ArrayLike,
    right_censored_times: ArrayLike,
) -> WeibullFit:
    """Fit a 2-parameter Weibull MLE (``floc=0``) combining failures and right-censored units.

    Test units in C-MAPSS are still running at their last observed cycle; they enter the
    likelihood exclusively via their survival probability ``R(t_i)`` using
    ``scipy.stats.CensoredData`` and are never treated as failures.
    """
    unc = _validate_positive_times(uncensored_ttf, name="uncensored_ttf")
    rc = _validate_positive_times(right_censored_times, name="right_censored_times")
    if unc.size < 2:
        raise ValueError(f"At least 2 uncensored failures are required, got {unc.size}.")
    censored = stats.CensoredData(uncensored=unc, right=rc)
    beta, _, eta = stats.weibull_min.fit(censored, floc=0.0)
    return WeibullFit(
        beta=float(beta),
        eta=float(eta),
        n_failures=int(unc.size),
        n_censored=int(rc.size),
    )


def summarize_weibull_fit(fit: WeibullFit) -> dict[str, Any]:
    """Compute core reliability metrics (beta, eta, B10, B50, MTTF, regime) for a WeibullFit."""
    return {
        "beta": round(fit.beta, 4),
        "eta": round(fit.eta, 4),
        "B10": round(b_life(0.10, fit.beta, fit.eta), 4),
        "B50": round(b_life(0.50, fit.beta, fit.eta), 4),
        "MTTF": round(mttf(fit.beta, fit.eta), 4),
        "n_failures": fit.n_failures,
        "n_censored": fit.n_censored,
        "regime": fit.regime,
    }


def compare_complete_vs_censored(
    complete_fit: WeibullFit,
    censored_fit: WeibullFit,
) -> dict[str, Any]:
    """Compare complete-data MLE against combined complete + right-censored MLE."""
    comp = summarize_weibull_fit(complete_fit)
    cens = summarize_weibull_fit(censored_fit)
    deltas: dict[str, dict[str, float]] = {}
    for key in ("beta", "eta", "B10", "B50", "MTTF"):
        diff = float(cens[key]) - float(comp[key])
        pct = 100.0 * diff / float(comp[key]) if comp[key] != 0 else 0.0
        deltas[key] = {
            "delta": round(diff, 4),
            "pct_change": round(pct, 2),
        }
    return {
        "complete": comp,
        "censored": cens,
        "deltas_censored_minus_complete": deltas,
    }


def run_reliability_analysis(
    cfg: Config,
    subset: str = "FD001",
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete + right-censored Weibull analysis for ``subset`` and save ``weibull.json``."""
    if train_df is None or test_df is None:
        loaded_train, loaded_test, _ = load_subset(subset, cfg)
        train_df = loaded_train if train_df is None else train_df
        test_df = loaded_test if test_df is None else test_df

    train_ttf = extract_unit_lifetimes(train_df)
    test_censor = extract_unit_lifetimes(test_df)

    n_bootstrap = int(cfg.reliability.get("n_bootstrap", 1000))
    ci_level = float(cfg.reliability.get("ci_level", 0.90))

    complete_fit = fit_weibull(train_ttf)
    boot = bootstrap_weibull_ci(
        train_ttf,
        n_bootstrap=n_bootstrap,
        ci_level=ci_level,
        random_state=cfg.random_state,
    )
    ks = ks_goodness_of_fit(train_ttf, complete_fit)
    prob_plot = weibull_probability_plot_data(train_ttf, complete_fit)
    censored_fit = fit_weibull_censored(train_ttf, test_censor)
    comparison = compare_complete_vs_censored(complete_fit, censored_fit)

    complete_summary = summarize_weibull_fit(complete_fit)
    complete_summary.update(
        {
            "sample_mean_cycles": round(float(np.mean(train_ttf)), 4),
            "sample_min_cycles": int(np.min(train_ttf)),
            "sample_max_cycles": int(np.max(train_ttf)),
        }
    )

    beta = complete_fit.beta
    if beta > 1.0:
        interpretation = (
            f"Shape beta = {beta:.2f} > 1 indicates a pronounced wear-out failure regime "
            "(monotonically increasing hazard rate h(t) with operating cycles), justifying "
            "condition-based / predictive maintenance over purely random-failure policies."
        )
    else:
        interpretation = (
            f"Shape beta = {beta:.2f} <= 1 does not indicate wear-out (constant or decreasing "
            "hazard rate)."
        )

    report: dict[str, Any] = {
        "subset": subset,
        "model": "2-parameter Weibull MLE (floc=0)",
        "lifetime_metric": "MTTF (non-repairable run-to-failure; not MTBF)",
        "complete_fit": complete_summary,
        "bootstrap_ci": {
            "ci_level": ci_level,
            "n_bootstrap": n_bootstrap,
            "random_state": cfg.random_state,
            "intervals": {
                k: [round(lo, 4), round(hi, 4)] for k, (lo, hi) in boot.intervals.items()
            },
        },
        "goodness_of_fit": {
            "ks_statistic": round(ks.statistic, 4),
            "ks_p_value": round(ks.p_value, 4),
            "ks_is_approximate": ks.is_approximate,
            "ks_note": ks.note,
            "probability_plot_r2": round(prob_plot.r_squared, 4),
        },
        "censored_fit": summarize_weibull_fit(censored_fit),
        "comparison_censored_vs_complete": comparison["deltas_censored_minus_complete"],
        "interpretation": interpretation,
        "methodological_caveat": (
            "NASA C-MAPSS lifetimes are simulated by a thermodynamic engine model with randomized "
            "initial wear and fault propagation; results illustrate classical Weibull reliability "
            "methodology rather than certified in-service airline fleet statistics."
        ),
    }

    if save_outputs:
        out_path: Path = cfg.paths.metrics / "weibull.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        logger.info(
            "Saved %s (beta=%.2f, eta=%.1f, B10=%.1f, B50=%.1f, MTTF=%.1f cyc)",
            out_path,
            complete_fit.beta,
            complete_fit.eta,
            complete_summary["B10"],
            complete_summary["B50"],
            complete_summary["MTTF"],
        )

    return report
