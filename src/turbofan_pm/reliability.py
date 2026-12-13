"""Classical 2-parameter Weibull reliability analysis for run-to-failure turbofan fleets.

All lifetime summaries use **MTTF** (Mean Time To Failure) rather than MTBF because
C-MAPSS run-to-failure trajectories model non-repairable failure-to-retirement events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import special, stats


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
