"""Historical and GARCH(1,1) volatility estimation via Quasi-Maximum Likelihood."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


TRADING_DAYS = 252


@dataclass(frozen=True)
class GarchResult:
    omega: float
    alpha: float
    beta: float
    persistence: float
    long_run_annual_vol: float
    conditional_vol: pd.Series
    log_likelihood: float


def compute_rolling_volatility(
    returns: pd.Series,
    window: int = 21,
    annualize: bool = True,
) -> pd.Series:
    """Compute rolling realized volatility."""
    vol = returns.rolling(window=window).std(ddof=1)
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS)
    return vol


def _garch11_variance_path(params: np.ndarray, eps: np.ndarray, init_var: float) -> np.ndarray:
    omega, alpha, beta = params
    n = len(eps)
    h = np.empty(n, dtype=float)
    h[0] = init_var
    for t in range(1, n):
        h[t] = omega + alpha * (eps[t - 1] ** 2) + beta * h[t - 1]
    return h


def fit_garch11(returns: pd.Series) -> GarchResult:
    """Fit a stationary GARCH(1,1) model using Gaussian Quasi-Maximum Likelihood.

    Scales returns by 100 during numerical optimization for stability, then rescales
    conditional variance back to raw return units.
    """
    clean = returns.dropna().astype(float)
    if len(clean) < 30:
        raise ValueError("At least 30 return observations are required to fit GARCH(1,1).")

    # Scale to percentage returns for well-conditioned optimization
    r_pct = (clean.values - clean.values.mean()) * 100.0
    sample_var = float(np.var(r_pct, ddof=1))
    if sample_var <= 0:
        raise ValueError("Return series has zero variance.")

    def neg_log_likelihood(params: np.ndarray) -> float:
        omega, alpha, beta = params
        if omega <= 1e-8 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
            return 1e12
        h = _garch11_variance_path(params, r_pct, sample_var)
        if np.any(h <= 1e-12):
            return 1e12
        return 0.5 * float(np.sum(np.log(2.0 * np.pi * h) + (r_pct ** 2) / h))

    x0 = np.array([0.05 * sample_var, 0.08, 0.87])
    bounds = [(1e-6, 10.0 * sample_var), (1e-5, 0.50), (1e-5, 0.995)]
    res = minimize(
        neg_log_likelihood,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "ineq", "fun": lambda p: 0.998 - (p[1] + p[2])},
        options={"maxiter": 300, "ftol": 1e-8},
    )

    if res.success and np.isfinite(res.fun):
        omega_pct, alpha, beta = map(float, res.x)
    else:
        omega_pct, alpha, beta = float(0.05 * sample_var), 0.08, 0.87

    h_pct = _garch11_variance_path(np.array([omega_pct, alpha, beta]), r_pct, sample_var)
    # Rescale back to decimal returns and annualize
    daily_vol = np.sqrt(h_pct) / 100.0
    annual_vol = pd.Series(daily_vol * np.sqrt(TRADING_DAYS), index=clean.index, name="garch_vol")

    omega = omega_pct / 10000.0
    persistence = alpha + beta
    long_run_var = omega / max(1.0 - persistence, 1e-6)
    long_run_annual_vol = float(np.sqrt(long_run_var * TRADING_DAYS))
    ll = -neg_log_likelihood(np.array([omega_pct, alpha, beta]))

    return GarchResult(
        omega=omega,
        alpha=alpha,
        beta=beta,
        persistence=persistence,
        long_run_annual_vol=long_run_annual_vol,
        conditional_vol=annual_vol,
        log_likelihood=ll,
    )


def rolling_garch_volatility(
    returns: pd.Series,
    estimation_window: int = 252,
    step: int = 21,
) -> pd.Series:
    """Estimate out-of-sample rolling GARCH(1,1) 1-step-ahead annualized volatility."""
    clean = returns.dropna().astype(float)
    if len(clean) <= estimation_window:
        return fit_garch11(clean).conditional_vol

    out = pd.Series(index=clean.index, dtype=float, name="rolling_garch_vol")
    last_params: tuple[float, float, float] | None = None

    for end_idx in range(estimation_window, len(clean)):
        if last_params is None or (end_idx - estimation_window) % step == 0:
            window_slice = clean.iloc[end_idx - estimation_window : end_idx]
            fit = fit_garch11(window_slice)
            last_params = (fit.omega, fit.alpha, fit.beta)
            prev_var = (fit.conditional_vol.iloc[-1] / np.sqrt(TRADING_DAYS)) ** 2
        else:
            omega, alpha, beta = last_params
            prev_r = float(clean.iloc[end_idx - 1] - clean.iloc[end_idx - estimation_window : end_idx].mean())
            prev_var = omega + alpha * (prev_r ** 2) + beta * prev_var

        omega, alpha, beta = last_params
        eps_prev = float(clean.iloc[end_idx - 1])
        next_var = omega + alpha * (eps_prev ** 2) + beta * prev_var
        out.iloc[end_idx] = np.sqrt(max(next_var, 1e-12) * TRADING_DAYS)

    return out
