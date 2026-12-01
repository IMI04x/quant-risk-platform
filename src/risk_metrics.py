"""Portfolio risk reporting: Historical, Parametric, Cornish-Fisher, and Monte Carlo VaR/CVaR."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from .correlation import portfolio_diversification_ratio
from .monte_carlo import run_monte_carlo


TRADING_DAYS = 252


def _historical_var_cvar(port_returns: np.ndarray, alpha: float) -> tuple[float, float]:
    cutoff = float(np.percentile(port_returns, (1.0 - alpha) * 100.0))
    tail = port_returns[port_returns <= cutoff]
    cvar = float(np.mean(tail)) if len(tail) > 0 else cutoff
    return max(-cutoff, 0.0), max(-cvar, 0.0)


def _parametric_var_cvar(mu: float, sigma: float, alpha: float) -> tuple[float, float]:
    z = float(norm.ppf(1.0 - alpha))
    var = -(mu + z * sigma)
    cvar = -(mu - sigma * float(norm.pdf(z)) / (1.0 - alpha))
    return max(var, 0.0), max(cvar, 0.0)


def _cornish_fisher_var(port_returns: np.ndarray, alpha: float) -> float:
    mu = float(np.mean(port_returns))
    sigma = float(np.std(port_returns, ddof=1))
    s = float(skew(port_returns))
    k = float(kurtosis(port_returns))  # excess kurtosis
    z = float(norm.ppf(1.0 - alpha))
    z_cf = (
        z
        + (z ** 2 - 1.0) * s / 6.0
        + (z ** 3 - 3.0 * z) * k / 24.0
        - (2.0 * z ** 3 - 5.0 * z) * (s ** 2) / 36.0
    )
    return max(-(mu + z_cf * sigma), 0.0)


def compute_risk_report(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence_level: float = 0.95,
    horizon_days: int = 10,
    initial_capital: float = 100_000.0,
    n_sims: int = 2_000,
    risk_free_rate: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute comprehensive portfolio performance and multi-method VaR/CVaR risk report."""
    if not (0.5 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0.5 and 1.0.")

    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    port_daily = (returns.values @ w).astype(float)

    mu_d = float(np.mean(port_daily))
    sigma_d = float(np.std(port_daily, ddof=1))
    ann_return = mu_d * TRADING_DAYS
    ann_vol = sigma_d * np.sqrt(TRADING_DAYS)

    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0
    downside = port_daily[port_daily < 0.0]
    downside_vol = float(np.std(downside, ddof=1) * np.sqrt(TRADING_DAYS)) if len(downside) > 1 else ann_vol
    sortino = (ann_return - risk_free_rate) / downside_vol if downside_vol > 0 else 0.0

    cum_curve = np.exp(np.cumsum(port_daily))
    running_peak = np.maximum.accumulate(cum_curve)
    drawdowns = (cum_curve / running_peak) - 1.0
    max_drawdown = float(np.min(drawdowns))

    # 1-day VaR / CVaR scaled to horizon via sqrt(T) for analytical/historical comparisons
    hist_var_1d, hist_cvar_1d = _historical_var_cvar(port_daily, confidence_level)
    param_var_1d, param_cvar_1d = _parametric_var_cvar(mu_d, sigma_d, confidence_level)
    cf_var_1d = _cornish_fisher_var(port_daily, confidence_level)

    scale = float(np.sqrt(horizon_days))
    mc = run_monte_carlo(
        returns=returns,
        weights=w,
        initial_capital=initial_capital,
        horizon_days=horizon_days,
        n_sims=n_sims,
        seed=seed,
    )
    mc_var, mc_cvar = _historical_var_cvar(mc.terminal_returns, confidence_level)

    return {
        "parameters": {
            "tickers": list(returns.columns),
            "weights": [round(float(x), 4) for x in w],
            "confidence_level": confidence_level,
            "horizon_days": horizon_days,
            "initial_capital": initial_capital,
            "n_sims": n_sims,
        },
        "performance": {
            "annualized_return": round(ann_return, 6),
            "annualized_volatility": round(ann_vol, 6),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "max_drawdown": round(max_drawdown, 6),
            "diversification_ratio": round(portfolio_diversification_ratio(returns, w), 4),
        },
        "var_cvar_pct": {
            "historical_var": round(hist_var_1d * scale, 6),
            "historical_cvar": round(hist_cvar_1d * scale, 6),
            "parametric_var": round(param_var_1d * scale, 6),
            "parametric_cvar": round(param_cvar_1d * scale, 6),
            "cornish_fisher_var": round(cf_var_1d * scale, 6),
            "monte_carlo_var": round(mc_var, 6),
            "monte_carlo_cvar": round(mc_cvar, 6),
        },
        "var_cvar_currency": {
            "historical_var": round(hist_var_1d * scale * initial_capital, 2),
            "historical_cvar": round(hist_cvar_1d * scale * initial_capital, 2),
            "parametric_var": round(param_var_1d * scale * initial_capital, 2),
            "parametric_cvar": round(param_cvar_1d * scale * initial_capital, 2),
            "monte_carlo_var": round(mc_var * initial_capital, 2),
            "monte_carlo_cvar": round(mc_cvar * initial_capital, 2),
        },
        "monte_carlo_summary": {
            "expected_terminal_value": round(mc.expected_terminal_value, 2),
            "prob_loss": round(mc.prob_loss, 4),
        },
    }
