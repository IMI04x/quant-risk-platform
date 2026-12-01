"""Correlated multi-asset Geometric Brownian Motion Monte Carlo simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MonteCarloResult:
    portfolio_paths: np.ndarray  # shape: (n_sims, horizon_days + 1)
    terminal_returns: np.ndarray  # shape: (n_sims,)
    percentiles: dict[str, np.ndarray]
    expected_terminal_value: float
    prob_loss: float


def run_monte_carlo(
    returns: pd.DataFrame,
    weights: np.ndarray,
    initial_capital: float = 100_000.0,
    horizon_days: int = 21,
    n_sims: int = 2_000,
    seed: int = 42,
) -> MonteCarloResult:
    """Simulate correlated portfolio value paths using Cholesky-decomposed daily GBM."""
    if horizon_days < 1 or n_sims < 100:
        raise ValueError("horizon_days must be >= 1 and n_sims must be >= 100.")

    w = np.asarray(weights, dtype=float)
    if len(w) != returns.shape[1]:
        raise ValueError("Weights length must match number of assets.")
    w = w / np.sum(w)

    mu = returns.mean().values  # daily log-return drift
    cov = returns.cov().values
    # Regularize covariance slightly for numerical stability
    cov = cov + np.eye(len(w)) * 1e-10
    chol = np.linalg.cholesky(cov)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, horizon_days, len(w)))
    correlated_shocks = z @ chol.T
    sim_log_returns = mu[None, None, :] + correlated_shocks
    sim_simple_returns = np.expm1(sim_log_returns)

    # Daily portfolio return assuming daily rebalancing to target weights
    port_daily_returns = np.tensordot(sim_simple_returns, w, axes=([2], [0]))
    growth_factors = np.cumprod(1.0 + port_daily_returns, axis=1)

    paths = np.empty((n_sims, horizon_days + 1), dtype=float)
    paths[:, 0] = initial_capital
    paths[:, 1:] = initial_capital * growth_factors

    terminal_values = paths[:, -1]
    terminal_returns = (terminal_values / initial_capital) - 1.0

    pct_map = {
        "p05": np.percentile(paths, 5, axis=0),
        "p25": np.percentile(paths, 25, axis=0),
        "p50": np.percentile(paths, 50, axis=0),
        "p75": np.percentile(paths, 75, axis=0),
        "p95": np.percentile(paths, 95, axis=0),
    }

    return MonteCarloResult(
        portfolio_paths=paths,
        terminal_returns=terminal_returns,
        percentiles=pct_map,
        expected_terminal_value=float(np.mean(terminal_values)),
        prob_loss=float(np.mean(terminal_returns < 0.0)),
    )
