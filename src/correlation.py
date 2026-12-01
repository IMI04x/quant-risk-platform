"""Cross-asset correlation, covariance, and portfolio diversification metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_correlation_matrix(
    returns: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute asset return correlation matrix."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method: {method}")
    return returns.corr(method=method)


def compute_rolling_correlation(
    returns: pd.DataFrame,
    asset_a: str,
    asset_b: str,
    window: int = 63,
) -> pd.Series:
    """Compute rolling pairwise correlation between two assets."""
    return returns[asset_a].rolling(window=window).corr(returns[asset_b])


def portfolio_diversification_ratio(
    returns: pd.DataFrame,
    weights: np.ndarray,
) -> float:
    """Compute Choueifaty-Coignard diversification ratio: (w' sigma) / sqrt(w' Sigma w)."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    cov = returns.cov().values * 252.0
    asset_vols = np.sqrt(np.diag(cov))
    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol <= 0:
        return 1.0
    return float((w @ asset_vols) / port_vol)
