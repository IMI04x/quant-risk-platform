"""Market data loading utilities with live Yahoo Finance support and deterministic offline fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


DEFAULT_ASSETS: dict[str, dict[str, float]] = {
    "SPY": {"drift": 0.09, "vol": 0.17, "s0": 450.0},
    "QQQ": {"drift": 0.13, "vol": 0.23, "s0": 380.0},
    "GLD": {"drift": 0.06, "vol": 0.14, "s0": 190.0},
    "TLT": {"drift": 0.03, "vol": 0.15, "s0": 95.0},
    "USO": {"drift": 0.04, "vol": 0.32, "s0": 75.0},
}


@dataclass(frozen=True)
class MarketDataset:
    prices: pd.DataFrame
    returns: pd.DataFrame
    source: str


def _generate_correlated_market_data(
    tickers: Sequence[str],
    periods: int = 756,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic correlated multi-asset daily prices with GARCH-like volatility clustering."""
    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)

    # Construct a positive-definite correlation matrix with realistic cross-asset structure
    base_corr = np.full((n_assets, n_assets), 0.35)
    np.fill_diagonal(base_corr, 1.0)
    for i, t_i in enumerate(tickers):
        for j, t_j in enumerate(tickers):
            if i == j:
                continue
            pair = {t_i.upper(), t_j.upper()}
            if pair == {"SPY", "QQQ"}:
                base_corr[i, j] = 0.88
            elif "TLT" in pair and ({"SPY", "QQQ"} & pair):
                base_corr[i, j] = -0.22
            elif "GLD" in pair:
                base_corr[i, j] = 0.12

    # Ensure positive definiteness
    eigvals, eigvecs = np.linalg.eigh(base_corr)
    eigvals = np.clip(eigvals, 1e-4, None)
    corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    chol = np.linalg.cholesky(corr)

    z = rng.standard_normal((periods, n_assets)) @ chol.T
    dt = 1.0 / 252.0
    prices = np.zeros((periods, n_assets))

    for idx, ticker in enumerate(tickers):
        spec = DEFAULT_ASSETS.get(
            ticker.upper(),
            {"drift": 0.07, "vol": 0.20, "s0": 100.0},
        )
        mu = spec["drift"] * dt
        base_var = (spec["vol"] ** 2) * dt
        omega = 0.06 * base_var
        alpha = 0.09
        beta = 0.85

        h = np.empty(periods)
        r = np.empty(periods)
        h[0] = base_var
        r[0] = mu + np.sqrt(h[0]) * z[0, idx]
        for t in range(1, periods):
            h[t] = omega + alpha * (r[t - 1] - mu) ** 2 + beta * h[t - 1]
            r[t] = mu + np.sqrt(h[t]) * z[t, idx]

        prices[:, idx] = spec["s0"] * np.exp(np.cumsum(r))

    return pd.DataFrame(prices, index=dates, columns=[t.upper() for t in tickers])


def load_market_data(
    tickers: Sequence[str],
    period: str = "3y",
    use_live: bool = False,
    seed: int = 42,
) -> MarketDataset:
    """Load daily adjusted close prices and log returns.

    Uses Yahoo Finance when `use_live=True` and `yfinance` is installed;
    otherwise falls back to a calibrated correlated GARCH(1,1) multi-asset dataset.
    """
    clean_tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not clean_tickers:
        raise ValueError("At least one ticker symbol is required.")

    if use_live:
        try:
            import yfinance as yf  # type: ignore

            raw = yf.download(
                clean_tickers,
                period=period,
                auto_adjust=True,
                progress=False,
            )
            if not raw.empty:
                close = raw["Close"] if "Close" in raw else raw
                if isinstance(close, pd.Series):
                    close = close.to_frame(name=clean_tickers[0])
                close = close.dropna(how="any")
                if len(close) >= 60:
                    returns = np.log(close / close.shift(1)).dropna()
                    return MarketDataset(prices=close, returns=returns, source="yfinance")
        except Exception:
            pass

    period_map = {"1y": 252, "2y": 504, "3y": 756, "5y": 1260}
    n_days = period_map.get(period, 756)
    prices = _generate_correlated_market_data(clean_tickers, periods=n_days, seed=seed)
    returns = np.log(prices / prices.shift(1)).dropna()
    return MarketDataset(prices=prices, returns=returns, source="synthetic_calibrated")
