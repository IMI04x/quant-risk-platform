"""Flask REST API exposing volatility, correlation, Monte Carlo, and VaR/CVaR endpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.correlation import compute_correlation_matrix, portfolio_diversification_ratio
from src.data_loader import load_market_data
from src.monte_carlo import run_monte_carlo
from src.risk_metrics import compute_risk_report
from src.volatility import compute_rolling_volatility, fit_garch11, rolling_garch_volatility


app = Flask(__name__)


def _parse_common(payload: dict[str, Any]) -> tuple[list[str], np.ndarray, str, bool]:
    tickers = payload.get("tickers", ["SPY", "QQQ", "GLD", "TLT"])
    if not isinstance(tickers, list) or not tickers:
        raise ValueError("'tickers' must be a non-empty list of symbols.")
    raw_weights = payload.get("weights")
    if raw_weights is None:
        weights = np.ones(len(tickers), dtype=float) / len(tickers)
    else:
        weights = np.asarray(raw_weights, dtype=float)
        if len(weights) != len(tickers) or np.sum(weights) <= 0:
            raise ValueError("'weights' length must match 'tickers' and sum to > 0.")
        weights = weights / np.sum(weights)
    period = str(payload.get("period", "3y"))
    use_live = bool(payload.get("use_live", False))
    return [str(t).upper() for t in tickers], weights, period, use_live


@app.get("/health")
def health() -> tuple[Any, int]:
    return jsonify({"status": "ok", "service": "quant-risk-platform-api"}), 200


@app.post("/api/volatility")
def volatility_endpoint() -> tuple[Any, int]:
    try:
        payload = request.get_json(force=True, silent=True) or {}
        tickers, _, period, use_live = _parse_common(payload)
        target = str(payload.get("target_ticker", tickers[0])).upper()
        window = int(payload.get("window", 21))
        garch_window = int(payload.get("garch_window", 252))

        ds = load_market_data(tickers, period=period, use_live=use_live)
        series = ds.returns[target]
        garch_fit = fit_garch11(series)
        roll_realized = compute_rolling_volatility(series, window=window).dropna()
        roll_garch = rolling_garch_volatility(series, estimation_window=garch_window).dropna()

        return (
            jsonify(
                {
                    "ticker": target,
                    "data_source": ds.source,
                    "garch11_params": {
                        "omega": garch_fit.omega,
                        "alpha": round(garch_fit.alpha, 5),
                        "beta": round(garch_fit.beta, 5),
                        "persistence": round(garch_fit.persistence, 5),
                        "long_run_annual_vol": round(garch_fit.long_run_annual_vol, 5),
                    },
                    "latest_realized_vol": round(float(roll_realized.iloc[-1]), 5),
                    "latest_garch_vol": round(float(roll_garch.iloc[-1]), 5),
                    "series": {
                        "dates": [d.strftime("%Y-%m-%d") for d in roll_garch.index[-60:]],
                        "rolling_garch_vol": [round(float(v), 5) for v in roll_garch.iloc[-60:]],
                    },
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/correlation")
def correlation_endpoint() -> tuple[Any, int]:
    try:
        payload = request.get_json(force=True, silent=True) or {}
        tickers, weights, period, use_live = _parse_common(payload)
        method = str(payload.get("method", "pearson"))

        ds = load_market_data(tickers, period=period, use_live=use_live)
        corr = compute_correlation_matrix(ds.returns, method=method)
        div_ratio = portfolio_diversification_ratio(ds.returns, weights)

        return (
            jsonify(
                {
                    "method": method,
                    "data_source": ds.source,
                    "diversification_ratio": round(div_ratio, 4),
                    "matrix": corr.round(4).to_dict(),
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/monte-carlo")
def monte_carlo_endpoint() -> tuple[Any, int]:
    try:
        payload = request.get_json(force=True, silent=True) or {}
        tickers, weights, period, use_live = _parse_common(payload)
        capital = float(payload.get("initial_capital", 100_000.0))
        horizon = int(payload.get("horizon_days", 21))
        n_sims = int(payload.get("n_sims", 2_000))

        ds = load_market_data(tickers, period=period, use_live=use_live)
        mc = run_monte_carlo(
            ds.returns,
            weights=weights,
            initial_capital=capital,
            horizon_days=horizon,
            n_sims=n_sims,
        )
        return (
            jsonify(
                {
                    "data_source": ds.source,
                    "initial_capital": capital,
                    "horizon_days": horizon,
                    "n_sims": n_sims,
                    "expected_terminal_value": round(mc.expected_terminal_value, 2),
                    "prob_loss": round(mc.prob_loss, 4),
                    "percentiles": {k: [round(float(x), 2) for x in v] for k, v in mc.percentiles.items()},
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/risk-report")
def risk_report_endpoint() -> tuple[Any, int]:
    try:
        payload = request.get_json(force=True, silent=True) or {}
        tickers, weights, period, use_live = _parse_common(payload)
        confidence = float(payload.get("confidence_level", 0.95))
        horizon = int(payload.get("horizon_days", 10))
        capital = float(payload.get("initial_capital", 100_000.0))
        n_sims = int(payload.get("n_sims", 2_000))

        ds = load_market_data(tickers, period=period, use_live=use_live)
        report = compute_risk_report(
            ds.returns,
            weights=weights,
            confidence_level=confidence,
            horizon_days=horizon,
            initial_capital=capital,
            n_sims=n_sims,
        )
        report["data_source"] = ds.source
        return jsonify(report), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
