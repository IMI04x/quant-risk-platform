"""Unit and API tests for the Quantitative Analytics Platform."""

from __future__ import annotations

import numpy as np
import pytest

from api.app import app
from src.correlation import compute_correlation_matrix, portfolio_diversification_ratio
from src.data_loader import load_market_data
from src.monte_carlo import run_monte_carlo
from src.risk_metrics import compute_risk_report
from src.volatility import fit_garch11, rolling_garch_volatility


@pytest.fixture(scope="module")
def sample_dataset():
    return load_market_data(["SPY", "QQQ", "GLD", "TLT"], period="2y", use_live=False, seed=42)


def test_garch11_stationarity_and_positivity(sample_dataset):
    res = fit_garch11(sample_dataset.returns["SPY"])
    assert res.omega > 0
    assert 0 <= res.alpha < 1
    assert 0 <= res.beta < 1
    assert res.persistence < 1.0
    assert (res.conditional_vol > 0).all()


def test_rolling_garch_outputs_values(sample_dataset):
    rg = rolling_garch_volatility(sample_dataset.returns["SPY"], estimation_window=126, step=21)
    valid = rg.dropna()
    assert len(valid) > 100
    assert (valid > 0).all()


def test_correlation_matrix_properties(sample_dataset):
    corr = compute_correlation_matrix(sample_dataset.returns)
    assert corr.shape == (4, 4)
    np.testing.assert_allclose(np.diag(corr.values), np.ones(4), atol=1e-10)
    np.testing.assert_allclose(corr.values, corr.values.T, atol=1e-10)
    div_ratio = portfolio_diversification_ratio(sample_dataset.returns, np.array([0.25, 0.25, 0.25, 0.25]))
    assert div_ratio >= 1.0


def test_monte_carlo_shape_and_cvar_dominance(sample_dataset):
    w = np.array([0.35, 0.25, 0.20, 0.20])
    mc = run_monte_carlo(sample_dataset.returns, w, initial_capital=100_000.0, horizon_days=10, n_sims=1_000)
    assert mc.portfolio_paths.shape == (1_000, 11)
    assert 0.0 <= mc.prob_loss <= 1.0

    report = compute_risk_report(sample_dataset.returns, w, confidence_level=0.95, horizon_days=10, n_sims=1_000)
    vc = report["var_cvar_pct"]
    assert vc["historical_cvar"] >= vc["historical_var"]
    assert vc["parametric_cvar"] >= vc["parametric_var"]
    assert vc["monte_carlo_cvar"] >= vc["monte_carlo_var"]


def test_flask_api_endpoints():
    client = app.test_client()
    assert client.get("/health").status_code == 200

    payload = {"tickers": ["SPY", "QQQ", "GLD"], "period": "2y", "use_live": False}
    assert client.post("/api/volatility", json=payload).status_code == 200
    assert client.post("/api/correlation", json=payload).status_code == 200
    assert client.post("/api/monte-carlo", json=payload).status_code == 200

    r = client.post("/api/risk-report", json=payload)
    assert r.status_code == 200
    data = r.get_json()
    assert "var_cvar_pct" in data and "performance" in data
