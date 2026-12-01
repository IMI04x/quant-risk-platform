# Quantitative Analytics Platform

A modular Python quantitative risk and volatility analytics platform combining a **Flask REST API** with an interactive **Streamlit dashboard**. Built for portfolio volatility modeling (rolling GARCH(1,1)), cross-asset correlation analysis, correlated Monte Carlo simulation, and multi-method **VaR / CVaR** risk reporting.

---

## Overview

Financial risk evaluation requires more than static variance calculations: volatility clusters over time, asset correlations shift across regimes, and return distributions exhibit fat tails. This platform integrates econometric volatility estimation, Cholesky-decomposed multi-asset simulation, and risk reporting into a reproducible API + dashboard architecture.

## Objectives

- Estimate conditional volatility using **GARCH(1,1)** Quasi-Maximum Likelihood (both in-sample and rolling out-of-sample) and benchmark it against realized volatility.
- Quantify cross-asset dependence via Pearson, Spearman, and Kendall correlation matrices, rolling pairwise correlations, and the portfolio diversification ratio.
- Simulate correlated multi-asset portfolio trajectories using **Geometric Brownian Motion (GBM)** Monte Carlo.
- Compare **Historical**, **Parametric (Gaussian)**, **Cornish-Fisher**, and **Monte Carlo** Value at Risk (VaR) and Conditional Value at Risk (CVaR / Expected Shortfall).
- Expose all analytics cleanly through both a JSON REST API and an interactive executive UI.

## Technologies

- **Core Computation:** Python, `NumPy`, `pandas`, `SciPy`
- **Backend API:** `Flask`
- **Interactive Dashboard & Visualization:** `Streamlit`, `Plotly`, `Matplotlib`
- **Market Data:** `yfinance` (live Yahoo Finance retrieval) with a deterministic calibrated GARCH(1,1) multi-asset generator for reproducible offline execution
- **Testing & Packaging:** `pytest`, `Docker`

## Methodology

1. **Volatility Modeling (`src/volatility.py`):** Fits a stationary GARCH(1,1) specification $\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$ subject to $\omega > 0$ and $\alpha + \beta < 1$ via constrained SLSQP Quasi-Maximum Likelihood, plus a rolling out-of-sample 1-step-ahead volatility estimator.
2. **Correlation & Diversification (`src/correlation.py`):** Computes static and 63-day rolling return correlations alongside the Choueifaty-Coignard diversification ratio $(w^\top \sigma) / \sqrt{w^\top \Sigma w}$.
3. **Monte Carlo Simulation (`src/monte_carlo.py`):** Uses Cholesky decomposition of the empirical covariance matrix to simulate correlated multi-asset daily log-returns over configurable horizons and compute percentile envelopes (`p05`–`p95`) and loss probabilities.
4. **Risk Reporting (`src/risk_metrics.py`):** Aggregates annualized return, volatility, Sharpe, Sortino, maximum drawdown, and 4 complementary VaR/CVaR methodologies in both percentage and currency terms.

## Project Structure

```text
quant-risk-platform/
├── api/
│   └── app.py                  # Flask REST API (/health, /api/volatility, /api/correlation, /api/monte-carlo, /api/risk-report)
├── dashboard/
│   └── app.py                  # Interactive Streamlit dashboard
├── src/
│   ├── data_loader.py          # Yahoo Finance loader + calibrated offline multi-asset generator
│   ├── volatility.py           # Realized volatility, GARCH(1,1) QMLE, rolling OOS GARCH
│   ├── correlation.py          # Correlation matrices, rolling correlation, diversification ratio
│   ├── monte_carlo.py          # Correlated multi-asset GBM simulator
│   └── risk_metrics.py         # Historical, Parametric, Cornish-Fisher & Monte Carlo VaR/CVaR
├── scripts/
│   └── generate_charts.py      # Reproducible chart generation for documentation
├── tests/
│   └── test_core.py            # Pytest suite covering mathematical invariants and Flask endpoints
├── docs/                       # Generated analytical visualizations
├── Dockerfile
├── requirements.txt
└── LICENSE
```

## Installation

```bash
git clone https://github.com/IMI04x/quant-risk-platform.git
cd quant-risk-platform
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Run the Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

### 2. Run the Flask REST API
```bash
python api/app.py
```

Example request to `/api/risk-report`:
```bash
curl -X POST http://localhost:5000/api/risk-report \
  -H "Content-Type: application/json" \
  -d '{
    "tickers": ["SPY", "QQQ", "GLD", "TLT", "USO"],
    "weights": [0.30, 0.25, 0.20, 0.15, 0.10],
    "confidence_level": 0.95,
    "horizon_days": 10,
    "initial_capital": 100000
  }'
```

### 3. Run the Test Suite
```bash
pytest -v
```

## Results

Sample outputs generated via `python scripts/generate_charts.py` on a 5-asset portfolio (`SPY`, `QQQ`, `GLD`, `TLT`, `USO`):

### Rolling GARCH(1,1) vs. Realized Volatility
![Rolling GARCH Volatility](docs/garch_volatility.png)

### Cross-Asset Correlation Matrix
![Correlation Heatmap](docs/correlation_heatmap.png)

### Correlated Monte Carlo Fan & Tail Risk (VaR / CVaR)
![Monte Carlo and VaR/CVaR](docs/monte_carlo_var.png)

## Future Improvements

- Add asymmetric volatility specifications (**EGARCH** and **GJR-GARCH**) with Student-$t$ innovations.
- Add historical VaR backtesting (Kupiec POF and Christoffersen independence tests).
- Add mean-variance and minimum-CVaR portfolio optimization endpoints.

## Author

**Haytam Lahdiy** — Master’s Student in Decision Engineering, FEG Settat (Hassan 1st University)  
- LinkedIn: [linkedin.com/in/lahdiy-haytam](https://www.linkedin.com/in/lahdiy-haytam/)  
- GitHub: [github.com/IMI04x](https://github.com/IMI04x)
