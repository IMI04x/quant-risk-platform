"""Interactive Streamlit dashboard for Quantitative Volatility, Correlation & Risk Analytics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.correlation import compute_correlation_matrix, compute_rolling_correlation
from src.data_loader import load_market_data
from src.monte_carlo import run_monte_carlo
from src.risk_metrics import compute_risk_report
from src.volatility import compute_rolling_volatility, fit_garch11, rolling_garch_volatility


st.set_page_config(
    page_title="Quantitative Analytics Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Quantitative Analytics Platform")
st.caption(
    "Rolling GARCH(1,1) Volatility · Cross-Asset Correlations · Correlated Monte Carlo · VaR / CVaR Risk Reporting"
)

with st.sidebar:
    st.header("Portfolio Configuration")
    tickers_raw = st.text_input("Tickers (comma-separated)", value="SPY, QQQ, GLD, TLT, USO")
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    period = st.selectbox("Lookback Period", ["1y", "2y", "3y", "5y"], index=2)
    use_live = st.checkbox("Fetch Live Data (Yahoo Finance)", value=False)

    st.subheader("Asset Weights")
    raw_weights = []
    default_w = round(1.0 / max(len(tickers), 1), 3)
    for t in tickers:
        raw_weights.append(st.slider(f"{t} weight", 0.0, 1.0, default_w, 0.05))
    w_arr = np.asarray(raw_weights, dtype=float)
    w_arr = w_arr / w_arr.sum() if w_arr.sum() > 0 else np.ones(len(tickers)) / len(tickers)

    st.subheader("Risk & Simulation Parameters")
    initial_capital = st.number_input("Portfolio Capital ($)", min_value=1_000.0, value=100_000.0, step=10_000.0)
    confidence = st.selectbox("Confidence Level", [0.90, 0.95, 0.99], index=1)
    horizon_days = st.slider("Risk Horizon (Trading Days)", 1, 63, 10)
    n_sims = st.slider("Monte Carlo Simulations", 500, 10_000, 2_000, 500)
    vol_window = st.slider("Realized Volatility Window (Days)", 10, 63, 21)

ds = load_market_data(tickers, period=period, use_live=use_live)
report = compute_risk_report(
    ds.returns,
    weights=w_arr,
    confidence_level=confidence,
    horizon_days=horizon_days,
    initial_capital=initial_capital,
    n_sims=n_sims,
)

perf = report["performance"]
vc_pct = report["var_cvar_pct"]
vc_cur = report["var_cvar_currency"]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Annualized Return", f"{perf['annualized_return'] * 100:.2f}%")
k2.metric("Annualized Volatility", f"{perf['annualized_volatility'] * 100:.2f}%")
k3.metric("Sharpe Ratio", f"{perf['sharpe_ratio']:.2f}")
k4.metric(f"{int(confidence * 100)}% MC VaR ({horizon_days}d)", f"${vc_cur['monte_carlo_var']:,.0f}")
k5.metric(f"{int(confidence * 100)}% MC CVaR ({horizon_days}d)", f"${vc_cur['monte_carlo_cvar']:,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview & Performance", "Rolling GARCH Volatility", "Correlation Matrix", "Monte Carlo & VaR/CVaR"]
)

with tab1:
    norm_prices = ds.prices / ds.prices.iloc[0] * 100.0
    fig_p = px.line(norm_prices, title="Normalized Asset Price Trajectories (Base = 100)")
    fig_p.update_layout(template="plotly_dark", legend_title_text="Asset")
    st.plotly_chart(fig_p, use_container_width=True)
    st.info(f"Data source: `{ds.source}` · Observations: `{len(ds.returns)}` trading days")

with tab2:
    target = st.selectbox("Select Asset for GARCH(1,1) Analysis", tickers)
    garch_fit = fit_garch11(ds.returns[target])
    roll_real = compute_rolling_volatility(ds.returns[target], window=vol_window)
    roll_garch = rolling_garch_volatility(ds.returns[target], estimation_window=min(252, len(ds.returns) // 2))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alpha (Shock)", f"{garch_fit.alpha:.4f}")
    c2.metric("Beta (Persistence)", f"{garch_fit.beta:.4f}")
    c3.metric("Alpha + Beta", f"{garch_fit.persistence:.4f}")
    c4.metric("Long-Run Annual Vol", f"{garch_fit.long_run_annual_vol * 100:.2f}%")

    vol_df = pd.DataFrame(
        {
            f"Realized Vol ({vol_window}d)": roll_real * 100.0,
            "In-Sample GARCH(1,1)": garch_fit.conditional_vol * 100.0,
            "Rolling OOS GARCH(1,1)": roll_garch * 100.0,
        }
    )
    fig_v = px.line(vol_df, title=f"{target} — Annualized Volatility Comparison (%)")
    fig_v.update_layout(template="plotly_dark", yaxis_title="Annualized Volatility (%)")
    st.plotly_chart(fig_v, use_container_width=True)

with tab3:
    corr_method = st.radio("Correlation Method", ["pearson", "spearman", "kendall"], horizontal=True)
    corr_mat = compute_correlation_matrix(ds.returns, method=corr_method)
    fig_c = px.imshow(
        corr_mat,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{corr_method.title()} Return Correlation Matrix (Diversification Ratio: {perf['diversification_ratio']:.2f})",
    )
    fig_c.update_layout(template="plotly_dark")
    st.plotly_chart(fig_c, use_container_width=True)

    if len(tickers) >= 2:
        p1, p2 = st.columns(2)
        a1 = p1.selectbox("Pair Asset A", tickers, index=0)
        a2 = p2.selectbox("Pair Asset B", tickers, index=1)
        if a1 != a2:
            rc = compute_rolling_correlation(ds.returns, a1, a2, window=63)
            fig_rc = px.line(rc, title=f"63-Day Rolling Correlation: {a1} vs {a2}")
            fig_rc.update_layout(template="plotly_dark", yaxis_range=[-1, 1], showlegend=False)
            st.plotly_chart(fig_rc, use_container_width=True)

with tab4:
    mc = run_monte_carlo(
        ds.returns,
        weights=w_arr,
        initial_capital=initial_capital,
        horizon_days=horizon_days,
        n_sims=n_sims,
    )
    days = list(range(horizon_days + 1))
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Scatter(x=days, y=mc.percentiles["p95"], name="95th Pct", line=dict(color="#38BDF8", dash="dot")))
    fig_mc.add_trace(go.Scatter(x=days, y=mc.percentiles["p50"], name="Median (50th)", line=dict(color="#F8FAFC", width=2.5)))
    fig_mc.add_trace(go.Scatter(x=days, y=mc.percentiles["p05"], name="5th Pct", line=dict(color="#F59E0B", dash="dot")))
    fig_mc.update_layout(
        template="plotly_dark",
        title=f"Correlated GBM Monte Carlo Fan ({n_sims:,} Paths · {horizon_days} Trading Days)",
        xaxis_title="Trading Day",
        yaxis_title="Portfolio Value ($)",
    )
    st.plotly_chart(fig_mc, use_container_width=True)

    summary_df = pd.DataFrame(
        [
            {"Method": "Historical", "VaR (%)": vc_pct["historical_var"] * 100, "CVaR (%)": vc_pct["historical_cvar"] * 100, "VaR ($)": vc_cur["historical_var"], "CVaR ($)": vc_cur["historical_cvar"]},
            {"Method": "Parametric (Gaussian)", "VaR (%)": vc_pct["parametric_var"] * 100, "CVaR (%)": vc_pct["parametric_cvar"] * 100, "VaR ($)": vc_cur["parametric_var"], "CVaR ($)": vc_cur["parametric_cvar"]},
            {"Method": "Cornish-Fisher", "VaR (%)": vc_pct["cornish_fisher_var"] * 100, "CVaR (%)": np.nan, "VaR ($)": vc_pct["cornish_fisher_var"] * initial_capital, "CVaR ($)": np.nan},
            {"Method": "Monte Carlo (GBM)", "VaR (%)": vc_pct["monte_carlo_var"] * 100, "CVaR (%)": vc_pct["monte_carlo_cvar"] * 100, "VaR ($)": vc_cur["monte_carlo_var"], "CVaR ($)": vc_cur["monte_carlo_cvar"]},
        ]
    )
    st.dataframe(summary_df.style.format({"VaR (%)": "{:.2f}%", "CVaR (%)": "{:.2f}%", "VaR ($)": "${:,.2f}", "CVaR ($)": "${:,.2f}"}), use_container_width=True)

    st.download_button(
        label="Download Risk Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="quant_risk_report.json",
        mime="application/json",
    )
