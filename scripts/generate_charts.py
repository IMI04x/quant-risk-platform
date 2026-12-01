"""Generate publication-grade demonstration charts from the quantitative engine for docs/."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.correlation import compute_correlation_matrix
from src.data_loader import load_market_data
from src.monte_carlo import run_monte_carlo
from src.risk_metrics import compute_risk_report
from src.volatility import compute_rolling_volatility, fit_garch11, rolling_garch_volatility


def main() -> None:
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "#0F172A",
            "axes.facecolor": "#1E293B",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#94A3B8",
            "ytick.color": "#94A3B8",
            "text.color": "#F8FAFC",
            "grid.color": "#334155",
            "grid.alpha": 0.45,
        }
    )

    tickers = ["SPY", "QQQ", "GLD", "TLT", "USO"]
    weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    ds = load_market_data(tickers, period="3y", use_live=False, seed=42)

    # 1. Rolling GARCH(1,1) vs Realized Volatility
    spy_ret = ds.returns["SPY"]
    garch_fit = fit_garch11(spy_ret)
    roll_real = compute_rolling_volatility(spy_ret, window=21) * 100.0
    roll_garch = rolling_garch_volatility(spy_ret, estimation_window=252, step=21) * 100.0

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.plot(roll_real.index, roll_real.values, label="21-Day Realized Volatility", color="#94A3B8", lw=1.3, alpha=0.85)
    ax.plot(garch_fit.conditional_vol.index, garch_fit.conditional_vol.values * 100.0, label="In-Sample GARCH(1,1)", color="#38BDF8", lw=1.8)
    ax.plot(roll_garch.index, roll_garch.values, label="Rolling Out-of-Sample GARCH(1,1)", color="#F59E0B", lw=1.8, ls="--")
    ax.set_title(
        f"SPY Annualized Volatility — GARCH(1,1) (alpha={garch_fit.alpha:.3f}, beta={garch_fit.beta:.3f})",
        fontsize=12,
        pad=12,
    )
    ax.set_ylabel("Annualized Volatility (%)")
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(docs_dir / "garch_volatility.png")
    plt.close(fig)

    # 2. Cross-Asset Correlation Heatmap
    corr = compute_correlation_matrix(ds.returns, method="pearson")
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(tickers)), tickers)
    ax.set_yticks(range(len(tickers)), tickers)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            val = corr.values[i, j]
            txt_color = "#0F172A" if abs(val) < 0.55 else "#F8FAFC"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#94A3B8")
    ax.set_title("Multi-Asset Return Correlation Matrix (Pearson)", fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(docs_dir / "correlation_heatmap.png")
    plt.close(fig)

    # 3. Correlated Monte Carlo Fan & VaR/CVaR Summary
    mc = run_monte_carlo(ds.returns, weights, initial_capital=100_000.0, horizon_days=21, n_sims=3_000, seed=42)
    rep = compute_risk_report(ds.returns, weights, confidence_level=0.95, horizon_days=21, initial_capital=100_000.0, n_sims=3_000, seed=42)
    days = np.arange(22)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, gridspec_kw={"width_ratios": [1.35, 1]})
    ax1.fill_between(days, mc.percentiles["p05"], mc.percentiles["p95"], color="#38BDF8", alpha=0.16, label="5th–95th Percentile")
    ax1.fill_between(days, mc.percentiles["p25"], mc.percentiles["p75"], color="#38BDF8", alpha=0.30, label="25th–75th Percentile")
    ax1.plot(days, mc.percentiles["p50"], color="#F8FAFC", lw=2.2, label="Median Path")
    ax1.axhline(100_000.0, color="#94A3B8", ls=":", lw=1.0)
    ax1.set_title("21-Day Correlated GBM Monte Carlo (3,000 Paths)", fontsize=11)
    ax1.set_xlabel("Trading Day")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.grid(True)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    term_pnl = mc.terminal_returns * 100.0
    var_pct = rep["var_cvar_pct"]["monte_carlo_var"] * 100.0
    cvar_pct = rep["var_cvar_pct"]["monte_carlo_cvar"] * 100.0
    ax2.hist(term_pnl, bins=40, color="#38BDF8", alpha=0.7, edgecolor="#0F172A")
    ax2.axvline(-var_pct, color="#F59E0B", lw=2.0, ls="--", label=f"95% VaR: -{var_pct:.2f}%")
    ax2.axvline(-cvar_pct, color="#EF4444", lw=2.0, ls="-", label=f"95% CVaR: -{cvar_pct:.2f}%")
    ax2.set_title("Terminal Return Distribution & Tail Risk", fontsize=11)
    ax2.set_xlabel("21-Day Return (%)")
    ax2.set_ylabel("Frequency")
    ax2.grid(True)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(docs_dir / "monte_carlo_var.png")
    plt.close(fig)

    print("Charts saved to:", docs_dir)
    print("Sample 21-day 95% Risk Report:", rep["var_cvar_currency"])


if __name__ == "__main__":
    main()
