"""EDA: описательная статистика и графики (matplotlib)."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import annualized_return, annualized_volatility, drawdown_curve
from .preprocessing import load_processed
from .utils import get_logger, get_paths, load_config, safe_to_csv

logger = get_logger("eda")


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------

def descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    desc = returns.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    desc["skew"] = returns.skew()
    desc["kurtosis"] = returns.kurtosis()
    return desc


def annualized_return_volatility(returns: pd.DataFrame, trading_days: int = 252) -> pd.DataFrame:
    rows = []
    for col in returns.columns:
        rows.append({
            "ticker": col,
            "annualized_return": annualized_return(returns[col], trading_days),
            "annualized_volatility": annualized_volatility(returns[col], trading_days),
        })
    return pd.DataFrame(rows).set_index("ticker")


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


def missing_values_report(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tk in prices.columns:
        rows.append({
            "ticker": tk,
            "n_prices": int(prices[tk].notna().sum()),
            "missing_prices": int(prices[tk].isna().sum()),
            "missing_returns": int(returns[tk].isna().sum()),
            "first_valid": str(prices[tk].first_valid_index()),
            "last_valid": str(prices[tk].last_valid_index()),
        })
    return pd.DataFrame(rows).set_index("ticker")


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------

def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Сохранён график: %s", path)


def plot_price_dynamics(prices: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    norm = prices / prices.iloc[0] * 100
    for col in norm.columns:
        ax.plot(norm.index, norm[col], label=col, linewidth=1.2)
    ax.set_title("Динамика цен фьючерсов (нормировано к 100)")
    ax.set_ylabel("Индекс цены")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, out)


def plot_cumulative_returns(returns: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    cum = (1.0 + returns.fillna(0)).cumprod()
    for col in cum.columns:
        ax.plot(cum.index, cum[col], label=col, linewidth=1.2)
    ax.set_title("Кумулятивные доходности по активам")
    ax.set_ylabel("(1 + r) cumprod")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, out)


def plot_rolling_volatility(returns: pd.DataFrame, out: Path, window: int = 60, trading_days: int = 252) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    vol = returns.rolling(window).std() * np.sqrt(trading_days)
    for col in vol.columns:
        ax.plot(vol.index, vol[col], label=col, linewidth=1.0)
    ax.set_title(f"Скользящая аннуализированная волатильность ({window} дней)")
    ax.set_ylabel("σ_annual")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    _save(fig, out)


def plot_correlation_heatmap(returns: pd.DataFrame, out: Path) -> None:
    corr = returns.corr().values
    cols = returns.columns.tolist()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr[i, j]) > 0.5 else "black", fontsize=8)
    ax.set_title("Корреляционная матрица доходностей")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    _save(fig, out)


def plot_drawdowns(returns: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for col in returns.columns:
        dd = drawdown_curve(returns[col])
        ax.plot(dd.index, dd.values, label=col, linewidth=1.0)
    ax.set_title("Drawdown по активам")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    _save(fig, out)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_eda() -> None:
    cfg = load_config()
    paths = get_paths()
    prices, returns, _ = load_processed()

    safe_to_csv(descriptive_stats(returns), paths.out_tables / "descriptive_statistics.csv")
    safe_to_csv(
        annualized_return_volatility(returns, cfg.get("trading_days", 252)),
        paths.out_tables / "annualized_return_volatility.csv",
    )
    safe_to_csv(correlation_matrix(returns), paths.out_tables / "correlation_matrix.csv")
    safe_to_csv(missing_values_report(prices, returns), paths.out_tables / "missing_values_report.csv")

    plot_price_dynamics(prices, paths.out_figures / "price_dynamics.png")
    plot_cumulative_returns(returns, paths.out_figures / "cumulative_returns_assets.png")
    plot_rolling_volatility(returns, paths.out_figures / "rolling_volatility.png", window=60,
                            trading_days=cfg.get("trading_days", 252))
    plot_correlation_heatmap(returns, paths.out_figures / "correlation_heatmap.png")
    plot_drawdowns(returns, paths.out_figures / "drawdowns_assets.png")
    logger.info("EDA готов.")


if __name__ == "__main__":
    run_eda()
