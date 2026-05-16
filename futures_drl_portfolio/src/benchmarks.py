"""Benchmark-стратегии: Equal Weight, Buy & Hold, MinVar, MV, Risk Parity.

Все стратегии работают на дневных доходностях. Транзакционные издержки
учитываются на изменение весов:
    pnl_t = w_{t-1}·r_t − tc_bps · |Δw_t| / 10000
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .utils import get_logger

logger = get_logger("benchmarks")


# ---------------------------------------------------------------------------
# Контейнер результата
# ---------------------------------------------------------------------------

@dataclass
class StrategyResult:
    name: str
    returns: pd.Series       # дневные net returns (после tc)
    weights: pd.DataFrame    # история весов

    def __repr__(self) -> str:
        return f"<StrategyResult {self.name} n={len(self.returns)}>"


# ---------------------------------------------------------------------------
# Применение весов с учётом стоимости
# ---------------------------------------------------------------------------

def apply_weights(
    target_weights: pd.DataFrame,
    returns: pd.DataFrame,
    tc_bps: float = 5.0,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Применить целевые веса к доходностям.

    target_weights: строка t — это веса, выбранные ДО открытия дня t,
    т.е. портфельная доходность дня t = sum(w_t * r_t).
    Транзакционные издержки = tc_bps * |Δw|.
    """
    cols = returns.columns
    w = target_weights.reindex(returns.index).reindex(columns=cols).fillna(0.0)
    r = returns.reindex(columns=cols).fillna(0.0)
    gross = (w * r).sum(axis=1)
    dw = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    tc = dw * tc_bps / 1e4
    net = gross - tc
    return net, w


# ---------------------------------------------------------------------------
# Стратегии
# ---------------------------------------------------------------------------

def equal_weight(
    returns: pd.DataFrame,
    rebalance: str = "daily",
    tc_bps: float = 5.0,
) -> StrategyResult:
    cols = returns.columns
    n = len(cols)
    w = pd.DataFrame(1.0 / n, index=returns.index, columns=cols)
    if rebalance == "weekly":
        # держим веса неделю, потом ребалансируем
        mask = returns.index.weekday == 0
        last = w.iloc[0].values
        out = []
        for dt, m in zip(returns.index, mask):
            if m:
                last = np.ones(n) / n
            out.append(last)
        w = pd.DataFrame(out, index=returns.index, columns=cols)
    net, hist = apply_weights(w, returns, tc_bps)
    return StrategyResult("EqualWeight", net, hist)


def buy_and_hold(returns: pd.DataFrame, tc_bps: float = 5.0) -> StrategyResult:
    """Стартуем с равных весов, далее веса дрейфуют по доходностям."""
    cols = returns.columns
    n = len(cols)
    w0 = np.ones(n) / n
    weights = []
    last = w0.copy()
    for i, dt in enumerate(returns.index):
        weights.append(last.copy())
        r = returns.iloc[i].fillna(0.0).values
        # обновляем веса по факту дня
        new = last * (1.0 + r)
        s = new.sum()
        if s > 0:
            last = new / s
    w = pd.DataFrame(weights, index=returns.index, columns=cols)
    net, hist = apply_weights(w, returns, tc_bps)
    return StrategyResult("BuyAndHold", net, hist)


# --- ковариация / оптимизация ---------------------------------------------

def _shrink_cov(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Лёгкий тычок к диагонали + обработка вырожденности."""
    cov = np.asarray(cov, dtype=float)
    cov = (cov + cov.T) / 2
    cov = cov + eps * np.eye(cov.shape[0])
    return cov


def _solve_min_var(cov: np.ndarray, bounds: Tuple[float, float], long_only: bool) -> np.ndarray:
    n = cov.shape[0]
    cov = _shrink_cov(cov)
    x0 = np.ones(n) / n
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bnds = [(0.0 if long_only else bounds[0], bounds[1])] * n

    def obj(w):
        return float(w @ cov @ w)

    res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-9})
    if not res.success:
        return x0
    w = res.x
    if w.sum() <= 0:
        return x0
    return w / w.sum()


def _solve_mean_var(
    mu: np.ndarray,
    cov: np.ndarray,
    bounds: Tuple[float, float],
    long_only: bool,
    risk_aversion: float = 5.0,
) -> np.ndarray:
    n = cov.shape[0]
    cov = _shrink_cov(cov)
    x0 = np.ones(n) / n
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bnds = [(0.0 if long_only else bounds[0], bounds[1])] * n

    def obj(w):
        return float(-w @ mu + risk_aversion * (w @ cov @ w))

    res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-9})
    if not res.success:
        return x0
    return res.x


def _solve_risk_parity(cov: np.ndarray) -> np.ndarray:
    """Простая итеративная схема риск-парити (long-only)."""
    n = cov.shape[0]
    cov = _shrink_cov(cov)
    target = 1.0 / n
    x0 = np.ones(n) / n

    def obj(w):
        port_var = float(w @ cov @ w)
        if port_var <= 0:
            return 1e6
        rc = w * (cov @ w) / np.sqrt(port_var)
        rc = rc / rc.sum()
        return float(np.sum((rc - target) ** 2))

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    bnds = [(1e-4, 1.0)] * n
    res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    if not res.success:
        # fallback: inverse volatility
        vol = np.sqrt(np.diag(cov))
        inv = 1.0 / np.where(vol > 0, vol, 1e-6)
        return inv / inv.sum()
    return res.x


def _rolling_optimization(
    returns: pd.DataFrame,
    solver: Callable[..., np.ndarray],
    lookback: int = 60,
    rebalance_days: int = 5,
    **solver_kwargs,
) -> pd.DataFrame:
    """Считает целевые веса с ребалансировкой каждые ``rebalance_days``.

    На дне t используется матрица из дней (t-lookback, t-1).
    """
    cols = returns.columns
    n = len(cols)
    weights = pd.DataFrame(0.0, index=returns.index, columns=cols)
    current = np.ones(n) / n
    fallback = np.ones(n) / n

    for i, dt in enumerate(returns.index):
        if i >= lookback and i % rebalance_days == 0:
            window = returns.iloc[i - lookback: i].dropna(how="any")
            if len(window) >= max(20, lookback // 2):
                cov = np.cov(window.values.T, ddof=1)
                if "mu" in solver_kwargs:
                    solver_kwargs["mu"] = window.mean().values * 252
                try:
                    current = solver(cov=cov, **solver_kwargs)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Optim failed @ %s: %s; fallback", dt, exc)
                    current = fallback
        weights.iloc[i] = current
    return weights


def minimum_variance(
    returns: pd.DataFrame,
    lookback: int = 60,
    bounds: Tuple[float, float] = (-0.3, 0.3),
    long_only: bool = False,
    rebalance_days: int = 5,
    tc_bps: float = 5.0,
) -> StrategyResult:
    w = _rolling_optimization(
        returns,
        solver=lambda cov, **kw: _solve_min_var(cov, **kw),
        lookback=lookback,
        rebalance_days=rebalance_days,
        bounds=bounds,
        long_only=long_only,
    )
    net, hist = apply_weights(w, returns, tc_bps)
    return StrategyResult("MinVariance", net, hist)


def mean_variance(
    returns: pd.DataFrame,
    lookback: int = 60,
    bounds: Tuple[float, float] = (-0.3, 0.3),
    long_only: bool = False,
    rebalance_days: int = 5,
    tc_bps: float = 5.0,
    risk_aversion: float = 5.0,
) -> StrategyResult:
    w = _rolling_optimization(
        returns,
        solver=lambda cov, **kw: _solve_mean_var(cov=cov, **kw),
        lookback=lookback,
        rebalance_days=rebalance_days,
        bounds=bounds,
        long_only=long_only,
        risk_aversion=risk_aversion,
        mu=np.zeros(returns.shape[1]),  # перезаписывается внутри _rolling_optimization
    )
    net, hist = apply_weights(w, returns, tc_bps)
    return StrategyResult("MeanVariance", net, hist)


def risk_parity(
    returns: pd.DataFrame,
    lookback: int = 60,
    rebalance_days: int = 5,
    tc_bps: float = 5.0,
) -> StrategyResult:
    w = _rolling_optimization(
        returns,
        solver=lambda cov, **kw: _solve_risk_parity(cov),
        lookback=lookback,
        rebalance_days=rebalance_days,
    )
    net, hist = apply_weights(w, returns, tc_bps)
    return StrategyResult("RiskParity", net, hist)


# ---------------------------------------------------------------------------
# Готовый набор
# ---------------------------------------------------------------------------

def run_all_benchmarks(
    returns: pd.DataFrame,
    cfg: Optional[Dict] = None,
) -> Dict[str, StrategyResult]:
    """Запустить все бенчмарки и вернуть словарь результатов."""
    cfg = cfg or {}
    tc = float(cfg.get("transaction_cost_bps", 5.0))
    bounds = (float(cfg.get("min_weight", -0.3)), float(cfg.get("max_weight", 0.3)))
    long_only = bool(cfg.get("long_only", False))
    lookback = int(cfg.get("lookback_window", 60))
    rebal = 1 if cfg.get("rebalance_frequency", "daily") == "daily" else 5

    results: Dict[str, StrategyResult] = {}
    results["EqualWeight"] = equal_weight(returns, cfg.get("rebalance_frequency", "daily"), tc)
    results["BuyAndHold"] = buy_and_hold(returns, tc)
    results["MinVariance"] = minimum_variance(returns, lookback, bounds, long_only, rebal, tc)
    results["MeanVariance"] = mean_variance(returns, lookback, bounds, long_only, rebal, tc)
    results["RiskParity"] = risk_parity(returns, lookback, rebal, tc)
    return results
