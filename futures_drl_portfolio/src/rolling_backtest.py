"""Rolling-window backtesting для всех стратегий."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmarks import (
    StrategyResult,
    apply_weights,
    buy_and_hold,
    equal_weight,
    mean_variance,
    minimum_variance,
    risk_parity,
)
from .features import load_features
from .metrics import (
    drawdown_curve,
    equity_curve,
    performance_summary,
    rolling_sharpe,
)
from .preprocessing import load_processed
from .scaling import apply_scaler, fit_feature_scaler
from .utils import get_logger, get_paths, load_config, safe_to_csv

logger = get_logger("rolling_backtest")


# ---------------------------------------------------------------------------
# Окна
# ---------------------------------------------------------------------------

def make_rolling_windows(
    index: pd.DatetimeIndex,
    train_years: int = 5,
    test_years: int = 1,
    step_years: int = 1,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Сгенерировать список окон (train_start, train_end, test_start, test_end)."""
    if len(index) == 0:
        return []
    start = index[0]
    end = index[-1]
    out = []
    cur_train_start = start
    while True:
        train_end = cur_train_start + pd.DateOffset(years=train_years) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(years=test_years) - pd.Timedelta(days=1)
        if test_end > end:
            break
        out.append((cur_train_start, train_end, test_start, test_end))
        cur_train_start = cur_train_start + pd.DateOffset(years=step_years)
    return out


def _slice(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index <= end)]


def _slice_features(features: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Срез long-панели features по дате."""
    dates = features.index.get_level_values("Date")
    mask = (dates >= start) & (dates <= end)
    return features.loc[mask]


# ---------------------------------------------------------------------------
# Один цикл backtest
# ---------------------------------------------------------------------------

@dataclass
class BacktestOutputs:
    metrics_per_window: List[pd.DataFrame] = field(default_factory=list)
    full_returns: Dict[str, pd.Series] = field(default_factory=dict)
    full_weights: Dict[str, pd.DataFrame] = field(default_factory=dict)


def run_benchmarks_only(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: Dict,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Dict[str, StrategyResult]:
    """Запустить бенчмарки на тестовом периоде.

    Прогрев lookback берётся из периода до старта окна, чтобы не вносить
    look-ahead.
    """
    lb = int(cfg.get("lookback_window", 60))
    pre_idx = returns.index[returns.index < start]
    pre_idx = pre_idx[-lb:] if len(pre_idx) >= lb else pre_idx
    test_idx = returns.index[(returns.index >= start) & (returns.index <= end)]
    full_idx = pre_idx.append(test_idx)

    sub_returns = returns.loc[full_idx]
    tc = float(cfg.get("transaction_cost_bps", 5.0))
    bounds = (float(cfg.get("min_weight", -0.3)), float(cfg.get("max_weight", 0.3)))
    long_only = bool(cfg.get("long_only", False))
    rebal = 1 if cfg.get("rebalance_frequency", "daily") == "daily" else 5

    results: Dict[str, StrategyResult] = {}
    results["EqualWeight"] = equal_weight(sub_returns, "daily", tc)
    results["BuyAndHold"] = buy_and_hold(sub_returns, tc)
    results["MinVariance"] = minimum_variance(sub_returns, lb, bounds, long_only, rebal, tc)
    results["MeanVariance"] = mean_variance(sub_returns, lb, bounds, long_only, rebal, tc)
    results["RiskParity"] = risk_parity(sub_returns, lb, rebal, tc)

    # обрезаем до test window
    for k, sr in results.items():
        results[k] = StrategyResult(
            sr.name,
            sr.returns.loc[test_idx[0]: test_idx[-1]],
            sr.weights.loc[test_idx[0]: test_idx[-1]],
        )
    return results


def run_drl_window(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Dict,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    fast: bool = True,
    seed: int = 42,
    save_models: bool = False,
) -> Dict[str, StrategyResult]:
    """Обучить PPO/DQN на train, протестировать на test.

    Если ``save_models=True`` — сохраняем модели в ``outputs/models/`` (перезаписывая).
    Это позволяет получить ppo_model.zip / dqn_model.zip от последнего окна.
    """
    from .train_dqn import evaluate_dqn, train_dqn
    from .train_ppo import evaluate_ppo, train_ppo

    lb = int(cfg.get("lookback_window", 60))
    paths = get_paths()

    train_prices = _slice(prices, train_start, train_end)
    train_returns = _slice(returns, train_start, train_end)
    train_feat = _slice_features(features, train_start, train_end)

    test_prices = _slice(prices, test_start - pd.Timedelta(days=lb * 3), test_end)
    test_returns = _slice(returns, test_start - pd.Timedelta(days=lb * 3), test_end)
    test_feat = _slice_features(features, test_start - pd.Timedelta(days=lb * 3), test_end)

    # Нормализация признаков: scaler обучается ТОЛЬКО на train-окне и затем
    # применяется к train/test. Это исключает look-ahead через статистики
    # и нормирует разный масштаб индикаторов для DRL-агентов.
    scaling_mode = str(cfg.get("feature_scaling", "standard"))
    scaler = fit_feature_scaler(train_feat, mode=scaling_mode)
    train_feat = apply_scaler(train_feat, scaler)
    test_feat = apply_scaler(test_feat, scaler)

    out: Dict[str, StrategyResult] = {}

    # PPO
    try:
        ppo_save = paths.out_models / "ppo_model.zip" if save_models else None
        ppo_model, _ = train_ppo(train_prices, train_returns, train_feat, cfg,
                                 fast=fast, seed=seed, save_path=ppo_save)
        ppo_rets, ppo_w = evaluate_ppo(ppo_model, test_prices, test_returns, test_feat, cfg, seed=seed)
        ppo_rets = ppo_rets.loc[(ppo_rets.index >= test_start) & (ppo_rets.index <= test_end)]
        ppo_w = ppo_w.loc[ppo_rets.index]
        out["PPO"] = StrategyResult("PPO", ppo_rets, ppo_w)
    except Exception as exc:  # noqa: BLE001
        logger.exception("PPO в окне %s—%s упал: %s", test_start.date(), test_end.date(), exc)

    # DQN
    try:
        dqn_save = paths.out_models / "dqn_model.zip" if save_models else None
        dqn_model, _ = train_dqn(train_prices, train_returns, train_feat, cfg,
                                 fast=fast, seed=seed, save_path=dqn_save)
        dqn_rets, dqn_w, _ = evaluate_dqn(dqn_model, test_prices, test_returns, test_feat, cfg, seed=seed)
        dqn_rets = dqn_rets.loc[(dqn_rets.index >= test_start) & (dqn_rets.index <= test_end)]
        dqn_w = dqn_w.loc[dqn_rets.index]
        out["DQN"] = StrategyResult("DQN", dqn_rets, dqn_w)
    except Exception as exc:  # noqa: BLE001
        logger.exception("DQN в окне %s—%s упал: %s", test_start.date(), test_end.date(), exc)

    return out


# ---------------------------------------------------------------------------
# Главный запуск
# ---------------------------------------------------------------------------

def run_rolling(
    fast: bool = True,
    benchmarks_only: bool = False,
) -> BacktestOutputs:
    cfg = load_config()
    paths = get_paths()
    prices, returns, _ = load_processed()
    features = load_features() if not benchmarks_only else None

    windows = make_rolling_windows(
        returns.index,
        train_years=int(cfg.get("train_window_years", 5)),
        test_years=int(cfg.get("test_window_years", 1)),
        step_years=int(cfg.get("step_years", 1)),
    )
    logger.info("Создано %d rolling-окон", len(windows))

    if not windows:
        # fallback: single split — last 20% as test
        n = len(returns)
        if n < 100:
            raise RuntimeError("Слишком мало данных для backtest.")
        split = int(n * 0.8)
        windows = [(
            returns.index[0], returns.index[split - 1],
            returns.index[split], returns.index[-1],
        )]
        logger.warning("Используется единое окно: train до %s, test после.",
                       returns.index[split].date())

    out = BacktestOutputs()
    full_strategy_returns: Dict[str, List[pd.Series]] = {}
    full_strategy_weights: Dict[str, List[pd.DataFrame]] = {}

    n_windows = len(windows)
    for i, (ts, te, vs, ve) in enumerate(windows, 1):
        logger.info("Окно %d: train %s—%s, test %s—%s", i, ts.date(), te.date(), vs.date(), ve.date())

        bm = run_benchmarks_only(prices, returns, cfg, vs, ve)
        if not benchmarks_only:
            drl = run_drl_window(
                prices, returns, features, cfg, ts, te, vs, ve,
                fast=fast,
                seed=int(cfg.get("random_seed", 42)) + i,
                save_models=(i == n_windows),  # сохраняем модель последнего окна
            )
            bm.update(drl)

        # таблица метрик окна
        rows = []
        for name, res in bm.items():
            full_strategy_returns.setdefault(name, []).append(res.returns)
            full_strategy_weights.setdefault(name, []).append(res.weights)
            row = performance_summary(
                res.returns,
                weights=res.weights,
                trading_days=int(cfg.get("trading_days", 252)),
                initial_capital=float(cfg.get("initial_capital", 1_000_000)),
                tc_bps=float(cfg.get("transaction_cost_bps", 5.0)),
                name=name,
            ).iloc[0].to_dict()
            row["window"] = i
            row["test_start"] = vs.date()
            row["test_end"] = ve.date()
            rows.append(row)
        df = pd.DataFrame(rows)
        out.metrics_per_window.append(df)

    # ---- собираем full_strategy_returns ----
    rolling_metrics = pd.concat(out.metrics_per_window, ignore_index=True)
    safe_to_csv(rolling_metrics, paths.out_tables / "rolling_metrics.csv", index=False)

    final_rets: Dict[str, pd.Series] = {}
    final_weights: Dict[str, pd.DataFrame] = {}
    for name, parts in full_strategy_returns.items():
        s = pd.concat(parts).sort_index()
        s = s[~s.index.duplicated(keep="first")]
        final_rets[name] = s
    for name, parts in full_strategy_weights.items():
        w = pd.concat(parts).sort_index()
        w = w[~w.index.duplicated(keep="first")]
        final_weights[name] = w

    out.full_returns = final_rets
    out.full_weights = final_weights

    # final summary
    final_rows = []
    for name, s in final_rets.items():
        w = final_weights.get(name)
        row = performance_summary(
            s,
            weights=w,
            trading_days=int(cfg.get("trading_days", 252)),
            initial_capital=float(cfg.get("initial_capital", 1_000_000)),
            tc_bps=float(cfg.get("transaction_cost_bps", 5.0)),
            name=name,
        ).iloc[0]
        final_rows.append(row)
    final_df = pd.DataFrame(final_rows).sort_values("Sharpe Ratio", ascending=False)
    safe_to_csv(final_df, paths.out_tables / "final_metrics_summary.csv", index=False)

    ranking = final_df[["Strategy", "Sharpe Ratio", "Calmar Ratio",
                        "Max Drawdown", "Annualized Return"]].copy()
    ranking["Rank"] = np.arange(1, len(ranking) + 1)
    safe_to_csv(ranking, paths.out_tables / "strategy_ranking.csv", index=False)

    # ---- графики ----
    _plot_equity_curves(final_rets, paths.out_figures / "equity_curves_all_strategies.png",
                        initial=float(cfg.get("initial_capital", 1_000_000)))
    _plot_drawdowns(final_rets, paths.out_figures / "drawdowns_all_strategies.png")
    _plot_rolling_sharpe(final_rets, paths.out_figures / "rolling_sharpe.png",
                         trading_days=int(cfg.get("trading_days", 252)))
    if "PPO" in final_weights:
        _plot_weights_heatmap(final_weights["PPO"], paths.out_figures / "weights_heatmap_ppo.png", "PPO")
    bench_w = final_weights.get("EqualWeight")
    if bench_w is not None:
        _plot_weights_heatmap(bench_w, paths.out_figures / "weights_heatmap_benchmarks.png", "EqualWeight")

    # сохраняем «сырьё» для отчёта
    rets_path = paths.data_processed / "strategy_returns.csv"
    pd.DataFrame(final_rets).to_csv(rets_path)
    logger.info("Сохранено %s", rets_path)

    return out


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------

def _plot_equity_curves(rets: Dict[str, pd.Series], out: Path, initial: float = 1_000_000) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, s in rets.items():
        eq = (1.0 + s.fillna(0.0)).cumprod() * initial
        ax.plot(eq.index, eq.values, label=name, linewidth=1.4)
    ax.set_title("Equity curves — все стратегии")
    ax.set_ylabel("Капитал")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_drawdowns(rets: Dict[str, pd.Series], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, s in rets.items():
        dd = drawdown_curve(s)
        ax.plot(dd.index, dd.values, label=name, linewidth=1.2)
    ax.set_title("Drawdowns — все стратегии")
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_rolling_sharpe(rets: Dict[str, pd.Series], out: Path, trading_days: int = 252) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, s in rets.items():
        rs = rolling_sharpe(s, window=63, trading_days=trading_days)
        ax.plot(rs.index, rs.values, label=name, linewidth=1.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Rolling Sharpe (63 дня)")
    ax.set_ylabel("Sharpe (annualized)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_weights_heatmap(weights: pd.DataFrame, out: Path, name: str) -> None:
    if weights is None or weights.empty:
        return
    fig, ax = plt.subplots(figsize=(11, max(3, 0.4 * weights.shape[1] + 2)))
    arr = weights.T.values
    im = ax.imshow(arr, aspect="auto", cmap="RdBu_r",
                   vmin=-max(1e-3, np.nanmax(np.abs(arr))),
                   vmax=max(1e-3, np.nanmax(np.abs(arr))))
    ax.set_yticks(range(weights.shape[1]))
    ax.set_yticklabels(weights.columns)
    n_ticks = min(10, len(weights.index))
    if n_ticks > 1:
        idxs = np.linspace(0, len(weights.index) - 1, n_ticks).astype(int)
        ax.set_xticks(idxs)
        ax.set_xticklabels([str(weights.index[i].date()) for i in idxs], rotation=45, ha="right")
    ax.set_title(f"Weights heatmap — {name}")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_rolling(fast=True)
