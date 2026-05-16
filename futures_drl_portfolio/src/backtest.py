"""Backtesting engine для портфельных стратегий.

Контракт модуля
---------------
Принимает на вход **готовые веса** (из ``src/baselines.py`` или из
выученной DRL-политики) и **доходности активов**. Возвращает чистые
портфельные ряды (gross/net returns, turnover, transaction costs,
equity curve) и риск-скорректированные метрики через ``src/metrics.py``.

Здесь **не** генерируются веса. Здесь **не** считаются признаки.
Здесь **не** идёт обучение. Это исключительно «применение весов
к доходностям» с честным учётом издержек и без look-ahead bias.

Главные инварианты
------------------
1. По умолчанию ``portfolio_return[t] = weights[t-1] · asset_returns[t]``
   (``weight_lag=1``). Веса дня ``t`` применяются к доходностям дня ``t+1``,
   что исключает использование текущей доходности для расчёта
   текущего веса.
2. Turnover при первом применении веса считается как переход «из кэша»
   (виртуальный нулевой вектор перед первой строкой).
3. ``net_return = gross_return − turnover · transaction_cost``;
   ``equity_curve = cumprod(1 + net_return) · initial_capital``.
4. ``run_rolling_backtest`` строго разделяет train/test. ``strategy_fn``
   обязан обучаться только на train-окне; контракт прописан в docstring.

Совместимость
-------------
Существующий ``src/rolling_backtest.py`` остаётся без изменений и
используется CLI ``main.py --rolling-backtest``. Этот модуль — новый
канонический API, который будет использоваться главой 4 диплома и
для сравнения PPO/DQN c классическими бенчмарками.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import baselines as _baselines
from . import metrics as _metrics
from .utils import get_logger

logger = get_logger("backtest")

PathLike = Union[str, Path]
StrategyFn = Callable[..., pd.DataFrame]


# ---------------------------------------------------------------------------
# Внутренние утилиты
# ---------------------------------------------------------------------------

def _check_dataframe(name: str, df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} должен быть pd.DataFrame, получено {type(df).__name__}.")
    if df.empty:
        raise ValueError(f"{name} пустой.")


def _align_weights_and_returns(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Согласовать веса и доходности по датам и тикерам.

    Использует пересечение индексов (intersection) и объединение колонок
    (union, чтобы не молчать про несовпадающие тикеры). Несогласованные
    тикеры заполняются нулями в весах, ноль-доходностями в returns.
    Если пересечение дат пусто — поднимается ``ValueError``.
    """
    common_dates = weights.index.intersection(asset_returns.index)
    if len(common_dates) == 0:
        raise ValueError(
            "Нет общих дат между weights и asset_returns. "
            f"weights: {weights.index.min()}..{weights.index.max()}, "
            f"asset_returns: {asset_returns.index.min()}..{asset_returns.index.max()}."
        )
    union_cols = weights.columns.union(asset_returns.columns)
    extra_w = sorted(set(weights.columns) - set(asset_returns.columns))
    extra_r = sorted(set(asset_returns.columns) - set(weights.columns))
    if extra_w:
        logger.warning("Тикеры в weights без returns: %s — будут заигнорены.", extra_w)
    if extra_r:
        logger.warning("Тикеры в asset_returns без weights: %s — вес = 0.", extra_r)

    w = weights.reindex(index=common_dates, columns=union_cols).fillna(0.0)
    r = asset_returns.reindex(index=common_dates, columns=union_cols).fillna(0.0)
    return w, r


def _check_finite(df: pd.DataFrame, name: str) -> None:
    arr = df.to_numpy()
    if np.isnan(arr).any():
        raise ValueError(f"{name} содержит NaN — очистите перед backtest.")
    if np.isinf(arr).any():
        raise ValueError(f"{name} содержит inf — очистите перед backtest.")


# ---------------------------------------------------------------------------
# 1. Long → wide returns matrix
# ---------------------------------------------------------------------------

def prepare_returns_matrix(
    df: pd.DataFrame,
    return_col: str = "log_return",
) -> pd.DataFrame:
    """Преобразовать long-таблицу в wide returns matrix (date × ticker).

    Проверяет отсутствие дубликатов (date, ticker), приводит даты
    к ``DatetimeIndex``, сортирует строки по дате (возр.) и колонки —
    лексикографически (стабильно).
    """
    required = {"date", "ticker", return_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"prepare_returns_matrix: отсутствуют колонки {sorted(missing)}. "
            f"Доступны: {list(df.columns)}."
        )

    if df[["date", "ticker"]].duplicated().any():
        n = int(df[["date", "ticker"]].duplicated().sum())
        raise ValueError(
            f"prepare_returns_matrix: найдено {n} дубликатов (date, ticker)."
        )

    out = (
        df[["date", "ticker", return_col]]
        .pivot(index="date", columns="ticker", values=return_col)
        .sort_index()
    )
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    out = out[sorted(out.columns)]
    out.columns.name = "ticker"
    return out


# ---------------------------------------------------------------------------
# 2. Расчёт реализованных доходностей по готовым весам
# ---------------------------------------------------------------------------

def calculate_strategy_returns(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    transaction_cost: float = 0.0,
    weight_lag: int = 1,
) -> pd.DataFrame:
    """Применить готовые веса к доходностям активов и вернуть портфельные ряды.

    Конвенция (no look-ahead):

    - ``weights_used[t] = weights[t - weight_lag]`` — веса в силе на
      момент ``t`` зафиксированы за ``weight_lag`` периодов до этого.
      По умолчанию ``weight_lag=1``, поэтому ``portfolio_return[t]``
      использует ``weights[t-1]``.
    - ``turnover[t] = sum_i |weights_used[t,i] - weights_used[t-1,i]|``,
      перед первой строкой подразумевается виртуальный нулевой вектор
      (entry-cost из кэша).
    - ``transaction_costs[t] = turnover[t] · transaction_cost``.
    - ``gross_return[t] = sum_i weights_used[t,i] · asset_returns[t,i]``.
    - ``net_return[t] = gross_return[t] - transaction_costs[t]``.
    - ``equity_curve[t] = prod_{s<=t}(1 + net_return[s])``.

    Returns
    -------
    pd.DataFrame
        Индекс — общие даты ``weights ∩ asset_returns``;
        колонки: ``gross_return, turnover, transaction_costs, net_return, equity_curve``.
    """
    _check_dataframe("weights", weights)
    _check_dataframe("asset_returns", asset_returns)
    if weight_lag < 0:
        raise ValueError(f"weight_lag должен быть >= 0, получено {weight_lag}.")
    if transaction_cost < 0:
        raise ValueError(f"transaction_cost должен быть >= 0, получено {transaction_cost}.")

    w, r = _align_weights_and_returns(weights, asset_returns)
    _check_finite(w, "weights (после выравнивания)")
    _check_finite(r, "asset_returns (после выравнивания)")

    weights_used = w.shift(weight_lag).fillna(0.0)
    prev_weights = weights_used.shift(1).fillna(0.0)

    gross_return = (weights_used * r).sum(axis=1)
    turnover = (weights_used - prev_weights).abs().sum(axis=1)
    tc = turnover * float(transaction_cost)
    net_return = gross_return - tc

    if not np.isfinite(net_return.to_numpy()).all():
        raise RuntimeError(
            "calculate_strategy_returns: net_return содержит NaN/inf — "
            "проверьте входные веса и доходности."
        )

    equity_curve = (1.0 + net_return).cumprod()

    out = pd.DataFrame({
        "gross_return": gross_return.astype(float),
        "turnover": turnover.astype(float),
        "transaction_costs": tc.astype(float),
        "net_return": net_return.astype(float),
        "equity_curve": equity_curve.astype(float),
    })
    out.index.name = w.index.name or "date"
    return out


# ---------------------------------------------------------------------------
# 3. Один прогон стратегии
# ---------------------------------------------------------------------------

def run_single_backtest(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    transaction_cost: float = 0.0,
    initial_capital: float = 1.0,
    strategy_name: str = "strategy",
    weight_lag: int = 1,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> Dict[str, Any]:
    """Прогнать одну стратегию по готовым весам и вернуть полный результат.

    Returns
    -------
    dict
        ``{"strategy": str, "returns": pd.DataFrame, "metrics": dict, "weights": pd.DataFrame}``.
        ``returns`` содержит колонки из ``calculate_strategy_returns``.
        ``metrics`` — словарь, возвращаемый ``metrics.summarize_performance``.
    """
    if initial_capital <= 0:
        raise ValueError(f"initial_capital должен быть > 0, получено {initial_capital}.")

    realized = calculate_strategy_returns(
        weights, asset_returns,
        transaction_cost=transaction_cost,
        weight_lag=weight_lag,
    )

    if initial_capital != 1.0:
        realized["equity_curve"] = realized["equity_curve"] * float(initial_capital)

    metrics_dict = _metrics.summarize_performance(
        returns=realized["net_return"],
        equity_curve=realized["equity_curve"],
        weights=weights.reindex(realized.index).fillna(0.0),
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
        initial_capital=float(initial_capital),
        name=strategy_name,
    )

    return {
        "strategy": strategy_name,
        "returns": realized,
        "metrics": metrics_dict,
        "weights": weights.reindex(realized.index).fillna(0.0),
    }


# ---------------------------------------------------------------------------
# 4. Серия baseline-прогонов
# ---------------------------------------------------------------------------

def run_baseline_backtests(
    returns: pd.DataFrame,
    strategies: Sequence[str],
    lookback: int,
    rebalance_frequency: int = 1,
    transaction_cost: float = 0.0,
    initial_capital: float = 1.0,
    weight_lag: int = 1,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    **strategy_kwargs: Any,
) -> Dict[str, Dict[str, Any]]:
    """Прогнать набор baseline-стратегий через ``baselines.generate_rolling_baseline_weights``.

    Все стратегии тестируются на одном и том же ``returns`` —
    каждая стратегия получает собственное rolling-окно весов,
    затем `run_single_backtest` применяет их с заданным ``weight_lag``.

    Parameters
    ----------
    returns:
        Wide-таблица доходностей ``date × ticker``.
    strategies:
        Список имён из ``baselines.SUPPORTED_STRATEGIES``.
    lookback, rebalance_frequency, **strategy_kwargs:
        Прокидываются в ``generate_rolling_baseline_weights``.
    """
    _check_dataframe("returns", returns)
    if not strategies:
        raise ValueError("strategies не должен быть пустым.")

    out: Dict[str, Dict[str, Any]] = {}
    for strat in strategies:
        if strat not in _baselines.SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Неизвестная стратегия '{strat}'. "
                f"Доступно: {_baselines.SUPPORTED_STRATEGIES}."
            )
        weights = _baselines.generate_rolling_baseline_weights(
            returns,
            strategy=strat,
            lookback=lookback,
            rebalance_frequency=rebalance_frequency,
            **strategy_kwargs,
        )
        out[strat] = run_single_backtest(
            weights=weights,
            asset_returns=returns,
            transaction_cost=transaction_cost,
            initial_capital=initial_capital,
            strategy_name=strat,
            weight_lag=weight_lag,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
        m = out[strat]["metrics"]
        logger.info(
            "%s: Sharpe=%.3f, Sortino=%.3f, MDD=%.3f, AnnRet=%.3f, AnnVol=%.3f",
            strat,
            float(m.get("Sharpe Ratio", float("nan"))),
            float(m.get("Sortino Ratio", float("nan"))),
            float(m.get("Max Drawdown", float("nan"))),
            float(m.get("Annualized Return", float("nan"))),
            float(m.get("Annualized Volatility", float("nan"))),
        )
    return out


# ---------------------------------------------------------------------------
# 5. Универсальная rolling-window схема (train/test)
# ---------------------------------------------------------------------------

def run_rolling_backtest(
    strategy_fn: StrategyFn,
    data: pd.DataFrame,
    train_window: int,
    test_window: int,
    step_size: int,
    transaction_cost: float = 0.0,
    initial_capital: float = 1.0,
    weight_lag: int = 1,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    strategy_name: str = "strategy",
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Универсальный rolling-window backtest с train/test split.

    Контракт ``strategy_fn``
    ------------------------
    ``strategy_fn(train, test, **kwargs) -> pd.DataFrame``

    - ``train``: ``data.iloc[start:start+train_window]`` — единственный
      источник информации для обучения / оценки параметров;
    - ``test``: ``data.iloc[start+train_window:start+train_window+test_window]``;
    - возвращает ``pd.DataFrame`` весов с индексом ``test.index`` и
      колонками-тикерами;
    - **обязан** не использовать ``test`` для обучения. Это контракт,
      который этот модуль не может проверить программно — он на
      совести caller'а.

    Returns
    -------
    list[dict]
        По одному результату на окно: ``{"window_id", "train_start",
        "train_end", "test_start", "test_end", "returns", "metrics", "weights"}``.

    Notes
    -----
    Параметр ``data`` интерпретируется одновременно как «мир» для
    срезки и как wide returns matrix для расчёта реализованных
    доходностей. Если это не подходит, используйте
    ``run_baseline_backtests`` или вручную ``run_single_backtest``.
    """
    _check_dataframe("data", data)
    if train_window < 2:
        raise ValueError(f"train_window должен быть >= 2, получено {train_window}.")
    if test_window < 1:
        raise ValueError(f"test_window должен быть >= 1, получено {test_window}.")
    if step_size < 1:
        raise ValueError(f"step_size должен быть >= 1, получено {step_size}.")

    n = len(data)
    results: List[Dict[str, Any]] = []
    window_id = 0
    start = 0
    while start + train_window + test_window <= n:
        train = data.iloc[start: start + train_window]
        test = data.iloc[start + train_window: start + train_window + test_window]

        weights = strategy_fn(train, test, **kwargs)
        if not isinstance(weights, pd.DataFrame):
            raise TypeError(
                f"strategy_fn должна возвращать pd.DataFrame, получено {type(weights).__name__}."
            )
        if not weights.index.equals(test.index):
            weights = weights.reindex(test.index)
        weights = weights.fillna(0.0)

        single = run_single_backtest(
            weights=weights,
            asset_returns=test,
            transaction_cost=transaction_cost,
            initial_capital=initial_capital,
            strategy_name=f"{strategy_name}@w{window_id}",
            weight_lag=weight_lag,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )

        results.append({
            "window_id": window_id,
            "train_start": train.index[0],
            "train_end": train.index[-1],
            "test_start": test.index[0],
            "test_end": test.index[-1],
            "returns": single["returns"],
            "metrics": single["metrics"],
            "weights": single["weights"],
        })
        window_id += 1
        start += step_size

    if not results:
        raise ValueError(
            "run_rolling_backtest: не удалось построить ни одного окна. "
            f"Данных: {n}, train_window={train_window}, test_window={test_window}."
        )
    logger.info("run_rolling_backtest: построено %d окон.", len(results))
    return results


# ---------------------------------------------------------------------------
# 6. Агрегация метрик
# ---------------------------------------------------------------------------

def aggregate_backtest_metrics(
    results: Union[Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
) -> pd.DataFrame:
    """Свести метрики стратегий или окон в единую таблицу.

    Поддерживает два формата:

    - ``dict`` ``{strategy_name: result_dict}`` — результат
      ``run_baseline_backtests``;
    - ``list[dict]`` — результат ``run_rolling_backtest``.

    Returns
    -------
    pd.DataFrame
        В первом случае — индексирован по стратегиям. Во втором —
        по ``window_id`` с дополнительными колонками
        ``train_start``, ``train_end``, ``test_start``, ``test_end``.
    """
    if isinstance(results, Mapping):
        rows = []
        for name, res in results.items():
            metrics = dict(res.get("metrics", {}))
            metrics.setdefault("Strategy", name)
            rows.append(metrics)
        df = pd.DataFrame(rows)
        if "Strategy" in df.columns:
            df = df.set_index("Strategy")
        return df

    if isinstance(results, Sequence):
        rows = []
        for r in results:
            metrics = dict(r.get("metrics", {}))
            metrics["window_id"] = r.get("window_id")
            metrics["train_start"] = r.get("train_start")
            metrics["train_end"] = r.get("train_end")
            metrics["test_start"] = r.get("test_start")
            metrics["test_end"] = r.get("test_end")
            rows.append(metrics)
        df = pd.DataFrame(rows)
        if "window_id" in df.columns:
            df = df.set_index("window_id")
        return df

    raise TypeError(
        f"aggregate_backtest_metrics: неподдерживаемый тип {type(results).__name__}."
    )


# ---------------------------------------------------------------------------
# 7. Сохранение результатов
# ---------------------------------------------------------------------------

def save_backtest_results(
    results: Union[Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
    output_dir: PathLike,
) -> None:
    """Сохранить агрегированные метрики, returns и weights по стратегиям.

    Создаёт ``output_dir`` при необходимости. Внутри:
    - ``metrics.csv`` — таблица из ``aggregate_backtest_metrics``;
    - ``returns/<strategy>.csv`` — DataFrame из ``calculate_strategy_returns``;
    - ``weights/<strategy>.csv`` — целевые веса.

    Для list-результата (rolling-окна) ``<strategy>`` имеет вид
    ``window_<id>``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "returns").mkdir(parents=True, exist_ok=True)
    (out / "weights").mkdir(parents=True, exist_ok=True)

    metrics_table = aggregate_backtest_metrics(results)
    metrics_table.to_csv(out / "metrics.csv")
    logger.info("Saved %s", out / "metrics.csv")

    if isinstance(results, Mapping):
        items = list(results.items())
    else:
        items = [(f"window_{r.get('window_id', i)}", r) for i, r in enumerate(results)]

    for name, res in items:
        safe_name = str(name).replace("/", "_").replace(" ", "_")
        ret_df = res.get("returns")
        if isinstance(ret_df, pd.DataFrame):
            ret_df.to_csv(out / "returns" / f"{safe_name}.csv")
        weights_df = res.get("weights")
        if isinstance(weights_df, pd.DataFrame):
            weights_df.to_csv(out / "weights" / f"{safe_name}.csv")
    logger.info("Backtest results saved to %s", out)


# ===========================================================================
# Sanity-check
# ===========================================================================

def _sanity_check() -> None:
    rng = np.random.default_rng(7)
    n_assets, n_days = 4, 250
    tickers = [f"asset_{i}" for i in range(n_assets)]
    dates = pd.bdate_range("2024-01-01", periods=n_days)

    long_df = pd.DataFrame({
        "date": np.tile(dates, n_assets),
        "ticker": np.repeat(tickers, n_days),
        "log_return": rng.normal(0.0005, 0.01, size=n_days * n_assets),
    })

    print("=== prepare_returns_matrix ===")
    rets = prepare_returns_matrix(long_df, return_col="log_return")
    assert rets.shape == (n_days, n_assets)
    assert list(rets.columns) == sorted(tickers)
    print(f"  OK: shape={rets.shape}, sorted_cols={list(rets.columns)}")

    print("\n=== calculate_strategy_returns: weight_lag=1, fixed eq weights ===")
    eq_w = pd.DataFrame(0.25, index=rets.index, columns=rets.columns)
    out = calculate_strategy_returns(eq_w, rets, transaction_cost=0.0005, weight_lag=1)
    assert {"gross_return", "turnover", "transaction_costs", "net_return", "equity_curve"} <= set(out.columns)
    first_day_gross = float(out["gross_return"].iloc[0])
    first_day_turn = float(out["turnover"].iloc[0])
    print(f"  first day: gross={first_day_gross:.6f} (expected 0 — weight_lag=1)")
    print(f"  first day turnover={first_day_turn:.6f} (expected 0 — virtual prev=0, used=0 after shift)")
    print(f"  second day turnover={float(out['turnover'].iloc[1]):.6f} (expected 1.0 — entry from cash)")

    print("\n=== Look-ahead audit ===")
    rets_corrupt = rets.copy()
    rets_corrupt.iloc[125:] = rets_corrupt.iloc[125:] * 1000
    out_corrupt = calculate_strategy_returns(eq_w, rets_corrupt, transaction_cost=0.0005, weight_lag=1)
    diff_before = float((out["net_return"].iloc[:125] - out_corrupt["net_return"].iloc[:125]).abs().max())
    diff_after = float((out["net_return"].iloc[125:] - out_corrupt["net_return"].iloc[125:]).abs().max())
    print(f"  diff[<125]={diff_before:.2e} (must be 0), diff[>=125]={diff_after:.2e} (must be > 0)")
    assert diff_before == 0.0, "look-ahead detected!"

    print("\n=== run_single_backtest ===")
    single = run_single_backtest(eq_w, rets, transaction_cost=0.0005,
                                 initial_capital=1.0, strategy_name="EW")
    assert set(single.keys()) == {"strategy", "returns", "metrics", "weights"}
    print(f"  Sharpe = {single['metrics']['Sharpe Ratio']:.3f}")
    print(f"  Final equity = {single['returns']['equity_curve'].iloc[-1]:.4f}")

    print("\n=== run_baseline_backtests ===")
    multi = run_baseline_backtests(
        rets,
        strategies=["equal_weight", "min_variance", "inverse_volatility"],
        lookback=60,
        rebalance_frequency=5,
        transaction_cost=0.0005,
    )
    assert set(multi.keys()) == {"equal_weight", "min_variance", "inverse_volatility"}

    print("\n=== aggregate_backtest_metrics (dict) ===")
    table = aggregate_backtest_metrics(multi)
    print(f"  shape={table.shape}, index={list(table.index)}")
    print(f"  columns sample: {list(table.columns)[:5]}")

    print("\n=== run_rolling_backtest ===")
    def my_strategy(train: pd.DataFrame, test: pd.DataFrame, **_kwargs: Any) -> pd.DataFrame:
        w = _baselines.minimum_variance_weights(train, long_only=True)
        return pd.DataFrame(
            np.tile(w.to_numpy(), (len(test), 1)),
            index=test.index, columns=w.index,
        )
    windows = run_rolling_backtest(
        my_strategy, rets,
        train_window=60, test_window=20, step_size=20,
        transaction_cost=0.0005,
    )
    print(f"  num windows = {len(windows)}")
    print(f"  window 0: {windows[0]['train_start'].date()} ... {windows[0]['test_end'].date()}")

    print("\n=== aggregate (list) ===")
    table_w = aggregate_backtest_metrics(windows)
    print(f"  shape={table_w.shape}; columns: {list(table_w.columns)[:5]}")

    print("\n=== save_backtest_results ===")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        save_backtest_results(multi, tmp)
        files = sorted(Path(tmp).rglob("*.csv"))
        print(f"  saved {len(files)} CSV files (metrics + returns + weights):")
        for f in files[:6]:
            print(f"    {f.relative_to(tmp)}")


if __name__ == "__main__":
    _sanity_check()
