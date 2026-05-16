"""Метрики оценки эффективности портфельных стратегий.

Модуль реализует риск-скорректированные метрики, используемые
в дипломной работе на тему «Методы оптимизации портфеля фьючерсов
с использованием глубокого обучения с подкреплением».

Особенности реализации
----------------------
1.  Все агрегатные метрики корректно обрабатывают NaN, пустые ряды
    и деление на ноль и возвращают ``0.0`` или ``np.nan`` вместо исключений.
2.  Аннуализация выполняется параметром ``periods_per_year`` (по умолчанию
    252 — стандарт для дневных рядов фьючерсов). Для обратной совместимости
    поддерживается алиас ``trading_days``.
3.  Sharpe и Sortino ratio вычисляются на per-period excess returns и
    масштабируются на ``sqrt(periods_per_year)``. На кумулятивных доходностях
    они **не считаются** — это распространённая ошибка, которой следует
    избегать в дипломном backtest.
4.  Maximum Drawdown вычисляется на equity curve (а не на returns
    напрямую) — чтобы метрика корректно отражала просадку капитала.
5.  Calmar Ratio = Annualized Return / |Maximum Drawdown|, где знаменатель
    взят по абсолютному значению.
6.  Все функции — pure: не модифицируют входные данные и не используют
    будущие наблюдения, поэтому пригодны для rolling-window backtesting.

Канонические сигнатуры зафиксированы под промт
``promts/code/05_metrics.md``; рядом сохранены тонкие алиасы для
существующих вызовов из ``src/rolling_backtest.py``, ``src/eda.py``
и ноутбуков.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

ArrayLike = Union[pd.Series, np.ndarray, list]
DEFAULT_PERIODS_PER_YEAR: int = 252


# ---------------------------------------------------------------------------
# Внутренние утилиты
# ---------------------------------------------------------------------------

def _to_clean_series(x: ArrayLike) -> pd.Series:
    """Привести вход к ``pd.Series`` без NaN.

    Используется как защитный слой: пользователи передают numpy-массивы,
    списки или серии с пропусками, а внутренние формулы ожидают чистый
    числовой ряд.
    """
    s = pd.Series(x).astype(float)
    return s.dropna()


def _resolve_periods(
    periods_per_year: Optional[int],
    trading_days: Optional[int],
) -> int:
    """Совместить новый ``periods_per_year`` и устаревший ``trading_days``.

    Если оба аргумента переданы и они различаются — приоритет у
    ``periods_per_year`` (канонический параметр), но мы не падаем.
    """
    if periods_per_year is not None:
        return int(periods_per_year)
    if trading_days is not None:
        return int(trading_days)
    return DEFAULT_PERIODS_PER_YEAR


def _resolve_rf(
    risk_free_rate: Optional[float],
    rf: Optional[float],
) -> float:
    """Совместить новый ``risk_free_rate`` и устаревший ``rf``."""
    if risk_free_rate is not None:
        return float(risk_free_rate)
    if rf is not None:
        return float(rf)
    return 0.0


# ---------------------------------------------------------------------------
# Базовые скалярные метрики
# ---------------------------------------------------------------------------

def cumulative_return(returns: ArrayLike) -> float:
    """Накопленная доходность ``prod(1 + r) - 1``."""
    r = _to_clean_series(returns)
    if r.empty:
        return 0.0
    return float((1.0 + r).prod() - 1.0)


def annualized_return(
    returns: ArrayLike,
    periods_per_year: Optional[int] = None,
    *,
    trading_days: Optional[int] = None,
) -> float:
    """Геометрически аннуализированная доходность.

    Формула: ``(prod(1+r))^(periods_per_year / n) - 1``.

    Защищённо обрабатывает катастрофические убытки: при отрицательной
    или нулевой совокупной стоимости портфеля возвращается ``-1.0``
    (полная потеря капитала), чтобы избежать NaN или комплексных чисел.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    r = _to_clean_series(returns)
    n = len(r)
    if n == 0:
        return 0.0
    total = float((1.0 + r).prod())
    if total <= 0.0:
        return -1.0
    return float(total ** (ppy / n) - 1.0)


def annualized_volatility(
    returns: ArrayLike,
    periods_per_year: Optional[int] = None,
    *,
    trading_days: Optional[int] = None,
) -> float:
    """Аннуализированная волатильность доходностей.

    Используется выборочная оценка стандартного отклонения с ddof=1
    и масштабирование на ``sqrt(periods_per_year)``.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    r = _to_clean_series(returns)
    if len(r) < 2:
        return 0.0
    sd = float(r.std(ddof=1))
    if sd == 0.0 or np.isnan(sd):
        return 0.0
    return float(sd * np.sqrt(ppy))


def sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    *,
    rf: Optional[float] = None,
    trading_days: Optional[int] = None,
) -> float:
    """Коэффициент Шарпа.

    Считается на per-period excess returns: ``(mean(excess) / std(excess))
    * sqrt(periods_per_year)``. Безрисковая ставка переводится из
    годовой в per-period линейным делением (стандартная аппроксимация
    для дневных рядов).
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    rf_annual = _resolve_rf(risk_free_rate, rf)
    r = _to_clean_series(returns)
    if len(r) < 2:
        return 0.0
    excess = r - rf_annual / ppy
    sd = float(excess.std(ddof=1))
    if sd == 0.0 or np.isnan(sd):
        return 0.0
    return float(excess.mean() / sd * np.sqrt(ppy))


def downside_deviation(
    returns: ArrayLike,
    mar: float = 0.0,
    periods_per_year: Optional[int] = None,
    *,
    trading_days: Optional[int] = None,
) -> float:
    """Аннуализированная downside deviation относительно MAR (minimum
    acceptable return).

    Используется в знаменателе Sortino ratio.

    Реализована каноническая формула Frank Sortino: усреднение
    квадратов *отрицательных* отклонений происходит по **полной**
    длине ряда (положительные периоды дают вклад 0), затем результат
    масштабируется на ``sqrt(periods_per_year)``.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    r = _to_clean_series(returns)
    if len(r) < 2:
        return 0.0
    diff = r - mar / ppy
    neg_sq = diff.clip(upper=0.0) ** 2
    msq = float(neg_sq.mean())
    if msq <= 0.0 or np.isnan(msq):
        return 0.0
    return float(np.sqrt(msq) * np.sqrt(ppy))


def sortino_ratio(
    returns: ArrayLike,
    risk_free_rate: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    *,
    rf: Optional[float] = None,
    trading_days: Optional[int] = None,
) -> float:
    """Коэффициент Сортино.

    Числитель: аннуализированный средний excess return.
    Знаменатель: аннуализированная downside deviation.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    rf_annual = _resolve_rf(risk_free_rate, rf)
    r = _to_clean_series(returns)
    if len(r) < 2:
        return 0.0
    dd = downside_deviation(r, rf_annual, periods_per_year=ppy)
    if dd == 0.0 or np.isnan(dd):
        return 0.0
    excess_ann = float((r - rf_annual / ppy).mean() * ppy)
    return float(excess_ann / dd)


# ---------------------------------------------------------------------------
# Equity curve и просадки
# ---------------------------------------------------------------------------

def equity_curve(
    returns: ArrayLike,
    initial_capital: float = 1_000_000.0,
) -> pd.Series:
    """Построить equity curve из ряда per-period доходностей.

    ``equity_t = initial_capital * prod_{i<=t}(1 + r_i)``.
    """
    r = _to_clean_series(returns)
    if r.empty:
        return pd.Series([initial_capital], name="equity")
    eq = (1.0 + r).cumprod() * float(initial_capital)
    eq.name = "equity"
    return eq


def drawdown_curve(returns: ArrayLike) -> pd.Series:
    """Кривая drawdown'ов в долях капитала: ``equity / cummax(equity) - 1``.

    Считается из ряда доходностей (без явной передачи капитала),
    чтобы значения не зависели от ``initial_capital``.
    """
    r = _to_clean_series(returns)
    if r.empty:
        return pd.Series(dtype=float, name="drawdown")
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    dd.name = "drawdown"
    return dd


def max_drawdown(equity_curve: ArrayLike) -> float:
    """Максимальная просадка по equity curve.

    Параметр ``equity_curve`` должен быть рядом стоимости портфеля
    (а не доходностей). Возвращается **отрицательное** значение
    (или 0 для возрастающей кривой).
    """
    s = _to_clean_series(equity_curve)
    if s.empty:
        return 0.0
    cummax = s.cummax()
    cummax = cummax.replace(0.0, np.nan)
    dd = s / cummax - 1.0
    dd = dd.dropna()
    if dd.empty:
        return 0.0
    return float(dd.min())


def calmar_ratio(
    returns: ArrayLike,
    equity_curve: Optional[ArrayLike] = None,
    periods_per_year: Optional[int] = None,
    *,
    trading_days: Optional[int] = None,
) -> float:
    """Коэффициент Кальмара = Annualized Return / |Maximum Drawdown|.

    Если ``equity_curve`` не передан, он будет построен из ``returns``
    при помощи ``equity_curve(returns)`` — это удобно для быстрых
    вызовов и совместимо с прежним API.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    ann_ret = annualized_return(returns, periods_per_year=ppy)
    eq = equity_curve if equity_curve is not None else (1.0 + _to_clean_series(returns)).cumprod()
    mdd = max_drawdown(eq)
    if mdd == 0.0 or np.isnan(mdd):
        return 0.0
    return float(ann_ret / abs(mdd))


# ---------------------------------------------------------------------------
# Дополнительные диагностические метрики
# ---------------------------------------------------------------------------

def win_rate(returns: ArrayLike) -> float:
    """Доля периодов с положительной доходностью."""
    r = _to_clean_series(returns)
    if r.empty:
        return 0.0
    return float((r > 0).mean())


def turnover(weights: pd.DataFrame) -> float:
    """Средний дневной оборот портфеля.

    Определение: ``mean_t( sum_i |w_{t,i} - w_{t-1,i}| )``.
    Для статической стратегии (Buy-and-Hold) метрика равна нулю.
    """
    if weights is None:
        return float("nan")
    w = pd.DataFrame(weights).copy().fillna(0.0)
    if len(w) < 2:
        return 0.0
    dw = w.diff().abs().sum(axis=1)
    return float(dw.dropna().mean())


def transaction_costs(weights: pd.DataFrame, tc_bps: float = 5.0) -> float:
    """Совокупные транзакционные издержки за весь период (доля капитала).

    ``tc_bps`` — комиссия в базисных пунктах (1 bps = 0.0001) на единицу
    оборота. По умолчанию 5 bps в соответствии с конфигурацией проекта.
    """
    if weights is None:
        return float("nan")
    w = pd.DataFrame(weights).copy().fillna(0.0)
    if len(w) < 2:
        return 0.0
    dw = w.diff().abs().sum(axis=1).dropna()
    return float(dw.sum() * tc_bps / 1e4)


def rolling_sharpe(
    returns: ArrayLike,
    window: int = 63,
    periods_per_year: Optional[int] = None,
    *,
    trading_days: Optional[int] = None,
) -> pd.Series:
    """Скользящий Sharpe ratio с окном ``window`` (по умолчанию 63 ≈ квартал).

    Ноль стандартных отклонений в окне даёт NaN, чтобы не получить
    деление на ноль.
    """
    ppy = _resolve_periods(periods_per_year, trading_days)
    r = _to_clean_series(returns)
    if r.empty:
        return pd.Series(dtype=float)
    mu = r.rolling(window).mean()
    sd = r.rolling(window).std(ddof=1).replace(0.0, np.nan)
    out = (mu / sd) * np.sqrt(ppy)
    out.name = "rolling_sharpe"
    return out


# ---------------------------------------------------------------------------
# Сводные таблицы
# ---------------------------------------------------------------------------

def summarize_performance(
    returns: ArrayLike,
    equity_curve: Optional[ArrayLike] = None,
    weights: Optional[pd.DataFrame] = None,
    *,
    periods_per_year: int = DEFAULT_PERIODS_PER_YEAR,
    risk_free_rate: float = 0.0,
    initial_capital: float = 1_000_000.0,
    tc_bps: float = 5.0,
    name: str = "strategy",
) -> Dict[str, Any]:
    """Свод ключевых метрик стратегии в виде словаря.

    Канонический выход (соответствует ``promts/code/05_metrics.md``):
    словарь с одинарной записью на стратегию. Используйте
    ``performance_summary`` для возврата ``pd.DataFrame``.
    """
    r = _to_clean_series(returns)
    if equity_curve is None:
        eq = (1.0 + r).cumprod() * float(initial_capital)
        eq.name = "equity"
    else:
        eq = pd.Series(equity_curve).astype(float).dropna()

    summary: Dict[str, Any] = {
        "Strategy": name,
        "N Periods": int(len(r)),
        "Total Return": cumulative_return(r),
        "Annualized Return": annualized_return(r, periods_per_year=periods_per_year),
        "Annualized Volatility": annualized_volatility(r, periods_per_year=periods_per_year),
        "Sharpe Ratio": sharpe_ratio(
            r, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
        ),
        "Sortino Ratio": sortino_ratio(
            r, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year
        ),
        "Max Drawdown": max_drawdown(eq),
        "Calmar Ratio": calmar_ratio(r, eq, periods_per_year=periods_per_year),
        "Win Rate": win_rate(r),
        "Turnover": turnover(weights) if weights is not None else float("nan"),
        "Transaction Costs": (
            transaction_costs(weights, tc_bps) if weights is not None else float("nan")
        ),
        "Final Portfolio Value": float(eq.iloc[-1]) if len(eq) else float(initial_capital),
    }
    return summary


def performance_summary(
    returns: ArrayLike,
    weights: Optional[pd.DataFrame] = None,
    trading_days: int = DEFAULT_PERIODS_PER_YEAR,
    initial_capital: float = 1_000_000.0,
    tc_bps: float = 5.0,
    name: str = "strategy",
) -> pd.DataFrame:
    """Обратносовместимая обёртка: возвращает ``pd.DataFrame`` из одной строки.

    Используется в ``src/rolling_backtest.py`` и ноутбуках. Внутри
    делегирует ``summarize_performance``.
    """
    summary = summarize_performance(
        returns=returns,
        equity_curve=None,
        weights=weights,
        periods_per_year=trading_days,
        risk_free_rate=0.0,
        initial_capital=initial_capital,
        tc_bps=tc_bps,
        name=name,
    )
    return pd.DataFrame([summary])


# ---------------------------------------------------------------------------
# Демо / smoke-test
# ---------------------------------------------------------------------------

def _demo() -> None:
    rng = np.random.default_rng(42)
    n_periods = 252 * 3
    demo_rets = pd.Series(
        rng.normal(loc=0.0006, scale=0.012, size=n_periods),
        index=pd.bdate_range("2020-01-01", periods=n_periods),
        name="strategy_returns",
    )
    demo_eq = equity_curve(demo_rets, initial_capital=1_000_000.0)

    n_assets = 5
    demo_weights = pd.DataFrame(
        rng.dirichlet(np.ones(n_assets), size=n_periods),
        index=demo_rets.index,
        columns=[f"asset_{i}" for i in range(n_assets)],
    )

    demo_summary = summarize_performance(
        returns=demo_rets,
        equity_curve=demo_eq,
        weights=demo_weights,
        periods_per_year=252,
        risk_free_rate=0.0,
        initial_capital=1_000_000.0,
        tc_bps=5.0,
        name="synthetic_demo",
    )

    print("=== Synthetic strategy: performance summary ===")
    for key, value in demo_summary.items():
        if isinstance(value, float):
            print(f"  {key:<25s} {value:,.6f}")
        else:
            print(f"  {key:<25s} {value}")

    edge_zero = sharpe_ratio(np.zeros(50))
    edge_nan = sharpe_ratio([np.nan, np.nan, np.nan])
    edge_short = sharpe_ratio([0.01])
    print("\n=== Edge cases (Sharpe should be 0.0) ===")
    print(f"  zeros        -> {edge_zero}")
    print(f"  all NaN      -> {edge_nan}")
    print(f"  single point -> {edge_short}")


if __name__ == "__main__":
    _demo()
