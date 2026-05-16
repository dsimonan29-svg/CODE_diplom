"""Benchmark-стратегии для портфеля фьючерсов.

Контракт модуля
---------------
Функции этого модуля **возвращают только веса портфеля**
(``pd.Series`` для одного окна или ``pd.DataFrame`` для серии дат).
Никаких реализованных доходностей, P&L и транзакционных издержек.
Применение весов к доходностям — зона ``src/backtest.py``.

Состав
------
Single-window (на одном train-окне):
- ``minimum_variance_weights``
- ``mean_variance_weights``
- ``risk_parity_weights``
- ``inverse_volatility_weights``

Date-grid (статические или rolling):
- ``equal_weight_weights``
- ``buy_and_hold_weights``
- ``generate_rolling_baseline_weights``

Главные инварианты
------------------
- Никакого look-ahead bias: rolling-функции на дате t используют
  только ``returns.iloc[t-lookback:t]`` (строго прошлое, исключая t).
- Все ковариации регуляризуются ``ridge`` на диагонали для устойчивости.
- При сбое оптимизации — fallback на ``inverse_volatility`` или
  на equal weight, с явным WARNING в лог.
- ``NaN``/``inf`` в ``returns_window`` явно вычищаются перед оптимизацией.

Совместимость
-------------
Существующий ``src/benchmarks.py`` (со ``StrategyResult`` и
встроенным backtest'ом) намеренно НЕ трогается — он используется
``rolling_backtest.py`` и тестами. Этот модуль — новый канонический API.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .utils import get_logger

logger = get_logger("baselines")

DateIndex = Union[pd.DatetimeIndex, pd.Index, Sequence[pd.Timestamp], Sequence[Any]]
WeightsLike = Union[pd.Series, Mapping[str, float], None]

#: Стратегии, поддерживаемые ``generate_rolling_baseline_weights``.
SUPPORTED_STRATEGIES = (
    "equal_weight",
    "buy_and_hold",
    "min_variance",
    "mean_variance",
    "risk_parity",
    "inverse_volatility",
)


# ---------------------------------------------------------------------------
# Внутренние утилиты
# ---------------------------------------------------------------------------

def _validate_returns_window(returns_window: pd.DataFrame, name: str = "returns_window") -> pd.DataFrame:
    """Очистить ``returns_window`` от NaN/inf и проверить базовые свойства."""
    if not isinstance(returns_window, pd.DataFrame):
        raise TypeError(f"{name} должен быть pd.DataFrame, получено {type(returns_window).__name__}.")
    if returns_window.empty:
        raise ValueError(f"{name} пустой.")
    if returns_window.shape[1] == 0:
        raise ValueError(f"{name} не содержит колонок.")

    cleaned = returns_window.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if cleaned.empty:
        raise ValueError(
            f"{name}: после удаления NaN/inf не осталось строк "
            f"({len(returns_window)} -> 0). Проверьте качество данных."
        )
    if len(cleaned) < max(2, returns_window.shape[1]):
        logger.warning(
            "%s: число валидных строк (%d) меньше числа активов (%d) — "
            "оценка ковариации будет нестабильной.",
            name, len(cleaned), returns_window.shape[1],
        )
    return cleaned


def _ridge_covariance(returns_window: pd.DataFrame, ridge: float) -> np.ndarray:
    """Ковариационная матрица + ridge на диагонали (для устойчивости)."""
    cov = returns_window.cov().to_numpy()
    cov = (cov + cov.T) / 2.0
    cov = cov + float(ridge) * np.eye(cov.shape[0])
    return cov


def _equal_weight_array(n: int) -> np.ndarray:
    return np.ones(n) / n


@contextmanager
def _silenced_slsqp_clipping():
    """Заглушить шумные SLSQP-предупреждения о клиппинге к границам.

    SLSQP во время line-search регулярно «вылезает» за bounds и затем
    клипается — это нормальное поведение, не влияющее на финальный
    результат. Реальные ошибки сходимости мы ловим через ``res.success``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Values in x were outside bounds.*",
            category=RuntimeWarning,
        )
        yield


def _normalize_to_series(
    weights: np.ndarray,
    tickers: Sequence[str],
    long_only: bool,
    max_leverage: float,
) -> pd.Series:
    """Нормировать веса согласно режиму и обернуть в Series."""
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all():
        logger.warning("Получены не финитные веса (%s) — заменяю на equal weight.", w)
        w = _equal_weight_array(len(w))
    if long_only:
        w = np.clip(w, 0.0, None)
        s = w.sum()
        w = w / s if s > 0 else _equal_weight_array(len(w))
    else:
        gross = np.abs(w).sum()
        if gross > max_leverage and gross > 0:
            w = w * (max_leverage / gross)
    return pd.Series(w, index=list(tickers), name="weight")


# ---------------------------------------------------------------------------
# 1. Equal weight
# ---------------------------------------------------------------------------

def equal_weight_weights(
    dates: DateIndex,
    tickers: Sequence[str],
    long_only: bool = True,
) -> pd.DataFrame:
    """Равные веса ``1/n`` на всём горизонте.

    Returns
    -------
    pd.DataFrame
        Индекс — даты, колонки — ``tickers``. Каждая строка одинакова и
        равна ``1/n``. Сумма весов в строке = 1.
    """
    if len(tickers) == 0:
        raise ValueError("tickers не должен быть пустым.")
    if not long_only:
        logger.info("equal_weight_weights: long_only=False, но 1/n всегда >= 0 — режим не влияет.")

    n = len(tickers)
    idx = pd.Index(list(dates), name="date")
    arr = np.full((len(idx), n), 1.0 / n, dtype=float)
    return pd.DataFrame(arr, index=idx, columns=list(tickers))


# ---------------------------------------------------------------------------
# 2. Buy-and-hold (статическое целевое распределение)
# ---------------------------------------------------------------------------

def buy_and_hold_weights(
    dates: DateIndex,
    initial_weights: WeightsLike = None,
    tickers: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Статические целевые веса на всём периоде.

    Если ``initial_weights`` не задан — используются равные ``1/n``.
    Это **target weights**, а не drift weights реализованного buy-and-hold.
    Реализованный drift вычисляется в ``backtest.py`` на основе этих
    целевых весов и фактических доходностей.

    Parameters
    ----------
    dates:
        Индекс дат, для которых надо вернуть таблицу весов.
    initial_weights:
        ``pd.Series``, dict или ``None``. Если задан — определяет порядок
        и значения весов. Если ``None`` — нужен ``tickers``, чтобы
        построить equal weight.
    tickers:
        Используется, если ``initial_weights`` не задан.
    """
    if initial_weights is None:
        if not tickers:
            raise ValueError(
                "buy_and_hold_weights: либо initial_weights, либо tickers должны быть заданы."
            )
        w = pd.Series(1.0 / len(tickers), index=list(tickers), name="weight")
    else:
        if isinstance(initial_weights, Mapping) and not isinstance(initial_weights, pd.Series):
            w = pd.Series(initial_weights, dtype=float)
        else:
            w = pd.Series(initial_weights).astype(float)
        if not np.isfinite(w.to_numpy()).all():
            raise ValueError("initial_weights содержит NaN/inf.")
        if w.sum() == 0:
            raise ValueError("initial_weights суммарно равны нулю.")

    idx = pd.Index(list(dates), name="date")
    out = pd.DataFrame(
        np.tile(w.to_numpy(), (len(idx), 1)),
        index=idx,
        columns=list(w.index),
    )
    return out


# ---------------------------------------------------------------------------
# 3-4. Минимизация дисперсии и mean-variance
# ---------------------------------------------------------------------------

def _solve_quadratic_objective(
    objective_grad: Optional[Any],
    objective: Any,
    n: int,
    long_only: bool,
    max_leverage: float,
    max_iter: int = 500,
) -> np.ndarray:
    """Универсальный SLSQP-оптимизатор с базовыми портфельными ограничениями.

    Возвращает ``np.ones(n)/n`` при недоступности scipy или сбое.
    """
    try:
        from scipy.optimize import minimize  # type: ignore
    except ImportError:
        logger.warning("scipy не установлен — fallback на equal weight.")
        return _equal_weight_array(n)

    x0 = _equal_weight_array(n)
    if long_only:
        bnds = [(0.0, max_leverage)] * n
    else:
        bnds = [(-max_leverage, max_leverage)] * n

    cons: List[Dict[str, Any]] = [{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}]
    if not long_only:
        cons.append({
            "type": "ineq",
            "fun": lambda w: float(max_leverage - np.abs(w).sum()),
        })

    with _silenced_slsqp_clipping():
        res = minimize(
            objective, x0,
            jac=objective_grad,
            method="SLSQP",
            bounds=bnds,
            constraints=cons,
            options={"maxiter": max_iter, "ftol": 1e-9},
        )
    if not res.success or not np.isfinite(res.x).all():
        logger.warning("SLSQP не сошёлся: %s — fallback на equal weight.", res.message)
        return _equal_weight_array(n)
    return np.asarray(res.x, dtype=float)


def minimum_variance_weights(
    returns_window: pd.DataFrame,
    long_only: bool = True,
    max_leverage: float = 1.0,
    ridge: float = 1e-6,
) -> pd.Series:
    """Веса портфеля минимальной дисперсии на одном train-окне.

    Минимизация ``w.T @ Cov @ w`` при ``sum(w)=1`` и:
    - ``long_only=True``  — ``w_i >= 0`` (gross = 1);
    - ``long_only=False`` — ``-max_leverage <= w_i <= max_leverage``,
      ``sum(|w|) <= max_leverage``.
    """
    cleaned = _validate_returns_window(returns_window, "returns_window")
    cov = _ridge_covariance(cleaned, ridge)
    n = cov.shape[0]

    def obj(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def obj_grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * cov @ w

    raw = _solve_quadratic_objective(obj_grad, obj, n, long_only, max_leverage)
    return _normalize_to_series(raw, list(cleaned.columns), long_only, max_leverage)


def mean_variance_weights(
    returns_window: pd.DataFrame,
    risk_aversion: float = 1.0,
    long_only: bool = True,
    max_leverage: float = 1.0,
    ridge: float = 1e-6,
) -> pd.Series:
    """Mean-Variance Optimization (Markowitz) на одном train-окне.

    Целевая функция: ``min  -mu.T @ w + risk_aversion * w.T @ Cov @ w``.
    ``mu`` и ``Cov`` оцениваются по ``returns_window`` — это значит,
    тестовые данные не используются (см. контракт ``backtest.py``).
    """
    if risk_aversion <= 0:
        raise ValueError(f"risk_aversion должен быть > 0, получено {risk_aversion}.")
    cleaned = _validate_returns_window(returns_window, "returns_window")
    cov = _ridge_covariance(cleaned, ridge)
    mu = cleaned.mean(axis=0).to_numpy()
    n = cov.shape[0]

    def obj(w: np.ndarray) -> float:
        return float(-mu @ w + risk_aversion * (w @ cov @ w))

    def obj_grad(w: np.ndarray) -> np.ndarray:
        return -mu + 2.0 * risk_aversion * (cov @ w)

    raw = _solve_quadratic_objective(obj_grad, obj, n, long_only, max_leverage)
    return _normalize_to_series(raw, list(cleaned.columns), long_only, max_leverage)


# ---------------------------------------------------------------------------
# 5. Risk parity
# ---------------------------------------------------------------------------

def _risk_parity_objective(w: np.ndarray, cov: np.ndarray) -> float:
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        return 1e6
    rc = w * (cov @ w) / np.sqrt(port_var)
    rc_total = rc.sum()
    if rc_total <= 0:
        return 1e6
    rc_norm = rc / rc_total
    target = 1.0 / len(w)
    return float(np.sum((rc_norm - target) ** 2))


def risk_parity_weights(
    returns_window: pd.DataFrame,
    long_only: bool = True,
    ridge: float = 1e-6,
    max_iter: int = 1000,
) -> pd.Series:
    """Long-only приближённый risk parity.

    Минимизирует ``sum_i (rc_i - 1/n)^2``, где ``rc_i = w_i * (Cov @ w)_i``
    — risk contribution актива ``i``. Если scipy недоступен или
    оптимизация не сходится — fallback на ``inverse_volatility_weights``.

    Long-short режим в risk parity концептуально неоднозначен; функция
    предупреждает в лог и интерпретирует ``long_only=False`` как
    fallback к equal weight.
    """
    cleaned = _validate_returns_window(returns_window, "returns_window")
    cov = _ridge_covariance(cleaned, ridge)
    n = cov.shape[0]

    if not long_only:
        logger.warning(
            "risk_parity_weights: long_only=False не имеет канонической интерпретации, "
            "возвращаю equal weight."
        )
        return _normalize_to_series(_equal_weight_array(n), list(cleaned.columns),
                                    long_only=False, max_leverage=1.0)

    try:
        from scipy.optimize import minimize  # type: ignore
    except ImportError:
        logger.warning("scipy не установлен — fallback на inverse volatility.")
        return inverse_volatility_weights(returns_window)

    x0 = _equal_weight_array(n)
    bnds = [(1e-6, 1.0)] * n
    cons = ({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},)
    with _silenced_slsqp_clipping():
        res = minimize(
            _risk_parity_objective, x0, args=(cov,),
            method="SLSQP", bounds=bnds, constraints=cons,
            options={"maxiter": int(max_iter), "ftol": 1e-10},
        )
    if not res.success or not np.isfinite(res.x).all():
        logger.warning("risk_parity SLSQP не сошёлся (%s) — fallback на inverse volatility.",
                       res.message)
        return inverse_volatility_weights(returns_window)
    return _normalize_to_series(res.x, list(cleaned.columns),
                                long_only=True, max_leverage=1.0)


# ---------------------------------------------------------------------------
# 6. Inverse volatility
# ---------------------------------------------------------------------------

def inverse_volatility_weights(returns_window: pd.DataFrame) -> pd.Series:
    """Веса обратно пропорциональны волатильности (long-only).

    Используется как самостоятельный benchmark и как fallback для
    risk parity при сбое оптимизации.
    """
    cleaned = _validate_returns_window(returns_window, "returns_window")
    vol = cleaned.std(axis=0, ddof=1)
    vol = vol.replace(0.0, np.nan)
    if vol.isna().all():
        n = len(cleaned.columns)
        logger.warning("inverse_volatility_weights: все волатильности нулевые — equal weight.")
        return pd.Series(_equal_weight_array(n), index=cleaned.columns, name="weight")
    inv = 1.0 / vol
    inv = inv.fillna(0.0)
    s = inv.sum()
    if s <= 0:
        n = len(cleaned.columns)
        return pd.Series(_equal_weight_array(n), index=cleaned.columns, name="weight")
    return (inv / s).rename("weight")


# ---------------------------------------------------------------------------
# 7. Rolling-генератор
# ---------------------------------------------------------------------------

def _strategy_dispatch(
    strategy: str,
    window: pd.DataFrame,
    tickers: Sequence[str],
    kwargs: Dict[str, Any],
) -> pd.Series:
    """Унифицированный диспетчер стратегий для одного окна."""
    if strategy == "equal_weight":
        n = len(tickers)
        return pd.Series(_equal_weight_array(n), index=list(tickers), name="weight")
    if strategy == "buy_and_hold":
        init = kwargs.get("initial_weights")
        if init is None:
            n = len(tickers)
            return pd.Series(_equal_weight_array(n), index=list(tickers), name="weight")
        w = pd.Series(init, dtype=float).reindex(list(tickers)).fillna(0.0)
        s = w.sum()
        return (w / s).rename("weight") if s != 0 else pd.Series(
            _equal_weight_array(len(tickers)), index=list(tickers), name="weight"
        )
    if strategy == "min_variance":
        return minimum_variance_weights(
            window,
            long_only=kwargs.get("long_only", True),
            max_leverage=kwargs.get("max_leverage", 1.0),
            ridge=kwargs.get("ridge", 1e-6),
        )
    if strategy == "mean_variance":
        return mean_variance_weights(
            window,
            risk_aversion=kwargs.get("risk_aversion", 1.0),
            long_only=kwargs.get("long_only", True),
            max_leverage=kwargs.get("max_leverage", 1.0),
            ridge=kwargs.get("ridge", 1e-6),
        )
    if strategy == "risk_parity":
        return risk_parity_weights(
            window,
            long_only=kwargs.get("long_only", True),
            ridge=kwargs.get("ridge", 1e-6),
            max_iter=kwargs.get("max_iter", 1000),
        )
    if strategy == "inverse_volatility":
        return inverse_volatility_weights(window)
    raise ValueError(
        f"Неизвестная стратегия '{strategy}'. Допустимо: {SUPPORTED_STRATEGIES}."
    )


def generate_rolling_baseline_weights(
    returns: pd.DataFrame,
    strategy: str,
    lookback: int,
    rebalance_frequency: int = 1,
    **kwargs: Any,
) -> pd.DataFrame:
    """Сгенерировать rolling-веса для baseline-стратегии.

    На каждой дате-ребалансировке ``t`` оптимизатор получает
    ``returns.iloc[t-lookback:t]`` (строго прошлые наблюдения, ``t``
    исключена). Полученные веса затем удерживаются до следующей
    ребалансировки и применяются к будущим доходностям в backtest'е.

    Parameters
    ----------
    returns:
        ``DataFrame`` с дневными доходностями: индекс = даты,
        колонки = тикеры.
    strategy:
        Один из ``SUPPORTED_STRATEGIES``.
    lookback:
        Число прошлых наблюдений в train-окне.
    rebalance_frequency:
        Раз в сколько дней пересчитываем веса. Для ``daily`` = 1.
    **kwargs:
        Прокидываются в стратегию (``long_only``, ``max_leverage``,
        ``ridge``, ``risk_aversion``, ``initial_weights``, ...).

    Returns
    -------
    pd.DataFrame
        Индекс = ``returns.index``, колонки = ``returns.columns``.
        До накопления первого окна (``i < lookback``) — строки заполнены
        equal weight (как нейтральная инициализация); веса для дня ``i``
        используют только ``returns.iloc[i-lookback:i]``.
    """
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"Неизвестная стратегия '{strategy}'. Допустимо: {SUPPORTED_STRATEGIES}."
        )
    if lookback <= 1:
        raise ValueError(f"lookback должен быть > 1, получено {lookback}.")
    if rebalance_frequency < 1:
        raise ValueError(f"rebalance_frequency должен быть >= 1, получено {rebalance_frequency}.")
    if not isinstance(returns, pd.DataFrame) or returns.empty:
        raise ValueError("returns должен быть непустым pd.DataFrame.")

    tickers = list(returns.columns)
    n = len(tickers)
    weights = pd.DataFrame(0.0, index=returns.index, columns=tickers)
    current = _equal_weight_array(n)
    n_failures = 0

    for i in range(len(returns)):
        if i >= lookback and (i - lookback) % rebalance_frequency == 0:
            past = returns.iloc[i - lookback: i]
            try:
                w_series = _strategy_dispatch(strategy, past, tickers, kwargs)
                w_series = w_series.reindex(tickers).fillna(0.0)
                vals = w_series.to_numpy(dtype=float)
                if not np.isfinite(vals).all():
                    raise ValueError("non-finite weights from strategy")
                current = vals
            except Exception as exc:  # noqa: BLE001
                n_failures += 1
                logger.warning(
                    "rolling baseline %s @ index=%d: %s — оставляю предыдущие веса.",
                    strategy, i, exc,
                )
        weights.iloc[i] = current

    if n_failures > 0:
        logger.warning(
            "generate_rolling_baseline_weights(%s): было %d сбоев оптимизации.",
            strategy, n_failures,
        )

    if not np.isfinite(weights.to_numpy()).all():
        raise RuntimeError(
            f"generate_rolling_baseline_weights({strategy}): итоговые веса содержат NaN/inf."
        )
    return weights


# ===========================================================================
# Sanity-check
# ===========================================================================

def _sanity_check() -> None:
    rng = np.random.default_rng(42)
    n_assets = 4
    n_days = 250
    tickers = [f"asset_{i}" for i in range(n_assets)]
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    returns = pd.DataFrame(
        rng.normal(0.0005, 0.012, size=(n_days, n_assets)),
        index=dates, columns=tickers,
    )

    print("=== equal_weight_weights ===")
    eq = equal_weight_weights(dates, tickers)
    assert eq.shape == (n_days, n_assets)
    assert np.allclose(eq.sum(axis=1).to_numpy(), 1.0)
    assert (eq.iloc[0].to_numpy() == 0.25).all()
    print(f"  OK: shape={eq.shape}, row sum=1, weights=1/n")

    print("\n=== buy_and_hold_weights (default = equal) ===")
    bh = buy_and_hold_weights(dates, tickers=tickers)
    assert (bh.diff().dropna() == 0).all().all(), "buy-and-hold веса должны быть статичны."
    print(f"  OK: статика подтверждена, диффы по строкам = 0.")

    print("\n=== buy_and_hold_weights (custom) ===")
    custom = pd.Series([0.5, 0.3, 0.15, 0.05], index=tickers)
    bh2 = buy_and_hold_weights(dates, initial_weights=custom)
    assert np.allclose(bh2.iloc[-1].to_numpy(), custom.to_numpy())
    print(f"  OK: финальная строка совпала с initial_weights.")

    print("\n=== minimum_variance_weights ===")
    w_mv = minimum_variance_weights(returns, long_only=True)
    assert (w_mv >= -1e-9).all() and abs(float(w_mv.sum()) - 1.0) < 1e-6
    print(f"  OK: long_only, sum={float(w_mv.sum()):.6f}, weights={w_mv.round(3).to_dict()}")

    w_ls = minimum_variance_weights(returns, long_only=False, max_leverage=1.5)
    print(f"  long-short: gross={float(w_ls.abs().sum()):.4f} (cap=1.5), net={float(w_ls.sum()):.4f}")

    print("\n=== mean_variance_weights ===")
    w_mvo = mean_variance_weights(returns, risk_aversion=1.0, long_only=True)
    assert (w_mvo >= -1e-9).all() and abs(float(w_mvo.sum()) - 1.0) < 1e-6
    print(f"  OK: weights={w_mvo.round(3).to_dict()}")

    print("\n=== risk_parity_weights ===")
    w_rp = risk_parity_weights(returns, long_only=True)
    assert (w_rp > 0).all() and abs(float(w_rp.sum()) - 1.0) < 1e-6
    print(f"  OK: weights={w_rp.round(3).to_dict()}")

    print("\n=== inverse_volatility_weights ===")
    w_iv = inverse_volatility_weights(returns)
    assert (w_iv > 0).all() and abs(float(w_iv.sum()) - 1.0) < 1e-9
    print(f"  OK: weights={w_iv.round(3).to_dict()}")

    print("\n=== generate_rolling_baseline_weights ===")
    for strat in SUPPORTED_STRATEGIES:
        w = generate_rolling_baseline_weights(returns, strat, lookback=60, rebalance_frequency=5)
        assert w.shape == returns.shape
        assert np.isfinite(w.to_numpy()).all(), f"{strat}: NaN/inf в весах."
        first_window = w.iloc[:60]
        constancy = (first_window.diff().abs().sum().sum())
        print(f"  {strat:<20s}: shape={w.shape}, init-row constant: {constancy < 1e-12}")


if __name__ == "__main__":
    _sanity_check()
