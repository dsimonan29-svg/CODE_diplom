"""Gymnasium-style среда для DRL-портфеля фьючерсов.

Контракт модуля
---------------
Принимает уже подготовленный panel-тензор признаков и матрицу
доходностей (как их отдают ``preprocessing.prepare_panel_data`` и
``backtest.prepare_returns_matrix``). Здесь не выполняется ни
загрузка данных, ни расчёт признаков, ни обучение агентов — это
**только** RL-окружение.

Временная ось (КРИТИЧНО — фиксируем явно)
-----------------------------------------
Пусть ``t = current_step``. На шаге ``t`` среда действует так:

1. ``observation_t = features[t - lookback : t]``
   (включает индексы ``t - lookback`` … ``t - 1``, **ИСКЛЮЧАЯ** ``t``).
   Никаких признаков, относящихся к моменту ``t`` или позже,
   агент не видит.
2. Агент выбирает ``action_t`` → среда декодирует в веса ``w_t``.
3. Реализованная доходность портфеля рассчитывается на дне ``t``:
   ``gross_return_t = w_t · returns[t]``.
   Ключевая инвариантность: ``returns[t]`` относится к движению
   с конца ``t-1`` до конца ``t``, а ``w_t`` зафиксированы по
   информации до ``t-1`` включительно. Никакой утечки будущего нет
   при условии, что входные ``features[k]`` не зависят от данных
   позже момента ``k`` — что гарантировано pipeline'ом
   ``preprocessing → features``.
4. ``current_step`` увеличивается на 1.

Контракт rewards
----------------
- ``reward_mode="return"``  → ``reward = net_return``;
- ``reward_mode="risk_adjusted"`` →
  ``reward = net_return - λ_vol · rolling_vol - λ_dd · |drawdown| - λ_tc · transaction_costs``.

Внимание: ``net_return = gross_return − transaction_costs`` уже
содержит вычет издержек. При ``λ_tc > 0`` транзакционные издержки
учитываются ДВАЖДЫ — это сделано специально по ТЗ
(сильнее штрафует turnover при reward shaping). Чтобы получить
«чистую» формулу без двойного учёта tc, передайте ``lambda_tc=0``.

Совместимость
-------------
Существующий ``src/portfolio_env.py`` (с другим API) остаётся как
есть и используется ``train_ppo.py``/``train_dqn.py``. Этот модуль
— новый канонический env под reproducible pipeline и главу 3
диплома.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore
    _GYM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _GYM_AVAILABLE = False
    gym = None  # type: ignore
    spaces = None  # type: ignore

from .utils import get_logger

logger = get_logger("futures_env")

ArrayLike = Union[np.ndarray, "pd.DataFrame"]
DateLike = Union[pd.DatetimeIndex, pd.Index, Sequence[Any], None]

VALID_ACTION_TYPES = ("continuous", "discrete")
VALID_REWARD_MODES = ("return", "risk_adjusted")


# ---------------------------------------------------------------------------
# Базовый класс
# ---------------------------------------------------------------------------

_BASE_CLASS = gym.Env if _GYM_AVAILABLE else object  # type: ignore


class FuturesPortfolioEnv(_BASE_CLASS):
    """Gymnasium-style среда для оптимизации портфеля фьючерсов.

    Parameters
    ----------
    features:
        Тензор признаков формы ``(n_dates, n_tickers, n_features)``.
        Каждое значение должно быть финитным; функция падает при NaN/inf.
    returns:
        Матрица доходностей формы ``(n_dates, n_tickers)`` или
        ``pd.DataFrame``. Передавать `log_return` или простые
        доходности — на усмотрение caller'а; контракт среды
        ``portfolio_value_{t+1} = portfolio_value_t · (1 + net_return_t)``.
    dates:
        Опциональная последовательность длины ``n_dates``. Используется
        в ``get_history()`` для индексации.
    tickers:
        Опциональная последовательность длины ``n_tickers``. По умолчанию
        ``["asset_0", ..., f"asset_{n-1}"]``.
    initial_capital:
        Начальный капитал. По умолчанию ``1.0`` (нормированная equity curve).
    transaction_cost:
        Стоимость в долях капитала на единицу turnover (например, ``5e-4``
        для 5 bps). По умолчанию ``0.0``.
    max_leverage:
        Верхний порог gross-leverage ``sum(|w_i|)``. Для long-only
        фактически совпадает с верхней границей суммы весов.
    lookback:
        Длина окна признаков в observation. Должна быть ``>= 1``.
        ``current_step`` стартует с ``lookback``.
    action_type:
        ``"continuous"`` (Box, рекомендуется для PPO) или ``"discrete"``
        (MultiDiscrete([3]*n), упрощённый decrease/hold/increase).
    reward_mode:
        ``"return"`` или ``"risk_adjusted"`` (см. модульный docstring).
    lambda_vol, lambda_dd, lambda_tc:
        Веса штрафных слагаемых для ``risk_adjusted``.
    allow_short:
        Если ``True`` — допускается короткий вес. ``long_only`` — отрицание.

    Notes
    -----
    Среда **не** выполняет обучение и не рассчитывает агрегатные
    backtest-таблицы (это ``backtest.py``).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        returns: ArrayLike,
        dates: DateLike = None,
        tickers: Optional[Sequence[str]] = None,
        initial_capital: float = 1.0,
        transaction_cost: float = 0.0,
        max_leverage: float = 1.0,
        lookback: int = 1,
        action_type: str = "continuous",
        reward_mode: str = "risk_adjusted",
        lambda_vol: float = 0.0,
        lambda_dd: float = 0.0,
        lambda_tc: float = 1.0,
        allow_short: bool = False,
        rolling_vol_window: int = 20,
        seed: Optional[int] = None,
    ) -> None:
        if not _GYM_AVAILABLE:
            raise ImportError(
                "gymnasium не установлен. Установите 'gymnasium', чтобы "
                "использовать FuturesPortfolioEnv."
            )
        super().__init__()

        self._validate_inputs(features, returns, lookback, action_type,
                              reward_mode, initial_capital, max_leverage,
                              transaction_cost)

        self.features: np.ndarray = features.astype(np.float32, copy=False)
        if isinstance(returns, pd.DataFrame):
            self._returns_df: Optional[pd.DataFrame] = returns
            self.returns: np.ndarray = returns.to_numpy(dtype=np.float64)
            if dates is None:
                dates = returns.index
            if tickers is None:
                tickers = list(returns.columns)
        else:
            self._returns_df = None
            self.returns = np.asarray(returns, dtype=np.float64)

        self.n_dates: int = self.features.shape[0]
        self.n_tickers: int = self.features.shape[1]
        self.n_features: int = self.features.shape[2]

        if self.returns.shape != (self.n_dates, self.n_tickers):
            raise ValueError(
                f"returns.shape={self.returns.shape} не совпадает с "
                f"features.shape[:2]=({self.n_dates}, {self.n_tickers})."
            )

        self.tickers: List[str] = (
            list(tickers) if tickers is not None
            else [f"asset_{i}" for i in range(self.n_tickers)]
        )
        if len(self.tickers) != self.n_tickers:
            raise ValueError(
                f"len(tickers)={len(self.tickers)} != n_tickers={self.n_tickers}."
            )

        self.dates: Optional[pd.DatetimeIndex] = (
            pd.DatetimeIndex(list(dates)) if dates is not None else None
        )
        if self.dates is not None and len(self.dates) != self.n_dates:
            raise ValueError(
                f"len(dates)={len(self.dates)} != n_dates={self.n_dates}."
            )

        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.max_leverage = float(max_leverage)
        self.lookback = int(lookback)
        self.action_type = action_type
        self.reward_mode = reward_mode
        self.lambda_vol = float(lambda_vol)
        self.lambda_dd = float(lambda_dd)
        self.lambda_tc = float(lambda_tc)
        self.allow_short = bool(allow_short)
        self.long_only: bool = not self.allow_short
        self.rolling_vol_window = int(rolling_vol_window)

        self._rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.lookback, self.n_tickers, self.n_features),
            dtype=np.float32,
        )
        if self.action_type == "continuous":
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.n_tickers,), dtype=np.float32,
            )
        else:
            self.action_space = spaces.MultiDiscrete([3] * self.n_tickers)

        self._t: int = self.lookback
        self._weights: np.ndarray = np.zeros(self.n_tickers, dtype=np.float64)
        self._equity: List[float] = [self.initial_capital]
        self._records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Валидация входов
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_inputs(
        features: np.ndarray,
        returns: ArrayLike,
        lookback: int,
        action_type: str,
        reward_mode: str,
        initial_capital: float,
        max_leverage: float,
        transaction_cost: float,
    ) -> None:
        if not isinstance(features, np.ndarray):
            raise TypeError(
                f"features должен быть np.ndarray, получено {type(features).__name__}."
            )
        if features.ndim != 3:
            raise ValueError(
                f"features должен иметь shape (n_dates, n_tickers, n_features), "
                f"получено ndim={features.ndim}."
            )
        if not np.isfinite(features).all():
            n_nan = int(np.isnan(features).sum())
            n_inf = int(np.isinf(features).sum())
            raise ValueError(
                f"features содержит NaN={n_nan} / inf={n_inf}. "
                "Очистите данные через preprocessing/features перед env."
            )
        if isinstance(returns, pd.DataFrame):
            ret_arr = returns.to_numpy()
        else:
            ret_arr = np.asarray(returns)
        if not np.isfinite(ret_arr).all():
            raise ValueError("returns содержит NaN/inf — очистите перед env.")

        if lookback < 1:
            raise ValueError(f"lookback должен быть >= 1, получено {lookback}.")
        if features.shape[0] <= lookback + 1:
            raise ValueError(
                f"Слишком короткая история: features.shape[0]={features.shape[0]} "
                f"<= lookback+1={lookback + 1}. Дайте больше данных."
            )
        if action_type not in VALID_ACTION_TYPES:
            raise ValueError(
                f"action_type='{action_type}' не поддерживается. "
                f"Допустимо: {VALID_ACTION_TYPES}."
            )
        if reward_mode not in VALID_REWARD_MODES:
            raise ValueError(
                f"reward_mode='{reward_mode}' не поддерживается. "
                f"Допустимо: {VALID_REWARD_MODES}."
            )
        if initial_capital <= 0:
            raise ValueError(f"initial_capital должен быть > 0, получено {initial_capital}.")
        if max_leverage <= 0:
            raise ValueError(f"max_leverage должен быть > 0, получено {max_leverage}.")
        if transaction_cost < 0:
            raise ValueError(
                f"transaction_cost должен быть >= 0, получено {transaction_cost}."
            )

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,  # noqa: ARG002
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Сбросить состояние и вернуть начальную observation."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._t = self.lookback
        if self.long_only:
            self._weights = np.zeros(self.n_tickers, dtype=np.float64)
        else:
            self._weights = np.zeros(self.n_tickers, dtype=np.float64)
        self._equity = [self.initial_capital]
        self._records = []

        obs = self._get_observation()
        info: Dict[str, Any] = {
            "current_step": self._t,
            "portfolio_value": float(self._equity[-1]),
            "weights": self._weights.copy(),
        }
        return obs, info

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Применить действие, обновить состояние и вернуть SARS'D."""
        if self._t >= self.n_dates:
            raise RuntimeError(
                "step() вызван после конца эпизода. Сначала reset()."
            )

        prev_w = self._weights.copy()
        new_w = self._action_to_weights(action, prev_w)

        r_t = self.returns[self._t]
        gross_return = float(np.dot(new_w, r_t))
        turnover = float(np.abs(new_w - prev_w).sum())
        tc = turnover * self.transaction_cost
        net_return = gross_return - tc

        new_equity = float(self._equity[-1] * (1.0 + net_return))
        self._equity.append(new_equity)

        record = {
            "step": int(self._t),
            "date": (self.dates[self._t] if self.dates is not None else self._t),
            "gross_return": gross_return,
            "turnover": turnover,
            "transaction_costs": tc,
            "net_return": net_return,
            "portfolio_value": new_equity,
            "weights": new_w.copy(),
        }
        self._records.append(record)
        self._weights = new_w

        reward = self._calculate_reward(net_return, tc)
        record["reward"] = float(reward)

        self._t += 1
        terminated = self._t >= self.n_dates
        truncated = False

        obs = self._get_observation() if not terminated else self._zero_observation()
        info: Dict[str, Any] = {
            "current_step": self._t,
            "portfolio_value": new_equity,
            "weights": new_w.copy(),
            "gross_return": gross_return,
            "net_return": net_return,
            "turnover": turnover,
            "transaction_costs": tc,
        }
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_observation(self) -> np.ndarray:
        """Окно признаков ``features[t - lookback : t]`` (без момента ``t``)."""
        t = self._t
        lb = self.lookback
        if t < lb:
            raise RuntimeError(
                f"current_step={t} меньше lookback={lb}. Среда должна "
                "стартовать с reset()."
            )
        if t > self.n_dates:
            return self._zero_observation()
        win = self.features[t - lb: t]
        return win.astype(np.float32, copy=False)

    def _zero_observation(self) -> np.ndarray:
        return np.zeros(
            (self.lookback, self.n_tickers, self.n_features), dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Action → weights
    # ------------------------------------------------------------------

    def _action_to_weights(
        self, action: Any, prev_weights: np.ndarray,
    ) -> np.ndarray:
        """Декодировать сырое действие в портфельные веса.

        - ``continuous``: clip([-1, 1]); long-only → softmax (всегда сумма=1,
          все >=0); long-short → L1-нормировка с ограничением
          ``sum(|w|) <= max_leverage``.
        - ``discrete``: ``MultiDiscrete([3]*n)``; декодируется как
          delta ∈ {-1, 0, +1} с шагом ``1/n_tickers``; затем веса
          проецируются под ограничения long_only / max_leverage.
        """
        action_arr = np.asarray(action)
        if self.action_type == "continuous":
            return self._continuous_to_weights(action_arr)
        return self._discrete_to_weights(action_arr, prev_weights)

    def _continuous_to_weights(self, action: np.ndarray) -> np.ndarray:
        if action.shape != (self.n_tickers,):
            raise ValueError(
                f"continuous action.shape={action.shape}, ожидается ({self.n_tickers},)."
            )
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.long_only:
            shifted = a - a.max()
            exp = np.exp(shifted)
            denom = float(exp.sum())
            if denom <= 0 or not np.isfinite(denom):
                w = np.full(self.n_tickers, 1.0 / self.n_tickers)
            else:
                w = exp / denom
            return w * min(self.max_leverage, 1.0)
        gross = float(np.abs(a).sum())
        if gross == 0.0:
            return np.zeros(self.n_tickers, dtype=np.float64)
        if gross > self.max_leverage:
            a = a * (self.max_leverage / gross)
        return a

    def _discrete_to_weights(
        self, action: np.ndarray, prev_weights: np.ndarray,
    ) -> np.ndarray:
        if action.shape != (self.n_tickers,):
            raise ValueError(
                f"discrete action.shape={action.shape}, ожидается ({self.n_tickers},)."
            )
        try:
            ints = action.astype(int)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"discrete action должен быть целочисленным: {exc}") from exc
        if ((ints < 0) | (ints > 2)).any():
            raise ValueError(f"discrete action должен быть в [0, 2], получено {ints}.")
        delta = (ints - 1).astype(np.float64) * (1.0 / self.n_tickers)
        new_w = prev_weights + delta
        if self.long_only:
            new_w = np.clip(new_w, 0.0, self.max_leverage)
            s = new_w.sum()
            if s > 0:
                new_w = new_w / s * min(self.max_leverage, 1.0)
        else:
            gross = float(np.abs(new_w).sum())
            if gross > self.max_leverage and gross > 0:
                new_w = new_w * (self.max_leverage / gross)
        return new_w

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    def _calculate_reward(self, net_return: float, tc: float) -> float:
        if self.reward_mode == "return":
            return float(net_return)

        recent = [r["net_return"] for r in self._records[-self.rolling_vol_window:]]
        if len(recent) >= 2:
            rolling_vol = float(np.std(recent, ddof=1))
        else:
            rolling_vol = 0.0

        equity = np.asarray(self._equity, dtype=np.float64)
        running_max = float(equity.max())
        dd = float(equity[-1] / running_max - 1.0) if running_max > 0 else 0.0

        reward = (
            net_return
            - self.lambda_vol * rolling_vol
            - self.lambda_dd * abs(dd)
            - self.lambda_tc * tc
        )
        return float(reward)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def get_history(self) -> pd.DataFrame:
        """История эпизода в виде DataFrame.

        Колонки: ``date, portfolio_value, gross_return, net_return,
        turnover, transaction_costs, reward`` плюс по колонке на каждый
        тикер в ``weights_<ticker>``. Готов к подаче в
        ``metrics.summarize_performance`` через ``df["net_return"]`` и
        ``df["portfolio_value"]``.
        """
        if not self._records:
            empty = pd.DataFrame(columns=[
                "date", "portfolio_value", "gross_return", "net_return",
                "turnover", "transaction_costs", "reward",
            ])
            return empty

        rows: List[Dict[str, Any]] = []
        for rec in self._records:
            row = {
                "date": rec["date"],
                "portfolio_value": rec["portfolio_value"],
                "gross_return": rec["gross_return"],
                "net_return": rec["net_return"],
                "turnover": rec["turnover"],
                "transaction_costs": rec["transaction_costs"],
                "reward": rec.get("reward", float("nan")),
            }
            for tk, w in zip(self.tickers, rec["weights"]):
                row[f"weight_{tk}"] = float(w)
            rows.append(row)
        df = pd.DataFrame(rows)
        if "date" in df.columns:
            df = df.set_index("date")
        return df


# ===========================================================================
# Sanity-check
# ===========================================================================

def _sanity_check() -> None:
    rng = np.random.default_rng(42)
    n_dates, n_tickers, n_feat, lookback = 60, 3, 5, 5
    features = rng.normal(0, 1, size=(n_dates, n_tickers, n_feat)).astype(np.float32)
    returns = rng.normal(0.0005, 0.01, size=(n_dates, n_tickers))
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    tickers = [f"T{i}" for i in range(n_tickers)]

    print("=== continuous, long_only ===")
    env = FuturesPortfolioEnv(
        features=features, returns=returns, dates=dates, tickers=tickers,
        initial_capital=1_000_000.0, transaction_cost=5e-4,
        max_leverage=1.0, lookback=lookback,
        action_type="continuous", reward_mode="risk_adjusted",
        lambda_vol=0.1, lambda_dd=0.1, lambda_tc=1.0, allow_short=False,
        seed=0,
    )
    obs, info = env.reset(seed=0)
    print(f"  obs.shape={obs.shape}, current_step={info['current_step']}")
    assert obs.shape == (lookback, n_tickers, n_feat)
    assert info["current_step"] == lookback

    rewards: List[float] = []
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (lookback, n_tickers, n_feat)
        assert np.isfinite(info["weights"]).all()
        assert np.isclose(info["weights"].sum(), 1.0, atol=1e-6), \
            f"long_only sum != 1: {info['weights'].sum()}"
        assert (info["weights"] >= -1e-9).all(), \
            f"long_only weights < 0: {info['weights']}"
        rewards.append(reward)
        if terminated:
            break
    print(f"  steps={len(rewards)}, mean_reward={np.mean(rewards):.6f}")

    history = env.get_history()
    print(f"  history shape={history.shape}, cols={list(history.columns)[:7]}...")

    manual_tc = (history["turnover"] * 5e-4)
    diff_tc = float((manual_tc - history["transaction_costs"]).abs().max())
    print(f"  TC formula check: max diff = {diff_tc:.2e}")
    assert diff_tc < 1e-15

    eq_first = history["portfolio_value"].iloc[0]
    pv_init = 1_000_000.0
    eq_expected = pv_init * (1.0 + history["net_return"].iloc[0])
    print(f"  equity_curve consistency: |eq_first - expected| = {abs(eq_first - eq_expected):.2e}")
    assert abs(eq_first - eq_expected) < 1e-6

    print("\n=== continuous, long_short с max_leverage=1.5 ===")
    env_ls = FuturesPortfolioEnv(
        features=features, returns=returns, dates=dates, tickers=tickers,
        max_leverage=1.5, lookback=lookback,
        action_type="continuous", allow_short=True, seed=0,
    )
    env_ls.reset(seed=0)
    for _ in range(10):
        action = env_ls.action_space.sample()
        _, _, term, _, info = env_ls.step(action)
        gross = float(np.abs(info["weights"]).sum())
        assert gross <= 1.5 + 1e-9, f"gross={gross} превышает max_leverage=1.5"
        if term:
            break
    print(f"  long_short OK: gross <= max_leverage соблюдается")

    print("\n=== discrete (MultiDiscrete) ===")
    env_d = FuturesPortfolioEnv(
        features=features, returns=returns, dates=dates, tickers=tickers,
        max_leverage=1.0, lookback=lookback,
        action_type="discrete", allow_short=False, seed=0,
    )
    env_d.reset(seed=0)
    for _ in range(10):
        action = env_d.action_space.sample()
        _, _, term, _, info = env_d.step(action)
        assert np.isfinite(info["weights"]).all()
        if term:
            break
    print(f"  discrete OK: all weights finite, no NaN/inf")

    print("\n=== look-ahead audit ===")
    features_corrupt = features.copy()
    mid = n_dates // 2
    features_corrupt[mid:] = features_corrupt[mid:] + 1e6

    env_a = FuturesPortfolioEnv(
        features=features, returns=returns, dates=dates, tickers=tickers,
        lookback=lookback, action_type="continuous", seed=0,
    )
    env_b = FuturesPortfolioEnv(
        features=features_corrupt, returns=returns, dates=dates, tickers=tickers,
        lookback=lookback, action_type="continuous", seed=0,
    )
    env_a.reset(seed=0)
    env_b.reset(seed=0)
    for step in range(mid - lookback - 1):
        obs_a = env_a._get_observation()
        obs_b = env_b._get_observation()
        diff = float(np.abs(obs_a - obs_b).max())
        assert diff == 0.0, f"step {step}: будущие изменения features попали в obs!"
        a = env_a.action_space.sample()
        env_a.step(a)
        env_b.step(a)
    print("  OK: до искажения observations идентичны (нет утечки будущего).")


if __name__ == "__main__":
    _sanity_check()
