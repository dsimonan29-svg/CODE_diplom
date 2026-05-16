"""Gymnasium-окружение для портфеля фьючерсов.

Поддерживает как continuous (PPO), так и discrete (DQN) action spaces.
Состояние формируется из окна признаков по всем активам + текущие веса
+ текущий drawdown + rolling vol.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Дискретные «кирпичики» действий для DQN
# ---------------------------------------------------------------------------

def get_discrete_action_portfolios(tickers: Sequence[str]) -> List[np.ndarray]:
    """Создать набор готовых портфелей для DQN.

    Названия тикеров (например 'ES=F', '6E=F') используются для разделения на
    индексы (equity) и валюты (FX) — там, где это возможно.
    """
    n = len(tickers)
    eq_w = np.ones(n) / n

    is_index = np.array([tk.startswith(("ES", "NQ", "YM", "RTY")) for tk in tickers])
    is_fx = np.array([tk.startswith(("6E", "6J", "6B", "6A", "6C", "6S")) for tk in tickers])

    def normalize(weights: np.ndarray, leverage: float = 1.0) -> np.ndarray:
        s = np.abs(weights).sum()
        if s == 0:
            return np.zeros(n)
        return weights / s * leverage

    risk_off = np.where(is_fx, 1.0, 0.2)
    risk_on = np.where(is_index, 1.0, 0.2)
    cash = np.zeros(n)
    inv_vol_proxy = np.ones(n) / n  # базовая равновесная аллокация — будет скорректирована онлайн

    portfolios = [
        normalize(eq_w),
        normalize(risk_off) if is_fx.any() else normalize(eq_w),
        normalize(risk_on) if is_index.any() else normalize(eq_w),
        # «momentum top» — заглушка: будет пересчитываться в шаге через оверлей
        normalize(eq_w),
        normalize(inv_vol_proxy),
        cash,
    ]
    return portfolios


# ---------------------------------------------------------------------------
# Класс среды
# ---------------------------------------------------------------------------

class FuturesPortfolioEnv(gym.Env):
    """Окружение для обучения PPO и DQN."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        features: pd.DataFrame,
        lookback_window: int = 60,
        action_type: str = "continuous",
        min_weight: float = -0.3,
        max_weight: float = 0.3,
        leverage_limit: float = 1.0,
        long_only: bool = False,
        transaction_cost_bps: float = 5.0,
        lambda_vol: float = 0.01,
        lambda_dd: float = 0.01,
        lambda_tc: float = 0.0,
        reward_scale: float = 100.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert action_type in ("continuous", "discrete")
        self.tickers: List[str] = list(returns.columns)
        self.n_assets = len(self.tickers)

        # выровняем индексы
        common_idx = returns.index.intersection(prices.index)
        self.prices = prices.reindex(common_idx)
        self.returns = returns.reindex(common_idx)
        # features: long panel (Ticker, Date) — превратим в wide-array
        self.features_wide, self.feature_names = self._features_to_array(features, common_idx)

        self.lookback_window = int(lookback_window)
        self.action_type = action_type
        self.min_weight = float(min_weight if not long_only else 0.0)
        self.max_weight = float(max_weight)
        self.leverage_limit = float(leverage_limit)
        self.long_only = bool(long_only)
        self.tc_bps = float(transaction_cost_bps)
        self.lambda_vol = float(lambda_vol)
        self.lambda_dd = float(lambda_dd)
        self.lambda_tc = float(lambda_tc)
        self.reward_scale = float(reward_scale)

        self._rng = np.random.default_rng(seed)

        # discrete portfolios (используются только в discrete-режиме)
        self._discrete_portfolios = get_discrete_action_portfolios(self.tickers)

        # observation: features_window (lookback × n_assets × n_features) + weights + drawdown + vol
        self.n_features = self.features_wide.shape[2]
        feature_dim = self.lookback_window * self.n_assets * self.n_features
        extra_dim = self.n_assets + 2  # weights + drawdown + vol
        obs_dim = feature_dim + extra_dim

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32,
        )

        if action_type == "continuous":
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(len(self._discrete_portfolios))

        # внутреннее состояние
        self._t: int = 0
        self._weights = np.zeros(self.n_assets, dtype=np.float64)
        self._equity_series: List[float] = []
        self._returns_series: List[float] = []
        self._weights_series: List[np.ndarray] = []
        self._actions_series: List[Any] = []

    # ------------------------------------------------------------------
    # Подготовка данных
    # ------------------------------------------------------------------

    def _features_to_array(
        self,
        features: pd.DataFrame,
        common_idx: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, List[str]]:
        """Преобразовать long-панель (Ticker, Date) -> tensor [T, n_assets, n_features]."""
        # Берём только числовые колонки
        feat_cols = [c for c in features.columns if c not in ("price",) and features[c].dtype.kind in "fiu"]
        # упорядочиваем
        feat_cols = sorted(feat_cols)
        arrs = []
        for tk in self.tickers:
            try:
                sub = features.xs(tk, level="Ticker")
            except KeyError:
                sub = pd.DataFrame(index=common_idx, columns=feat_cols, dtype=float)
            sub = sub.reindex(common_idx)[feat_cols].astype(float)
            sub = sub.ffill().bfill().fillna(0.0)
            arrs.append(sub.values)  # [T, F]
        arr = np.stack(arrs, axis=1)  # [T, n_assets, n_features]
        return arr.astype(np.float32), feat_cols

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = self.lookback_window
        self._weights = np.zeros(self.n_assets, dtype=np.float64)
        self._equity_series = [1.0]
        self._returns_series = []
        self._weights_series = []
        self._actions_series = []
        return self._build_observation(), {}

    # ------------------------------------------------------------------

    def _normalize_continuous_action(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # масштаб в диапазон [min_weight, max_weight] симметрично
        scaled = np.where(a >= 0, a * self.max_weight, a * abs(self.min_weight))
        if self.long_only:
            scaled = np.clip(scaled, 0.0, self.max_weight)
        # нормировка leverage: если суммарный |w| превышает лимит, ужать
        total = np.abs(scaled).sum()
        if total > self.leverage_limit and total > 0:
            scaled = scaled / total * self.leverage_limit
        return scaled

    def _decode_action(self, action) -> np.ndarray:
        if self.action_type == "continuous":
            return self._normalize_continuous_action(action)
        idx = int(action) % len(self._discrete_portfolios)
        w = self._discrete_portfolios[idx].astype(np.float64).copy()
        # ограничение leverage
        total = np.abs(w).sum()
        if total > self.leverage_limit and total > 0:
            w = w / total * self.leverage_limit
        return w

    # ------------------------------------------------------------------

    def _build_observation(self) -> np.ndarray:
        t = self._t
        lb = self.lookback_window
        win = self.features_wide[t - lb: t]  # [lb, n_assets, F]
        win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
        weights_part = self._weights.astype(np.float32)
        # drawdown / vol по equity
        equity = np.asarray(self._equity_series, dtype=np.float64)
        if len(equity) >= 2:
            dd = float(equity[-1] / np.max(equity) - 1.0)
        else:
            dd = 0.0
        if len(self._returns_series) >= 5:
            vol = float(np.std(self._returns_series[-20:]))
        else:
            vol = 0.0
        extras = np.concatenate([weights_part, np.array([dd, vol], dtype=np.float32)])
        obs = np.concatenate([win.flatten().astype(np.float32), extras]).astype(np.float32)
        return obs

    # ------------------------------------------------------------------

    def step(self, action):
        prev_w = self._weights.copy()
        new_w = self._decode_action(action)

        # доходность дня t (t-я строка returns)
        t = self._t
        if t >= len(self.returns):
            obs = self._build_observation()
            return obs, 0.0, True, False, {"reason": "end"}

        r_t = self.returns.iloc[t].fillna(0.0).values
        gross_ret = float(np.dot(new_w, r_t))
        # tc на изменение весов
        dw = float(np.abs(new_w - prev_w).sum())
        tc = dw * self.tc_bps / 1e4
        net_ret = gross_ret - tc

        # обновляем внутреннее состояние
        self._returns_series.append(net_ret)
        self._equity_series.append(self._equity_series[-1] * (1.0 + net_ret))
        self._weights_series.append(new_w.copy())
        self._actions_series.append(action)

        # дополнительные компоненты reward
        if len(self._returns_series) >= 10:
            roll_vol = float(np.std(self._returns_series[-20:]))
        else:
            roll_vol = 0.0
        equity = np.asarray(self._equity_series, dtype=np.float64)
        dd = float(equity[-1] / np.max(equity) - 1.0)  # <= 0

        # Net return уже включает вычет transaction costs (net_ret = gross - tc).
        # Дополнительное слагаемое lambda_tc * tc оставлено как опциональное
        # на случай экспериментов с gross-схемой (по умолчанию lambda_tc = 0,
        # что исключает double counting).
        reward = (
            net_ret
            - self.lambda_vol * roll_vol
            - self.lambda_dd * abs(dd)
            - self.lambda_tc * tc
        ) * self.reward_scale

        self._weights = new_w
        self._t += 1
        terminated = self._t >= len(self.returns) - 1
        truncated = False

        info = {
            "gross_return": gross_ret,
            "net_return": net_ret,
            "tc": tc,
            "drawdown": dd,
            "rolling_vol": roll_vol,
            "weights": new_w.copy(),
        }
        obs = self._build_observation()
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Helpers for evaluation
    # ------------------------------------------------------------------

    def get_history(self) -> Tuple[pd.Series, pd.DataFrame, List[Any]]:
        """История доходностей (Series), весов (DataFrame), действий (list)."""
        if not self._returns_series:
            empty_idx = self.returns.index[:0]
            return (
                pd.Series([], index=empty_idx, dtype=float),
                pd.DataFrame(columns=self.tickers),
                [],
            )
        idx = self.returns.index[self.lookback_window: self.lookback_window + len(self._returns_series)]
        rets = pd.Series(self._returns_series, index=idx, name="return")
        weights = pd.DataFrame(self._weights_series, index=idx, columns=self.tickers)
        return rets, weights, list(self._actions_series)
