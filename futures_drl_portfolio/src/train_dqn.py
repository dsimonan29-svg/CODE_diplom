"""Обучение и оценка DQN-агента (дискретные действия)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .features import load_features
from .portfolio_env import FuturesPortfolioEnv
from .preprocessing import load_processed
from .utils import get_logger, get_paths, load_config, set_global_seed

logger = get_logger("train_dqn")


def _make_env(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Dict,
    seed: int = 42,
) -> FuturesPortfolioEnv:
    rew = cfg.get("reward", {})
    return FuturesPortfolioEnv(
        prices=prices,
        returns=returns,
        features=features,
        lookback_window=int(cfg.get("lookback_window", 60)),
        action_type="discrete",
        min_weight=float(cfg.get("min_weight", -0.3)),
        max_weight=float(cfg.get("max_weight", 0.3)),
        leverage_limit=float(cfg.get("leverage_limit", 1.0)),
        long_only=bool(cfg.get("long_only", False)),
        transaction_cost_bps=float(cfg.get("transaction_cost_bps", 5.0)),
        lambda_vol=float(rew.get("lambda_vol", 0.01)),
        lambda_dd=float(rew.get("lambda_dd", 0.01)),
        lambda_tc=float(rew.get("lambda_tc", 0.0)),
        seed=seed,
    )


def train_dqn(
    train_prices: pd.DataFrame,
    train_returns: pd.DataFrame,
    train_features: pd.DataFrame,
    cfg: Dict,
    fast: bool = True,
    save_path: Optional[Path] = None,
    seed: int = 42,
):
    from stable_baselines3 import DQN
    from stable_baselines3.common.vec_env import DummyVecEnv

    set_global_seed(seed)
    env_fn = lambda: _make_env(train_prices, train_returns, train_features, cfg, seed)
    vec_env = DummyVecEnv([env_fn])

    dq = cfg.get("dqn", {})
    total_timesteps = int(
        dq.get("total_timesteps_fast", 20000) if fast
        else dq.get("total_timesteps_full", 200000)
    )

    model = DQN(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(dq.get("learning_rate", 1e-4)),
        gamma=float(dq.get("gamma", 0.99)),
        buffer_size=int(dq.get("buffer_size", 50_000)),
        batch_size=int(dq.get("batch_size", 64)),
        exploration_fraction=float(dq.get("exploration_fraction", 0.2)),
        exploration_final_eps=float(dq.get("exploration_final_eps", 0.05)),
        target_update_interval=int(dq.get("target_update_interval", 1000)),
        learning_starts=int(dq.get("learning_starts", 1000)),
        verbose=int(cfg.get("verbose", 0)),
        seed=seed,
    )

    logger.info("DQN: обучаем на %d шагов (fast=%s)", total_timesteps, fast)
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        logger.info("Модель сохранена: %s", save_path)
    return model, vec_env


def evaluate_dqn(
    model,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Dict,
    seed: int = 42,
) -> Tuple[pd.Series, pd.DataFrame, list]:
    env = _make_env(prices, returns, features, cfg, seed=seed)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        done = terminated or truncated
    rets, weights, actions = env.get_history()
    return rets, weights, actions


def run_default(fast: bool = True):
    cfg = load_config()
    paths = get_paths()
    prices, returns, _ = load_processed()
    features = load_features()
    save_path = paths.out_models / "dqn_model.zip"
    model, _ = train_dqn(prices, returns, features, cfg, fast=fast, save_path=save_path)
    return evaluate_dqn(model, prices, returns, features, cfg)


if __name__ == "__main__":
    run_default(fast=True)
