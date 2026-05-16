"""Обучение и оценка PPO-агента."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .features import load_features
from .portfolio_env import FuturesPortfolioEnv
from .preprocessing import load_processed
from .utils import get_logger, get_paths, load_config, set_global_seed

logger = get_logger("train_ppo")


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
        action_type="continuous",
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


def train_ppo(
    train_prices: pd.DataFrame,
    train_returns: pd.DataFrame,
    train_features: pd.DataFrame,
    cfg: Dict,
    fast: bool = True,
    save_path: Optional[Path] = None,
    seed: int = 42,
):
    """Обучить PPO. Возвращает (model, env)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    set_global_seed(seed)
    env_fn = lambda: _make_env(train_prices, train_returns, train_features, cfg, seed)
    vec_env = DummyVecEnv([env_fn])

    ppo_cfg = cfg.get("ppo", {})
    total_timesteps = int(
        ppo_cfg.get("total_timesteps_fast", 20000) if fast
        else ppo_cfg.get("total_timesteps_full", 200000)
    )
    n_steps = int(ppo_cfg.get("n_steps", 2048))
    n_steps = min(n_steps, max(64, len(train_returns) - cfg.get("lookback_window", 60) - 5))

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
        gamma=float(ppo_cfg.get("gamma", 0.99)),
        n_steps=n_steps,
        batch_size=int(ppo_cfg.get("batch_size", 64)),
        ent_coef=float(ppo_cfg.get("ent_coef", 0.01)),
        clip_range=float(ppo_cfg.get("clip_range", 0.2)),
        verbose=int(cfg.get("verbose", 0)),
        seed=seed,
    )

    logger.info("PPO: обучаем на %d шагов (fast=%s)", total_timesteps, fast)
    model.learn(total_timesteps=total_timesteps, progress_bar=False)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        logger.info("Модель сохранена: %s", save_path)
    return model, vec_env


def evaluate_ppo(
    model,
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    features: pd.DataFrame,
    cfg: Dict,
    seed: int = 42,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Прогнать обученную PPO-модель в детерминированном режиме."""
    env = _make_env(prices, returns, features, cfg, seed=seed)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    rets, weights, _ = env.get_history()
    return rets, weights


def run_default(fast: bool = True) -> Tuple[pd.Series, pd.DataFrame]:
    """Обучить и сразу же протестировать на тех же данных (для smoke-test)."""
    cfg = load_config()
    paths = get_paths()
    prices, returns, _ = load_processed()
    features = load_features()

    save_path = paths.out_models / "ppo_model.zip"
    model, _ = train_ppo(prices, returns, features, cfg, fast=fast, save_path=save_path)
    return evaluate_ppo(model, prices, returns, features, cfg)


if __name__ == "__main__":
    run_default(fast=True)
