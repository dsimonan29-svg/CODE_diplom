"""PPO-агент с continuous action space на чистом PyTorch.

Контракт модуля
---------------
Алгоритм Proximal Policy Optimization (Schulman et al., 2017) с
clipped surrogate objective, GAE и shared MLP body. Целевая среда —
``futures_env.FuturesPortfolioEnv`` (``action_type="continuous"``).
Реализация написана с нуля — без stable-baselines3 — для прозрачности
вычислений в дипломной работе.

Что НЕ делается в этом модуле
-----------------------------
- Среда: данные/признаки/доходности — зона ``data_loader``,
  ``preprocessing``, ``features``, ``futures_env``.
- Backtest-таблицы и метрики — зона ``backtest`` и ``metrics``.
- Сравнение с benchmark'ами — зона ``baselines`` + ``backtest``.

Совместимость
-------------
Существующий ``src/train_ppo.py`` (тонкий wrapper над SB3) остаётся
без изменений и используется CLI ``main.py --train-ppo``. Этот модуль
— новый канонический PPO под reproducible pipeline главы 3 диплома.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from .utils import get_logger

logger = get_logger("ppo_agent")

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Actor-Critic сеть
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """Shared MLP body + раздельные actor / critic головы.

    Actor выдаёт ``action_mean`` размером ``action_dim`` (без активации;
    итоговый clip / softmax / L1-нормировку выполняет среда). ``log_std``
    — обучаемый state-independent параметр в духе оригинального PPO
    (стабильнее, чем state-dependent std для маленьких MLP).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        if obs_dim <= 0 or action_dim <= 0:
            raise ValueError(
                f"obs_dim ({obs_dim}) и action_dim ({action_dim}) должны быть > 0."
            )

        layers: List[nn.Module] = []
        last = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(nn.Tanh())
            last = h
        self.body = nn.Sequential(*layers)
        self.actor_head = nn.Linear(last, action_dim)
        self.critic_head = nn.Linear(last, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))

        self._orthogonal_init()

    def _orthogonal_init(self) -> None:
        for module in self.body.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def forward(
        self, obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.body(obs)
        action_mean = self.actor_head(z)
        value = self.critic_head(z).squeeze(-1)
        log_std = self.log_std.expand_as(action_mean)
        return action_mean, log_std, value


# ---------------------------------------------------------------------------
# Rollout buffer (простая dict-структура)
# ---------------------------------------------------------------------------

def _to_numpy_obs(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).reshape(-1)


# ---------------------------------------------------------------------------
# PPO Agent
# ---------------------------------------------------------------------------

class PPOAgent:
    """Proximal Policy Optimization с GAE на PyTorch.

    Контракт совместимости с ``FuturesPortfolioEnv``:
    - ``observation_space`` — ``Box`` любой формы; агент flatten'ит её внутри.
    - ``action_space`` — ``Box(-1, 1, (n_tickers,))``;
    - агент возвращает сырые ``action`` без clip — среда сама делает clip
      и нормировку (softmax / L1) в ``_continuous_to_weights``.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        action_dim: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        log_std_init: float = -0.5,
        device: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma должен быть в (0, 1], получено {gamma}.")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda должен быть в [0, 1], получено {gae_lambda}.")
        if clip_epsilon <= 0:
            raise ValueError(f"clip_epsilon должен быть > 0, получено {clip_epsilon}.")
        if action_dim <= 0:
            raise ValueError(f"action_dim должен быть > 0, получено {action_dim}.")
        if not obs_shape:
            raise ValueError("obs_shape не должен быть пустым.")

        self.obs_shape: Tuple[int, ...] = tuple(int(x) for x in obs_shape)
        self.obs_dim: int = int(np.prod(self.obs_shape))
        self.action_dim: int = int(action_dim)

        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.learning_rate = float(learning_rate)

        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
        self._seed = seed

        self.device = torch.device(device) if device else torch.device("cpu")
        self.network = ActorCritic(
            obs_dim=self.obs_dim, action_dim=self.action_dim,
            hidden_sizes=hidden_sizes, log_std_init=log_std_init,
        ).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate)

        self._last_obs: Optional[np.ndarray] = None
        self._last_done: bool = True

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self, observation: np.ndarray, deterministic: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        """Вернуть ``(action, log_prob, value)`` для одной observation.

        ``action`` — 1-D ``np.ndarray`` длины ``action_dim`` (raw, без clip).
        Среда применит свой ``_continuous_to_weights`` поверх.
        В ``deterministic=True`` возвращается mean без сэмплинга.
        """
        obs_arr = self._validate_obs(observation)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            mean, log_std, value = self.network(obs_t)
            std = log_std.exp()
            dist = Normal(mean, std)
            if deterministic:
                action = mean
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        return (
            action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    def _validate_obs(self, observation: np.ndarray) -> np.ndarray:
        arr = np.asarray(observation, dtype=np.float32)
        if arr.shape != self.obs_shape:
            raise ValueError(
                f"observation.shape={arr.shape} не соответствует "
                f"obs_shape={self.obs_shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("observation содержит NaN/inf.")
        return arr.reshape(-1)

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------

    def collect_rollout(
        self, env: Any, rollout_steps: int,
    ) -> Dict[str, np.ndarray]:
        """Собрать ``rollout_steps`` переходов в буфер.

        Сохраняется состояние между вызовами через ``_last_obs`` —
        rollout продолжается с того места, где предыдущий завершился
        (если эпизод не закончился). При завершении эпизода —
        автоматический ``env.reset()``.
        """
        if rollout_steps <= 0:
            raise ValueError(f"rollout_steps должен быть > 0, получено {rollout_steps}.")

        obs_buf = np.zeros((rollout_steps,) + self.obs_shape, dtype=np.float32)
        act_buf = np.zeros((rollout_steps, self.action_dim), dtype=np.float32)
        logp_buf = np.zeros(rollout_steps, dtype=np.float32)
        val_buf = np.zeros(rollout_steps, dtype=np.float32)
        rew_buf = np.zeros(rollout_steps, dtype=np.float32)
        done_buf = np.zeros(rollout_steps, dtype=np.float32)

        if self._last_obs is None or self._last_done:
            obs, _ = env.reset(seed=self._seed)
        else:
            obs = self._last_obs

        episode_returns: List[float] = []
        episode_lengths: List[int] = []
        cur_return = 0.0
        cur_length = 0

        for step in range(rollout_steps):
            action, log_prob, value = self.select_action(obs, deterministic=False)
            if not np.isfinite(action).all():
                raise RuntimeError(
                    f"PPO выдал не финитные значения action на шаге {step}: {action}"
                )
            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)

            obs_buf[step] = np.asarray(obs, dtype=np.float32)
            act_buf[step] = action
            logp_buf[step] = log_prob
            val_buf[step] = value
            rew_buf[step] = float(reward)
            done_buf[step] = float(done)

            cur_return += float(reward)
            cur_length += 1

            if done:
                episode_returns.append(cur_return)
                episode_lengths.append(cur_length)
                cur_return = 0.0
                cur_length = 0
                obs, _ = env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            obs_t = torch.as_tensor(
                self._validate_obs(obs), dtype=torch.float32, device=self.device,
            ).unsqueeze(0)
            _, _, last_value_t = self.network(obs_t)
        last_value = float(last_value_t.item())

        self._last_obs = obs
        self._last_done = done_buf[-1] > 0.5

        return {
            "obs": obs_buf,
            "actions": act_buf,
            "log_probs": logp_buf,
            "values": val_buf,
            "rewards": rew_buf,
            "dones": done_buf,
            "last_value": np.float32(last_value),
            "episode_returns": np.array(episode_returns, dtype=np.float32),
            "episode_lengths": np.array(episode_lengths, dtype=np.int32),
        }

    # ------------------------------------------------------------------
    # GAE
    # ------------------------------------------------------------------

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generalized Advantage Estimation (Schulman et al., 2016).

        ``δ_t = r_t + γ V(s_{t+1}) (1 - d_t) - V(s_t)``;
        ``A_t = δ_t + γ λ (1 - d_t) A_{t+1}``;
        ``returns = advantages + values``.
        """
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            next_value = last_value if t == T - 1 else values[t + 1]
            mask = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_value * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    # ------------------------------------------------------------------
    # Update step
    # ------------------------------------------------------------------

    def update(
        self,
        rollout: Dict[str, np.ndarray],
        epochs: int = 10,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """PPO update: clipped objective + value loss + entropy bonus.

        Returns
        -------
        dict
            ``policy_loss``, ``value_loss``, ``entropy``, ``approx_kl``,
            ``total_loss`` (среднее по всем minibatch'ам и epoch'ам).
        """
        if epochs <= 0:
            raise ValueError(f"epochs должен быть > 0, получено {epochs}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size должен быть > 0, получено {batch_size}.")

        advantages, returns = self.compute_gae(
            rollout["rewards"], rollout["values"], rollout["dones"],
            float(rollout["last_value"]),
        )
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - advantages.mean()) / adv_std

        device = self.device
        obs_t = torch.as_tensor(
            rollout["obs"].reshape(len(rollout["obs"]), -1),
            dtype=torch.float32, device=device,
        )
        act_t = torch.as_tensor(rollout["actions"], dtype=torch.float32, device=device)
        old_logp_t = torch.as_tensor(rollout["log_probs"], dtype=torch.float32, device=device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)

        n = obs_t.shape[0]
        if batch_size > n:
            batch_size = n

        rng = np.random.default_rng(self._seed)

        log_p_loss: List[float] = []
        log_v_loss: List[float] = []
        log_ent: List[float] = []
        log_kl: List[float] = []
        log_total: List[float] = []

        for _ in range(epochs):
            indices = rng.permutation(n)
            for start in range(0, n, batch_size):
                mb = indices[start: start + batch_size]
                if len(mb) == 0:
                    continue
                mb_t = torch.as_tensor(mb, dtype=torch.long, device=device)
                obs_mb = obs_t.index_select(0, mb_t)
                act_mb = act_t.index_select(0, mb_t)
                old_logp_mb = old_logp_t.index_select(0, mb_t)
                adv_mb = adv_t.index_select(0, mb_t)
                ret_mb = ret_t.index_select(0, mb_t)

                mean, log_std, value = self.network(obs_mb)
                std = log_std.exp()
                dist = Normal(mean, std)
                new_logp = dist.log_prob(act_mb).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_logp - old_logp_mb)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (ret_mb - value).pow(2).mean()
                total_loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.entropy_coef * entropy
                )

                if not torch.isfinite(total_loss):
                    raise RuntimeError(
                        f"PPO loss получился не финитным: "
                        f"policy={policy_loss.item()}, "
                        f"value={value_loss.item()}, "
                        f"entropy={entropy.item()}"
                    )

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = (old_logp_mb - new_logp).mean().item()

                log_p_loss.append(float(policy_loss.item()))
                log_v_loss.append(float(value_loss.item()))
                log_ent.append(float(entropy.item()))
                log_kl.append(float(approx_kl))
                log_total.append(float(total_loss.item()))

        return {
            "policy_loss": float(np.mean(log_p_loss)),
            "value_loss": float(np.mean(log_v_loss)),
            "entropy": float(np.mean(log_ent)),
            "approx_kl": float(np.mean(log_kl)),
            "total_loss": float(np.mean(log_total)),
        }

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(
        self,
        env: Any,
        total_timesteps: int,
        rollout_steps: int = 2048,
        epochs: int = 10,
        batch_size: int = 64,
        log_every: int = 1,
    ) -> List[Dict[str, float]]:
        """Главный training loop. Возвращает list строк лога по итерациям.

        На каждой итерации:
        1. ``collect_rollout(env, rollout_steps)``;
        2. ``update(rollout, epochs, batch_size)``;
        3. log row → list.

        Среда **не** должна быть тестовой; train на test-данных запрещён
        (этот контракт на совести caller'а, как и в ``backtest.run_rolling_backtest``).
        """
        if total_timesteps <= 0:
            raise ValueError(f"total_timesteps должен быть > 0, получено {total_timesteps}.")
        n_iters = max(1, total_timesteps // rollout_steps)

        history: List[Dict[str, float]] = []
        for it in range(n_iters):
            rollout = self.collect_rollout(env, rollout_steps)
            losses = self.update(rollout, epochs=epochs, batch_size=batch_size)

            ep_ret = rollout["episode_returns"]
            mean_ep_ret = float(np.mean(ep_ret)) if len(ep_ret) else float("nan")
            mean_ep_len = float(np.mean(rollout["episode_lengths"])) if len(rollout["episode_lengths"]) else float("nan")

            entry: Dict[str, float] = {
                "iteration": int(it),
                "timesteps": int((it + 1) * rollout_steps),
                "mean_episode_return": mean_ep_ret,
                "mean_episode_length": mean_ep_len,
                "mean_step_reward": float(rollout["rewards"].mean()),
                **losses,
            }
            history.append(entry)

            if it % max(1, log_every) == 0:
                logger.info(
                    "iter=%d ts=%d ep_ret=%.4f step_rew=%.4f pol=%.4f val=%.4f ent=%.4f kl=%.4f",
                    it, entry["timesteps"], mean_ep_ret,
                    entry["mean_step_reward"],
                    entry["policy_loss"], entry["value_loss"],
                    entry["entropy"], entry["approx_kl"],
                )
        return history

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save_model(self, path: PathLike) -> None:
        """Сохранить state_dict сети + гиперпараметры в ``path``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_shape": self.obs_shape,
            "action_dim": self.action_dim,
            "hyperparams": {
                "learning_rate": self.learning_rate,
                "gamma": self.gamma,
                "gae_lambda": self.gae_lambda,
                "clip_epsilon": self.clip_epsilon,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
                "max_grad_norm": self.max_grad_norm,
            },
        }
        torch.save(checkpoint, p)
        logger.info("Saved PPO checkpoint -> %s", p)

    def load_model(self, path: PathLike) -> None:
        """Загрузить state_dict сети из ``path``.

        Гиперпараметры и ``obs_shape``/``action_dim`` должны совпадать с
        теми, с которыми агент создан, иначе ``ValueError``.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Файл checkpoint'а не найден: {p}")
        checkpoint = torch.load(p, map_location=self.device, weights_only=False)
        loaded_obs = tuple(checkpoint.get("obs_shape", ()))
        loaded_act = int(checkpoint.get("action_dim", -1))
        if loaded_obs != self.obs_shape:
            raise ValueError(
                f"obs_shape не совпадает: загружено {loaded_obs}, "
                f"ожидается {self.obs_shape}."
            )
        if loaded_act != self.action_dim:
            raise ValueError(
                f"action_dim не совпадает: загружено {loaded_act}, "
                f"ожидается {self.action_dim}."
            )
        self.network.load_state_dict(checkpoint["network_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except (ValueError, KeyError) as exc:
                logger.warning("Не удалось загрузить optimizer state: %s", exc)
        logger.info("Loaded PPO checkpoint <- %s", p)


# ===========================================================================
# Sanity-test (synthetic FuturesPortfolioEnv)
# ===========================================================================

def _sanity_check() -> None:
    from .futures_env import FuturesPortfolioEnv

    rng = np.random.default_rng(0)
    n_dates, n_tickers, n_features, lookback = 300, 4, 8, 20
    features = rng.normal(0, 1, size=(n_dates, n_tickers, n_features)).astype(np.float32)
    returns = rng.normal(0.0005, 0.01, size=(n_dates, n_tickers))

    env = FuturesPortfolioEnv(
        features=features, returns=returns,
        initial_capital=1.0, transaction_cost=5e-4,
        max_leverage=1.0, lookback=lookback,
        action_type="continuous", reward_mode="risk_adjusted",
        lambda_vol=0.0, lambda_dd=0.0, lambda_tc=1.0,
        allow_short=False, seed=0,
    )

    obs_shape = env.observation_space.shape
    action_dim = env.action_space.shape[0]
    print(f"Env: obs_shape={obs_shape}, action_dim={action_dim}")

    agent = PPOAgent(
        obs_shape=obs_shape, action_dim=action_dim,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
        clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.01,
        max_grad_norm=0.5, hidden_sizes=(64, 64), seed=0,
    )

    print("\n=== ActorCritic forward shapes ===")
    obs_dummy = torch.zeros(1, agent.obs_dim)
    mean, log_std, value = agent.network(obs_dummy)
    print(f"  mean   : {tuple(mean.shape)}")
    print(f"  log_std: {tuple(log_std.shape)}")
    print(f"  value  : {tuple(value.shape)}")
    assert mean.shape == (1, action_dim)
    assert value.shape == (1,)

    print("\n=== select_action stochastic / deterministic ===")
    obs, _ = env.reset(seed=0)
    a_s, lp_s, v_s = agent.select_action(obs, deterministic=False)
    a_d, lp_d, v_d = agent.select_action(obs, deterministic=True)
    print(f"  stochastic: action={a_s.round(3)}, log_prob={lp_s:.4f}, value={v_s:.4f}")
    print(f"  determin. : action={a_d.round(3)}, log_prob={lp_d:.4f}, value={v_d:.4f}")
    assert np.isfinite(a_s).all() and np.isfinite(a_d).all()
    assert np.isfinite([lp_s, lp_d, v_s, v_d]).all()

    print("\n=== collect_rollout (128 steps) ===")
    rollout = agent.collect_rollout(env, rollout_steps=128)
    print(f"  obs.shape       : {rollout['obs'].shape}")
    print(f"  actions.shape   : {rollout['actions'].shape}")
    print(f"  rewards stats   : mean={rollout['rewards'].mean():.4f}, "
          f"finite={bool(np.isfinite(rollout['rewards']).all())}")
    print(f"  episodes done   : {len(rollout['episode_returns'])}")

    print("\n=== update changes weights ===")
    weights_before = [p.detach().clone() for p in agent.network.parameters()]
    losses = agent.update(rollout, epochs=2, batch_size=32)
    weights_after = [p.detach().clone() for p in agent.network.parameters()]
    max_change = max(
        float((wa - wb).abs().max()) for wa, wb in zip(weights_after, weights_before)
    )
    print(f"  losses          : {losses}")
    print(f"  max weight change: {max_change:.6f}")
    assert all(np.isfinite(v) for v in losses.values())
    assert max_change > 0.0

    print("\n=== train (synthetic): total_timesteps=512 ===")
    history = agent.train(
        env, total_timesteps=512, rollout_steps=128,
        epochs=2, batch_size=32, log_every=1,
    )
    print(f"  iterations done : {len(history)}")
    loss_keys = {"policy_loss", "value_loss", "entropy", "approx_kl",
                 "total_loss", "mean_step_reward"}
    for h in history:
        for k in loss_keys:
            v = h[k]
            assert math.isfinite(v), f"non-finite {k}={v}"

    print("\n=== save / load reproducibility ===")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        save_path = tmp.name
    agent.save_model(save_path)

    agent2 = PPOAgent(
        obs_shape=obs_shape, action_dim=action_dim, hidden_sizes=(64, 64), seed=42,
    )
    test_obs, _ = env.reset(seed=99)
    a1, _, _ = agent.select_action(test_obs, deterministic=True)
    a2_before, _, _ = agent2.select_action(test_obs, deterministic=True)
    agent2.load_model(save_path)
    a2_after, _, _ = agent2.select_action(test_obs, deterministic=True)
    diff_before = float(np.abs(a1 - a2_before).max())
    diff_after = float(np.abs(a1 - a2_after).max())
    print(f"  diff before load: {diff_before:.6f} (>0 ожидается)")
    print(f"  diff after  load: {diff_after:.2e} (≈0 ожидается)")
    assert diff_after < 1e-6, "save/load не воспроизвёл deterministic action"
    Path(save_path).unlink(missing_ok=True)

    print("\n=== final assertion: всё finite ===")
    print(f"  all OK")


if __name__ == "__main__":
    _sanity_check()
