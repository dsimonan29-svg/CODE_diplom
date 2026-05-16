"""DQN-агент с дискретизированным action space на чистом PyTorch.

Контракт модуля
---------------
Реализация Deep Q-Network (Mnih et al., 2015) для портфеля фьючерсов
с фиксированным дискретным набором действий — каждое действие
соответствует готовому вектору весов (Equal Weight, single-asset longs,
optional cash). DQN выбирает ``action_id ∈ {0, ..., K-1}``, а
training-loop подставляет ``action_set[action_id]`` в ``env.step``.

Методологическое ограничение (для главы 2 диплома)
--------------------------------------------------
Фьючерсный портфель по природе имеет непрерывное пространство весов.
DQN используется **не как основной алгоритм**, а как сравнительный
value-based DRL-подход в дискретизированном пространстве действий.
Это позволяет сопоставить value-based и policy-gradient (PPO)
подходы, но одновременно является ограничением DQN в данной задаче.

Совместимость со средой
-----------------------
``FuturesPortfolioEnv`` для long_only выполняет softmax-нормировку
любого continuous action, что **разрушит** заранее подобранные веса
из ``action_set``. Поэтому underlying env должен создаваться с
``allow_short=True, max_leverage=1.0`` — тогда L1-нормировка проходит
через веса без искажений. ``action_set`` сам гарантирует long-only,
поскольку все веса ≥ 0.

Зависимости
-----------
- ``futures_env.FuturesPortfolioEnv`` — среда (см. контракт выше);
- ``baselines.inverse_volatility_weights`` — для опциональной
  инициализации custom_weights.

Что НЕ делается
---------------
- Не реализуется среда, признаки, backtest-таблицы, метрики.
- Не используются test-данные для обучения (контракт на caller'е).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    import gymnasium as gym  # type: ignore
    from gymnasium import spaces  # type: ignore
    _GYM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _GYM_AVAILABLE = False
    gym = None  # type: ignore
    spaces = None  # type: ignore

from .utils import get_logger

logger = get_logger("dqn_agent")

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# 1. Action set (фиксированные портфели)
# ---------------------------------------------------------------------------

def build_discrete_action_set(
    tickers: Sequence[str],
    include_cash: bool = False,
    include_single_asset: bool = True,
    custom_weights: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Сформировать матрицу фиксированных действий-портфелей.

    Каждое действие — вектор весов длины ``n_tickers``. Состав по умолчанию:

    - ``equal_weight`` (1/n каждому);
    - если ``include_single_asset`` — по одному 100% long на каждый тикер;
    - если ``include_cash`` — нулевой вектор (полный выход в кэш);
    - если ``custom_weights`` — добавляются после стандартных
      (например, inverse-volatility, risk-parity, mvo).

    Дубликаты удаляются (в пределах атомарного сравнения вещественных
    чисел через округление до 1e-8).

    Returns
    -------
    np.ndarray
        Shape ``(n_actions, n_tickers)``. Все значения финитны,
        сумма каждой строки (кроме cash) равна 1 в long-only смысле.
    """
    n = len(tickers)
    if n == 0:
        raise ValueError("tickers не должен быть пустым.")

    actions: List[np.ndarray] = [np.full(n, 1.0 / n, dtype=np.float64)]

    if include_single_asset:
        for i in range(n):
            w = np.zeros(n, dtype=np.float64)
            w[i] = 1.0
            actions.append(w)

    if include_cash:
        actions.append(np.zeros(n, dtype=np.float64))

    if custom_weights is not None:
        for cw in custom_weights:
            arr = np.asarray(cw, dtype=np.float64)
            if arr.shape != (n,):
                raise ValueError(
                    f"custom_weights[i].shape={arr.shape} не равно ({n},)."
                )
            if not np.isfinite(arr).all():
                raise ValueError("custom_weights содержит NaN/inf.")
            actions.append(arr)

    seen: set = set()
    unique: List[np.ndarray] = []
    for w in actions:
        if not np.isfinite(w).all():
            raise ValueError("Получен невалидный вектор весов с NaN/inf.")
        key = tuple(np.round(w, 8))
        if key not in seen:
            seen.add(key)
            unique.append(w)

    arr = np.stack(unique, axis=0).astype(np.float64)
    logger.info(
        "build_discrete_action_set: %d действий для %d тикеров "
        "(equal=1, single=%d, cash=%d, custom=%d).",
        arr.shape[0], n,
        n if include_single_asset else 0,
        1 if include_cash else 0,
        len(custom_weights) if custom_weights else 0,
    )
    return arr


# ---------------------------------------------------------------------------
# 2. Опциональный wrapper над FuturesPortfolioEnv
# ---------------------------------------------------------------------------

class DiscretePortfolioActionWrapper(gym.Wrapper if _GYM_AVAILABLE else object):
    """Превратить ``FuturesPortfolioEnv`` в среду с ``Discrete(K)`` action.

    На ``step(action_id)`` подменяет дискретный индекс на готовый вектор
    весов из ``action_set`` и передаёт его базовой среде.

    .. warning::
       Базовая ``FuturesPortfolioEnv`` для ``long_only`` применяет
       softmax поверх любого continuous-action, что **разрушит**
       заранее подобранные веса. Поэтому underlying env должен быть
       создан с ``allow_short=True, max_leverage=1.0``. Тогда
       L1-нормировка пропускает любые веса с ``sum(|w|) ≤ 1``
       без изменений; long-only поведение обеспечивается тем, что
       все веса в ``action_set`` неотрицательны.
    """

    def __init__(self, env: Any, action_set: np.ndarray) -> None:
        if not _GYM_AVAILABLE:
            raise ImportError("gymnasium не установлен.")
        super().__init__(env)
        action_set = np.asarray(action_set, dtype=np.float64)
        if action_set.ndim != 2:
            raise ValueError(
                f"action_set должен быть 2D, получено shape={action_set.shape}."
            )
        if action_set.shape[1] != getattr(env, "n_tickers", action_set.shape[1]):
            raise ValueError(
                f"action_set.shape[1]={action_set.shape[1]} не совпадает с "
                f"env.n_tickers={env.n_tickers}."
            )
        if not np.isfinite(action_set).all():
            raise ValueError("action_set содержит NaN/inf.")
        if not getattr(env, "allow_short", False):
            logger.warning(
                "DiscretePortfolioActionWrapper: env создан с allow_short=False — "
                "softmax искажает action_set. Создавайте env с allow_short=True."
            )

        self.action_set = action_set
        self.action_space = spaces.Discrete(int(action_set.shape[0]))

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        weights = self.action_set[int(action)]
        return self.env.step(weights)


# ---------------------------------------------------------------------------
# 3. Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Кольцевой буфер переходов ``(s, a, r, s', done)``.

    Хранит ``capacity`` последних транзишенов; ``sample`` равномерно
    случайно выбирает batch без замещения внутри одного вызова.
    """

    def __init__(self, capacity: int, obs_shape: Tuple[int, ...], seed: Optional[int] = None):
        if capacity <= 0:
            raise ValueError(f"capacity должен быть > 0, получено {capacity}.")
        self.capacity = int(capacity)
        self.obs_shape = tuple(int(x) for x in obs_shape)
        self._rng = np.random.default_rng(seed)
        self._buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._buf)

    def push(
        self, obs: np.ndarray, action: int, reward: float,
        next_obs: np.ndarray, done: bool,
    ) -> None:
        """Добавить транзишен (obs, action, reward, next_obs, done)."""
        if obs.shape != self.obs_shape or next_obs.shape != self.obs_shape:
            raise ValueError(
                f"obs/next_obs.shape должен быть {self.obs_shape}, "
                f"получено {obs.shape}/{next_obs.shape}."
            )
        if not np.isfinite(obs).all() or not np.isfinite(next_obs).all():
            raise ValueError("obs/next_obs содержит NaN/inf.")
        self._buf.append((
            obs.astype(np.float32, copy=True),
            int(action),
            float(reward),
            next_obs.astype(np.float32, copy=True),
            bool(done),
        ))

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Случайная выборка из буфера."""
        if batch_size > len(self._buf):
            raise ValueError(
                f"batch_size={batch_size} > buffer size={len(self._buf)}."
            )
        idx = self._rng.choice(len(self._buf), size=batch_size, replace=False)
        obs_b = np.stack([self._buf[i][0] for i in idx])
        act_b = np.array([self._buf[i][1] for i in idx], dtype=np.int64)
        rew_b = np.array([self._buf[i][2] for i in idx], dtype=np.float32)
        next_b = np.stack([self._buf[i][3] for i in idx])
        done_b = np.array([self._buf[i][4] for i in idx], dtype=np.float32)
        return {
            "obs": obs_b, "actions": act_b, "rewards": rew_b,
            "next_obs": next_b, "dones": done_b,
        }


# ---------------------------------------------------------------------------
# 4. Q-network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """MLP Q-network: вход — flatten obs, выход — Q-значения по K действиям."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: Tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        if obs_dim <= 0:
            raise ValueError(f"obs_dim должен быть > 0, получено {obs_dim}.")
        if n_actions <= 1:
            raise ValueError(f"n_actions должен быть > 1, получено {n_actions}.")

        layers: List[nn.Module] = []
        last = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# ---------------------------------------------------------------------------
# 5. DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """Deep Q-Network (Mnih et al., 2015).

    - Q-network + frozen target_network с периодическим hard-update.
    - ε-greedy exploration с линейным decay.
    - MSE loss над `target = r + γ · max_a' Q_target(s', a') · (1 - done)`.
    - Gradient clipping by L2 norm.
    """

    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        n_actions: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 10000,
        buffer_size: int = 100_000,
        batch_size: int = 64,
        target_update_frequency: int = 1000,
        max_grad_norm: float = 10.0,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        device: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma должен быть в (0,1], получено {gamma}.")
        if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
            raise ValueError(
                f"Требуется 0 <= epsilon_end <= epsilon_start <= 1, "
                f"получено {epsilon_start}, {epsilon_end}."
            )
        if epsilon_decay_steps <= 0:
            raise ValueError(f"epsilon_decay_steps > 0, получено {epsilon_decay_steps}.")

        self.obs_shape: Tuple[int, ...] = tuple(int(x) for x in obs_shape)
        self.obs_dim: int = int(np.prod(self.obs_shape))
        self.n_actions = int(n_actions)

        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_steps = int(epsilon_decay_steps)
        self.batch_size = int(batch_size)
        self.target_update_frequency = int(target_update_frequency)
        self.max_grad_norm = float(max_grad_norm)
        self.learning_rate = float(learning_rate)

        if seed is not None:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed))
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self.device = torch.device(device) if device else torch.device("cpu")

        self.q_network = QNetwork(self.obs_dim, self.n_actions, hidden_sizes).to(self.device)
        self.target_network = QNetwork(self.obs_dim, self.n_actions, hidden_sizes).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        for p in self.target_network.parameters():
            p.requires_grad = False
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

        self.buffer = ReplayBuffer(buffer_size, self.obs_shape, seed=seed)
        self._train_step_counter: int = 0
        self._env_step_counter: int = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def _current_epsilon(self) -> float:
        progress = min(1.0, self._env_step_counter / self.epsilon_decay_steps)
        return float(self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress)

    def select_action(
        self, observation: np.ndarray, deterministic: bool = False,
    ) -> int:
        """Выбрать ``action_id``: greedy или ε-greedy.

        ``deterministic=True`` отключает exploration (greedy) и не
        изменяет ``_env_step_counter``.
        """
        obs_arr = self._validate_obs(observation)
        if (not deterministic) and float(self._rng.random()) < self._current_epsilon():
            action_id = int(self._rng.integers(0, self.n_actions))
        else:
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32,
                                    device=self.device).unsqueeze(0)
            with torch.no_grad():
                q = self.q_network(obs_t)
            if not torch.isfinite(q).all():
                raise RuntimeError(
                    f"Q-values не финитны: {q.detach().cpu().numpy()}"
                )
            action_id = int(q.argmax(dim=1).item())

        if not deterministic:
            self._env_step_counter += 1
        return action_id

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
    # Replay buffer integration
    # ------------------------------------------------------------------

    def store_transition(
        self,
        obs: np.ndarray, action: int, reward: float,
        next_obs: np.ndarray, done: bool,
    ) -> None:
        """Положить транзишен в replay buffer."""
        if not (0 <= int(action) < self.n_actions):
            raise ValueError(
                f"action={action} вне диапазона [0, {self.n_actions})."
            )
        self.buffer.push(
            np.asarray(obs, dtype=np.float32).reshape(self.obs_shape),
            int(action), float(reward),
            np.asarray(next_obs, dtype=np.float32).reshape(self.obs_shape),
            bool(done),
        )

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(self) -> Optional[Dict[str, float]]:
        """Один градиентный шаг по minibatch'у из replay buffer.

        Возвращает ``None``, если в буфере недостаточно данных,
        иначе словарь с loss / mean_q / max_target_q / epsilon.
        """
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        obs = torch.as_tensor(
            batch["obs"].reshape(self.batch_size, -1),
            dtype=torch.float32, device=self.device,
        )
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(
            batch["next_obs"].reshape(self.batch_size, -1),
            dtype=torch.float32, device=self.device,
        )
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        q_pred = self.q_network(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next_max = self.target_network(next_obs).max(dim=1).values
            target = rewards + self.gamma * q_next_max * (1.0 - dones)

        loss = F.mse_loss(q_pred, target)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"DQN loss не финитен: pred={q_pred}, target={target}"
            )

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self._train_step_counter += 1
        if self._train_step_counter % self.target_update_frequency == 0:
            self.update_target_network()

        return {
            "loss": float(loss.item()),
            "mean_q": float(q_pred.mean().item()),
            "mean_target_q": float(target.mean().item()),
            "epsilon": float(self._current_epsilon()),
        }

    def update_target_network(self) -> None:
        """Hard-update: скопировать веса q_network в target_network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(
        self,
        env: Any,
        total_timesteps: int,
        action_set: np.ndarray,
        start_learning: int = 1000,
        log_every: int = 1000,
    ) -> List[Dict[str, float]]:
        """Главный training loop DQN.

        Parameters
        ----------
        env:
            Базовая ``FuturesPortfolioEnv`` (НЕ обёрнутая).
            Должна быть создана с ``allow_short=True, max_leverage=1.0``,
            чтобы веса из ``action_set`` проходили без softmax-искажения.
        total_timesteps:
            Сколько env-шагов сделать всего.
        action_set:
            ``np.ndarray (K, n_tickers)`` — фиксированный набор портфелей.
            Должен совпадать по K с ``self.n_actions``.
        start_learning:
            Сколько шагов накапливать буфер до первого ``train_step``.
        log_every:
            Период логирования (в env-шагах).
        """
        action_set = np.asarray(action_set, dtype=np.float64)
        if action_set.ndim != 2 or action_set.shape[0] != self.n_actions:
            raise ValueError(
                f"action_set.shape={action_set.shape} не совпадает с "
                f"(n_actions, n_tickers) = ({self.n_actions}, ?)."
            )
        if not np.isfinite(action_set).all():
            raise ValueError("action_set содержит NaN/inf.")

        history: List[Dict[str, float]] = []
        obs, _ = env.reset(seed=self._seed)
        episode_return = 0.0
        episode_length = 0
        episode_count = 0

        last_logged = 0
        loss_log: List[Dict[str, float]] = []

        for step in range(int(total_timesteps)):
            action_id = self.select_action(obs, deterministic=False)
            weights = action_set[action_id]
            next_obs, reward, terminated, truncated, _info = env.step(weights)
            done = bool(terminated or truncated)

            self.store_transition(obs, action_id, reward, next_obs, done)
            episode_return += float(reward)
            episode_length += 1

            if step >= start_learning:
                losses = self.train_step()
                if losses is not None:
                    loss_log.append(losses)

            if done:
                episode_count += 1
                history.append({
                    "step": int(step),
                    "episode": int(episode_count),
                    "episode_return": float(episode_return),
                    "episode_length": int(episode_length),
                    "epsilon": float(self._current_epsilon()),
                    "buffer_size": int(len(self.buffer)),
                })
                episode_return = 0.0
                episode_length = 0
                obs, _ = env.reset()
            else:
                obs = next_obs

            if step - last_logged >= log_every and len(loss_log) > 0:
                last = loss_log[-1]
                logger.info(
                    "step=%d ep=%d eps=%.3f buf=%d loss=%.4f mean_q=%.4f",
                    step, episode_count, last["epsilon"], len(self.buffer),
                    last["loss"], last["mean_q"],
                )
                last_logged = step

        return history

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save_model(self, path: PathLike) -> None:
        """Сохранить state_dict q_network + target + optimizer + meta."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "q_network_state_dict": self.q_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_shape": self.obs_shape,
            "n_actions": self.n_actions,
            "hyperparams": {
                "learning_rate": self.learning_rate,
                "gamma": self.gamma,
                "epsilon_start": self.epsilon_start,
                "epsilon_end": self.epsilon_end,
                "epsilon_decay_steps": self.epsilon_decay_steps,
                "batch_size": self.batch_size,
                "target_update_frequency": self.target_update_frequency,
                "max_grad_norm": self.max_grad_norm,
            },
        }
        torch.save(ckpt, p)
        logger.info("Saved DQN checkpoint -> %s", p)

    def load_model(self, path: PathLike) -> None:
        """Загрузить state_dict q_network/target/optimizer из ``path``."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint не найден: {p}")
        ckpt = torch.load(p, map_location=self.device, weights_only=False)
        if tuple(ckpt.get("obs_shape", ())) != self.obs_shape:
            raise ValueError(
                f"obs_shape не совпадает: загружено {ckpt.get('obs_shape')}, "
                f"ожидается {self.obs_shape}."
            )
        if int(ckpt.get("n_actions", -1)) != self.n_actions:
            raise ValueError(
                f"n_actions не совпадает: загружено {ckpt.get('n_actions')}, "
                f"ожидается {self.n_actions}."
            )
        self.q_network.load_state_dict(ckpt["q_network_state_dict"])
        self.target_network.load_state_dict(ckpt["target_network_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except (ValueError, KeyError) as exc:
                logger.warning("Не удалось загрузить optimizer state: %s", exc)
        logger.info("Loaded DQN checkpoint <- %s", p)


# ===========================================================================
# Sanity-test (synthetic FuturesPortfolioEnv)
# ===========================================================================

def _sanity_check() -> None:
    from .futures_env import FuturesPortfolioEnv

    rng = np.random.default_rng(0)
    n_dates, n_tickers, n_features, lookback = 300, 4, 8, 20
    features = rng.normal(0, 1, size=(n_dates, n_tickers, n_features)).astype(np.float32)
    returns = rng.normal(0.0005, 0.01, size=(n_dates, n_tickers))
    tickers = [f"asset_{i}" for i in range(n_tickers)]

    env = FuturesPortfolioEnv(
        features=features, returns=returns, tickers=tickers,
        initial_capital=1.0, transaction_cost=5e-4,
        max_leverage=1.0, lookback=lookback,
        action_type="continuous", reward_mode="risk_adjusted",
        lambda_vol=0.0, lambda_dd=0.0, lambda_tc=1.0,
        allow_short=True, seed=0,
    )

    print("=== build_discrete_action_set ===")
    action_set = build_discrete_action_set(
        tickers, include_cash=True, include_single_asset=True,
    )
    print(f"  shape={action_set.shape}")
    print(f"  rows:")
    for i, w in enumerate(action_set):
        print(f"    {i}: {w.round(4)}, sum={w.sum():.4f}")
    assert action_set.shape == (n_tickers + 2, n_tickers)
    assert np.isfinite(action_set).all()

    print("\n=== QNetwork forward shape ===")
    obs_dim = int(np.prod(env.observation_space.shape))
    qn = QNetwork(obs_dim, action_set.shape[0])
    out = qn(torch.zeros(5, obs_dim))
    print(f"  q_values shape = {tuple(out.shape)} (expect (5, {action_set.shape[0]}))")
    assert out.shape == (5, action_set.shape[0])

    print("\n=== DQNAgent init ===")
    agent = DQNAgent(
        obs_shape=env.observation_space.shape,
        n_actions=action_set.shape[0],
        learning_rate=1e-3, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_steps=500,
        buffer_size=2000, batch_size=32, target_update_frequency=50,
        hidden_sizes=(64, 64), seed=0,
    )

    print("\n=== select_action: epsilon=1.0 (random) ===")
    obs, _ = env.reset(seed=0)
    sampled = [agent.select_action(obs, deterministic=False) for _ in range(50)]
    print(f"  unique actions sampled: {sorted(set(sampled))}")
    agent._env_step_counter = 0  # reset for fair test

    print("\n=== select_action: deterministic (greedy) ===")
    a_greedy_1 = agent.select_action(obs, deterministic=True)
    a_greedy_2 = agent.select_action(obs, deterministic=True)
    print(f"  greedy(obs) = {a_greedy_1}, повтор = {a_greedy_2}")
    assert a_greedy_1 == a_greedy_2

    print("\n=== ReplayBuffer push + sample ===")
    obs2, _ = env.reset(seed=1)
    next_obs, reward, _, _, _ = env.step(action_set[0])
    for _ in range(40):
        agent.store_transition(obs2, 0, float(reward), next_obs, False)
    batch = agent.buffer.sample(8)
    print(f"  obs={batch['obs'].shape}, actions={batch['actions'].shape}, "
          f"rewards={batch['rewards'].shape}")

    print("\n=== train_step меняет веса q_network ===")
    weights_before = [p.detach().clone() for p in agent.q_network.parameters()]
    losses = agent.train_step()
    weights_after = [p.detach().clone() for p in agent.q_network.parameters()]
    max_change = max(
        float((wa - wb).abs().max()) for wa, wb in zip(weights_after, weights_before)
    )
    print(f"  losses = {losses}")
    print(f"  max weight change = {max_change:.6f}")
    assert max_change > 0
    assert losses is not None and np.isfinite(losses["loss"])

    print("\n=== target_network sync ===")
    qn_diff_before = max(
        float((p1 - p2).abs().max())
        for p1, p2 in zip(agent.q_network.parameters(), agent.target_network.parameters())
    )
    agent.update_target_network()
    qn_diff_after = max(
        float((p1 - p2).abs().max())
        for p1, p2 in zip(agent.q_network.parameters(), agent.target_network.parameters())
    )
    print(f"  diff before sync = {qn_diff_before:.6f}, after = {qn_diff_after:.2e}")
    assert qn_diff_after < 1e-9

    print("\n=== train на synthetic env (1500 timesteps) ===")
    history = agent.train(
        env, total_timesteps=1500, action_set=action_set,
        start_learning=200, log_every=500,
    )
    print(f"  episodes finished: {len(history)}")
    if history:
        print(f"  last episode return: {history[-1]['episode_return']:.4f}")

    print("\n=== save / load reproducibility ===")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        save_path = tmp.name
    agent.save_model(save_path)

    agent2 = DQNAgent(
        obs_shape=env.observation_space.shape,
        n_actions=action_set.shape[0],
        hidden_sizes=(64, 64), seed=42,
    )
    test_obs, _ = env.reset(seed=99)
    a1 = agent.select_action(test_obs, deterministic=True)
    a2_before = agent2.select_action(test_obs, deterministic=True)
    agent2.load_model(save_path)
    a2_after = agent2.select_action(test_obs, deterministic=True)
    print(f"  greedy(trained):  {a1}")
    print(f"  greedy(fresh):    {a2_before}")
    print(f"  greedy(loaded):   {a2_after}")
    assert a1 == a2_after, "save/load не воспроизвёл greedy action."
    Path(save_path).unlink(missing_ok=True)

    print("\n=== DiscretePortfolioActionWrapper ===")
    wrapped = DiscretePortfolioActionWrapper(env, action_set)
    print(f"  wrapped.action_space = {wrapped.action_space}")
    obs, _ = wrapped.reset(seed=0)
    obs2, r, term, trunc, info = wrapped.step(0)
    print(f"  step(action_id=0) → obs.shape={obs2.shape}, reward={r:.6f}")
    assert obs2.shape == env.observation_space.shape


if __name__ == "__main__":
    _sanity_check()
