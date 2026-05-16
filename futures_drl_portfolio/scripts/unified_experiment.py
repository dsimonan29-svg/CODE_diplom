"""Unified train/test OOS benchmark: 6 baselines vs PPO vs DQN.

Контекст
--------
Первый честный out-of-sample эксперимент для главы 4 диплома
("Методы оптимизации портфеля фьючерсов с использованием глубокого
обучения с подкреплением"). Это **не** финальный rolling-window
результат, а фиксированный train/test split: 70% / 30%.

Контракт без look-ahead
-----------------------
1. Нормализация фитится только на train_mask (по строкам), затем
   применяется ко всему датасету.
2. Веса baseline-стратегий на дату ``t`` считаются из
   ``returns.iloc[t - lookback : t]`` (только прошлое; train + ранние
   test даты как окно).
3. PPO и DQN обучаются ТОЛЬКО на train-environment. Оценка на test —
   полностью отдельный environment, без обновления весов сети.
4. ``weight_lag=0`` используется во всех ``run_single_backtest`` —
   контракт env: ``weights[t]`` применяются к ``returns[t]``,
   где ``weights[t]`` уже зафиксированы по информации до ``t-1``.

Запуск
------
    python scripts/unified_experiment.py

Артефакты
---------
- ``reports/tables/unified_comparison.csv``      — итоговая таблица
- ``reports/tables/unified_comparison.md``       — markdown
- ``reports/tables/ppo_test_returns.csv``        — PPO history на test
- ``reports/tables/dqn_test_returns.csv``        — DQN history на test
- ``reports/tables/baseline_test_metrics.csv``   — baseline-only
- ``reports/figures/equity_curves_unified.png``
- ``reports/figures/drawdowns_unified.png``
"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIG (все hyperparams вынесены наверх для удобства)
# ---------------------------------------------------------------------------

SEED = 42
TRAIN_RATIO = 0.7
TRANSACTION_COST = 0.0005
INITIAL_CAPITAL = 1.0
PERIODS_PER_YEAR = 252

BASELINE_LOOKBACK = 252
BASELINE_REBALANCE = 21

DRL_LOOKBACK = 20
LAMBDA_VOL = 0.1
LAMBDA_DD = 0.1
LAMBDA_TC = 1.0

PPO_TOTAL_TIMESTEPS = 5000
PPO_ROLLOUT_STEPS = 512
PPO_EPOCHS = 4
PPO_BATCH_SIZE = 64
PPO_HIDDEN = (128, 128)

DQN_TOTAL_TIMESTEPS = 5000
DQN_START_LEARNING = 1000
DQN_TARGET_UPDATE_FREQ = 200
DQN_BATCH_SIZE = 64
DQN_BUFFER_SIZE = 10_000
DQN_HIDDEN = (128, 128)

BASELINE_STRATEGIES = (
    "equal_weight", "buy_and_hold",
    "min_variance", "mean_variance",
    "risk_parity", "inverse_volatility",
)

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import random  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

from src.backtest import aggregate_backtest_metrics, run_single_backtest  # noqa: E402
from src.baselines import generate_rolling_baseline_weights  # noqa: E402
from src.data_loader import load_price_data  # noqa: E402
from src.dqn_agent import DQNAgent, build_discrete_action_set  # noqa: E402
from src.features import add_all_features, get_feature_columns  # noqa: E402
from src.futures_env import FuturesPortfolioEnv  # noqa: E402
from src.metrics import drawdown_curve  # noqa: E402
from src.ppo_agent import PPOAgent  # noqa: E402
from src.preprocessing import (  # noqa: E402
    align_assets,
    calculate_returns,
    handle_missing_values,
    normalize_features,
    prepare_panel_data,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

METRICS_RENAME = {
    "Annualized Return": "annualized_return",
    "Annualized Volatility": "annualized_volatility",
    "Sharpe Ratio": "sharpe_ratio",
    "Sortino Ratio": "sortino_ratio",
    "Max Drawdown": "max_drawdown",
    "Calmar Ratio": "calmar_ratio",
    "Turnover": "turnover",
    "Transaction Costs": "transaction_costs",
    "Final Portfolio Value": "final_equity",
}


def _make_env(
    features: np.ndarray,
    returns: pd.DataFrame,
    dates,
    tickers,
    *,
    allow_short: bool,
    seed: int,
) -> FuturesPortfolioEnv:
    return FuturesPortfolioEnv(
        features=features.astype(np.float32),
        returns=returns,
        dates=dates,
        tickers=list(tickers),
        initial_capital=INITIAL_CAPITAL,
        transaction_cost=TRANSACTION_COST,
        max_leverage=1.0,
        lookback=DRL_LOOKBACK,
        action_type="continuous",
        reward_mode="risk_adjusted",
        lambda_vol=LAMBDA_VOL,
        lambda_dd=LAMBDA_DD,
        lambda_tc=LAMBDA_TC,
        allow_short=allow_short,
        seed=seed,
    )


def _drl_evaluate_to_weights(
    agent,
    env: FuturesPortfolioEnv,
    *,
    is_dqn: bool,
    action_set: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Прогнать обученного агента на тестовой среде.

    Returns
    -------
    (history, weights_df)
        ``history`` — output of ``env.get_history()``;
        ``weights_df`` — date-indexed DataFrame с колонками-тикерами.
    """
    obs, _ = env.reset(seed=SEED)
    while True:
        if is_dqn:
            assert action_set is not None
            aid = agent.select_action(obs, deterministic=True)
            step_input = action_set[aid]
        else:
            action, _, _ = agent.select_action(obs, deterministic=True)
            step_input = action
        obs, _reward, terminated, truncated, _info = env.step(step_input)
        if terminated or truncated:
            break

    history = env.get_history()
    weight_cols = [c for c in history.columns if c.startswith("weight_")]
    weights_df = history[weight_cols].copy()
    weights_df.columns = [c.replace("weight_", "") for c in weights_df.columns]
    return history, weights_df


def _backtest_drl_weights(
    weights_df: pd.DataFrame,
    returns_wide: pd.DataFrame,
    name: str,
    tickers: list[str],
) -> dict:
    weights_df = weights_df[tickers].astype(float)
    asset_returns = returns_wide.loc[weights_df.index, tickers]
    return run_single_backtest(
        weights=weights_df,
        asset_returns=asset_returns,
        transaction_cost=TRANSACTION_COST,
        initial_capital=INITIAL_CAPITAL,
        strategy_name=name,
        weight_lag=0,
        periods_per_year=PERIODS_PER_YEAR,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 78)
    print("UNIFIED EXPERIMENT — train/test OOS benchmark")
    print("seed=", SEED, " train_ratio=", TRAIN_RATIO,
          " tc=", TRANSACTION_COST)
    print("=" * 78)

    out_tables = ROOT / "reports" / "tables"
    out_figures = ROOT / "reports" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # 1. Load
    raw_path = ROOT / "data" / "raw" / "all_futures_raw.csv"
    raw = load_price_data(raw_path)
    df = calculate_returns(raw)
    df = align_assets(df, method="inner")
    df = handle_missing_values(df, method="ffill")

    # 2. Features
    df = add_all_features(df)
    feature_cols = get_feature_columns(df)

    n_tickers = df["ticker"].nunique()
    needed = list(set(feature_cols + ["log_return"]))
    complete_per_date = (
        df.dropna(subset=needed)
          .groupby("date")["ticker"].nunique()
          .pipe(lambda s: s[s == n_tickers].index)
    )
    df = (
        df[df["date"].isin(complete_per_date)]
          .dropna(subset=needed)
          .reset_index(drop=True)
    )
    print(
        f"\nClean panel: rows={len(df)}, dates={df['date'].nunique()}, "
        f"tickers={df['ticker'].nunique()}"
    )

    # 3. Train/test split (по датам)
    all_dates = sorted(df["date"].unique())
    n_train = int(len(all_dates) * TRAIN_RATIO)
    split_date = all_dates[n_train]
    print(f"Split date: {pd.Timestamp(split_date).date()}")

    train_mask_per_row = (df["date"] < split_date).to_numpy()
    df_norm, _params = normalize_features(
        df, feature_cols, train_mask_per_row, method="zscore",
    )

    # 4. Panel tensor + returns matrix
    tensor, dates_list, tickers = prepare_panel_data(df_norm, feature_cols)
    n_train_dates = sum(1 for d in dates_list if d < split_date)
    n_test_dates = len(dates_list) - n_train_dates
    print(
        f"Train dates: {n_train_dates} "
        f"({dates_list[0].date()} → {dates_list[n_train_dates - 1].date()})"
    )
    print(
        f"Test  dates: {n_test_dates} "
        f"({dates_list[n_train_dates].date()} → {dates_list[-1].date()})"
    )

    returns_wide = (
        df.pivot(index="date", columns="ticker", values="log_return")[tickers]
          .reindex(pd.to_datetime(dates_list))
    )

    train_tensor = tensor[:n_train_dates]
    test_tensor = tensor[n_train_dates:]
    train_returns = returns_wide.iloc[:n_train_dates]
    test_returns = returns_wide.iloc[n_train_dates:]

    eval_start = n_train_dates + DRL_LOOKBACK
    eval_dates = pd.DatetimeIndex(dates_list[eval_start:])
    print(
        f"Eval period: {eval_dates[0].date()} → {eval_dates[-1].date()} "
        f"({len(eval_dates)} dates after DRL warmup)"
    )

    # 5. Baselines OOS
    print("\n" + "-" * 78)
    print("RUNNING BASELINES (rolling weights from past only)")
    print("-" * 78)
    baseline_results: dict[str, dict] = {}
    for strat in BASELINE_STRATEGIES:
        weights_full = generate_rolling_baseline_weights(
            returns_wide,
            strategy=strat,
            lookback=BASELINE_LOOKBACK,
            rebalance_frequency=BASELINE_REBALANCE,
        )
        weights_test = weights_full.loc[eval_dates]
        r_test = returns_wide.loc[eval_dates]
        result = run_single_backtest(
            weights=weights_test,
            asset_returns=r_test,
            transaction_cost=TRANSACTION_COST,
            initial_capital=INITIAL_CAPITAL,
            strategy_name=strat,
            weight_lag=0,
            periods_per_year=PERIODS_PER_YEAR,
        )
        baseline_results[strat] = result
        m = result["metrics"]
        print(
            f"  {strat:<22s} Sharpe={m['Sharpe Ratio']:6.3f}  "
            f"Calmar={m['Calmar Ratio']:6.3f}  "
            f"MDD={m['Max Drawdown']:7.3f}  "
            f"FinalEq={m['Final Portfolio Value']:7.4f}"
        )

    # 6. PPO
    print("\n" + "-" * 78)
    print(f"TRAINING PPO  ({PPO_TOTAL_TIMESTEPS} timesteps)")
    print("-" * 78)
    ppo_train_env = _make_env(
        train_tensor, train_returns, dates_list[:n_train_dates], tickers,
        allow_short=False, seed=SEED,
    )
    ppo_agent = PPOAgent(
        obs_shape=ppo_train_env.observation_space.shape,
        action_dim=ppo_train_env.action_space.shape[0],
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        hidden_sizes=PPO_HIDDEN,
        seed=SEED,
    )
    ppo_agent.train(
        ppo_train_env,
        total_timesteps=PPO_TOTAL_TIMESTEPS,
        rollout_steps=PPO_ROLLOUT_STEPS,
        epochs=PPO_EPOCHS,
        batch_size=PPO_BATCH_SIZE,
        log_every=1,
    )

    print("\n  Evaluating PPO on test (deterministic) ...")
    ppo_test_env = _make_env(
        test_tensor, test_returns, dates_list[n_train_dates:], tickers,
        allow_short=False, seed=SEED,
    )
    hist_ppo, weights_ppo = _drl_evaluate_to_weights(
        ppo_agent, ppo_test_env, is_dqn=False,
    )
    ppo_result = _backtest_drl_weights(weights_ppo, returns_wide, "PPO", list(tickers))
    m = ppo_result["metrics"]
    print(
        f"  PPO test:  Sharpe={m['Sharpe Ratio']:6.3f}  "
        f"Calmar={m['Calmar Ratio']:6.3f}  "
        f"MDD={m['Max Drawdown']:7.3f}  "
        f"FinalEq={m['Final Portfolio Value']:7.4f}"
    )

    # 7. DQN
    print("\n" + "-" * 78)
    print(f"TRAINING DQN  ({DQN_TOTAL_TIMESTEPS} timesteps)")
    print("-" * 78)
    dqn_train_env = _make_env(
        train_tensor, train_returns, dates_list[:n_train_dates], tickers,
        allow_short=True, seed=SEED,
    )
    action_set = build_discrete_action_set(
        list(tickers), include_cash=True, include_single_asset=True,
    )
    dqn_agent = DQNAgent(
        obs_shape=dqn_train_env.observation_space.shape,
        n_actions=action_set.shape[0],
        learning_rate=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=DQN_TOTAL_TIMESTEPS // 2,
        buffer_size=DQN_BUFFER_SIZE,
        batch_size=DQN_BATCH_SIZE,
        target_update_frequency=DQN_TARGET_UPDATE_FREQ,
        hidden_sizes=DQN_HIDDEN,
        seed=SEED,
    )
    dqn_agent.train(
        dqn_train_env,
        total_timesteps=DQN_TOTAL_TIMESTEPS,
        action_set=action_set,
        start_learning=DQN_START_LEARNING,
        log_every=1000,
    )

    print("\n  Evaluating DQN on test (greedy) ...")
    dqn_test_env = _make_env(
        test_tensor, test_returns, dates_list[n_train_dates:], tickers,
        allow_short=True, seed=SEED,
    )
    hist_dqn, weights_dqn = _drl_evaluate_to_weights(
        dqn_agent, dqn_test_env, is_dqn=True, action_set=action_set,
    )
    dqn_result = _backtest_drl_weights(weights_dqn, returns_wide, "DQN", list(tickers))
    m = dqn_result["metrics"]
    print(
        f"  DQN test:  Sharpe={m['Sharpe Ratio']:6.3f}  "
        f"Calmar={m['Calmar Ratio']:6.3f}  "
        f"MDD={m['Max Drawdown']:7.3f}  "
        f"FinalEq={m['Final Portfolio Value']:7.4f}"
    )

    # 8. Aggregate
    print("\n" + "-" * 78)
    print("UNIFIED METRICS TABLE (sample = test)")
    print("-" * 78)
    all_results = {**baseline_results, "PPO": ppo_result, "DQN": dqn_result}
    raw_table = aggregate_backtest_metrics(all_results)
    keep = list(METRICS_RENAME.keys())
    table = raw_table[keep].rename(columns=METRICS_RENAME)
    table.insert(0, "sample", "test")
    table.index.name = "strategy"
    table = table.reset_index()

    print(table.round(4).to_string(index=False))

    # 9. Save
    print("\n" + "-" * 78)
    print("SAVING ARTIFACTS")
    print("-" * 78)

    csv_path = out_tables / "unified_comparison.csv"
    md_path = out_tables / "unified_comparison.md"
    table.to_csv(csv_path, index=False)
    try:
        md_text = table.round(4).to_markdown(index=False)
        md_path.write_text(md_text, encoding="utf-8")
    except ImportError:
        md_path.write_text(table.round(4).to_string(index=False), encoding="utf-8")

    hist_ppo.to_csv(out_tables / "ppo_test_returns.csv")
    hist_dqn.to_csv(out_tables / "dqn_test_returns.csv")

    baseline_metrics_only = aggregate_backtest_metrics(baseline_results)
    (
        baseline_metrics_only[keep]
        .rename(columns=METRICS_RENAME)
        .to_csv(out_tables / "baseline_test_metrics.csv")
    )

    # 10. Plots
    fig, ax = plt.subplots(figsize=(13, 6))
    for name, res in all_results.items():
        eq = res["returns"]["equity_curve"]
        ax.plot(eq.index, eq.values, label=name, linewidth=1.4)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("Equity curves — test period (out-of-sample)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_figures / "equity_curves_unified.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 6))
    for name, res in all_results.items():
        net_returns = res["returns"]["net_return"]
        dd = drawdown_curve(net_returns)
        dd.index = res["returns"].index
        ax.plot(dd.index, dd.values, label=name, linewidth=1.4)
    ax.legend(loc="lower left", fontsize=9, ncol=2)
    ax.set_title("Drawdowns — test period (out-of-sample)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_figures / "drawdowns_unified.png", dpi=120)
    plt.close(fig)

    # 11. Sanity & report
    print("\n" + "-" * 78)
    print("SANITY CHECKS")
    print("-" * 78)
    nan_cols = []
    for col in [
        "annualized_return", "annualized_volatility", "sharpe_ratio",
        "max_drawdown", "calmar_ratio", "final_equity",
    ]:
        if table[col].isna().any():
            nan_cols.append(col)
    print(f"  NaN/inf in metrics : {nan_cols if nan_cols else 'none'}")
    print(f"  Strategies         : {list(table['strategy'])}")
    print(f"  Train tensor shape : {train_tensor.shape}")
    print(f"  Test  tensor shape : {test_tensor.shape}")
    print(f"  Eval period length : {len(eval_dates)} days")

    sorted_sharpe = table.sort_values("sharpe_ratio", ascending=False)
    sorted_calmar = table.sort_values("calmar_ratio", ascending=False)
    sorted_mdd = table.sort_values("max_drawdown", ascending=True)

    print("\n  TOP-3 by Sharpe:")
    for _, row in sorted_sharpe.head(3).iterrows():
        print(
            f"    {row['strategy']:<22s} Sharpe={row['sharpe_ratio']:.3f}  "
            f"Calmar={row['calmar_ratio']:.3f}  MDD={row['max_drawdown']:.3f}"
        )
    print(f"  Best by Calmar     : {sorted_calmar.iloc[0]['strategy']} "
          f"(={sorted_calmar.iloc[0]['calmar_ratio']:.3f})")
    print(f"  Worst MDD          : {sorted_mdd.iloc[0]['strategy']} "
          f"(={sorted_mdd.iloc[0]['max_drawdown']:.3f})")

    print("\n  SAVED ARTIFACTS:")
    for p in [
        out_tables / "unified_comparison.csv",
        out_tables / "unified_comparison.md",
        out_tables / "ppo_test_returns.csv",
        out_tables / "dqn_test_returns.csv",
        out_tables / "baseline_test_metrics.csv",
        out_figures / "equity_curves_unified.png",
        out_figures / "drawdowns_unified.png",
    ]:
        rel = p.relative_to(ROOT)
        print(f"    {rel}")

    print("\n" + "=" * 78)
    print("DONE")
    print("=" * 78)


if __name__ == "__main__":
    main()
