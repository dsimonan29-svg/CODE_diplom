# Futures DRL Portfolio

Исследовательский проект к дипломной работе на тему  
**«Методы оптимизации портфеля фьючерсов с использованием глубокого обучения с подкреплением»**.

## Канонический эксперимент ВКР

Итоговые результаты главы 4 получены единым воспроизводимым
контуром:

- официальный скрипт: `scripts/unified_experiment.py`;
- официальная среда: `src/futures_env.py`;
- официальные DRL-агенты: `src/ppo_agent.py` и `src/dqn_agent.py`;
- официальные результаты:
  - `reports/tables/unified_comparison.csv`;
  - `reports/tables/unified_comparison.md`;
  - `reports/figures/equity_curves_unified.png`;
  - `reports/figures/drawdowns_unified.png`;
  - `reports/final_results.md`.

Итоговые результаты ВКР получены не через `stable-baselines3`, а
через собственные PyTorch-реализации PPO и DQN, запускаемые из
`scripts/unified_experiment.py`. Файлы `src/train_ppo.py` и
`src/train_dqn.py` сохранены как альтернативный/экспериментальный
контур и не используются для результатов главы 4.

Конвейер строит воспроизводимый pipeline для:

1. загрузки дневных OHLCV-данных фьючерсов через Yahoo Finance;
2. предобработки и расчёта признаков (без look-ahead bias);
3. построения benchmark-стратегий (Equal Weight, Buy & Hold,
   Min Variance, Mean-Variance, Risk Parity, Inverse Volatility);
4. обучения собственных PyTorch-агентов **PPO** и **DQN** в
   Gymnasium-окружении;
5. единого out-of-sample backtesting и формирования финальных
   артефактов в `reports/`.

## Установка

```bash
cd futures_drl_portfolio
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Требуется Python 3.10+.

## Как воспроизвести финальный эксперимент

```bash
python scripts/unified_experiment.py
```

Команда запускает канонический train/test out-of-sample эксперимент
для главы 4 и формирует ожидаемые выходные файлы:

- `reports/tables/unified_comparison.csv`;
- `reports/tables/unified_comparison.md`;
- `reports/figures/equity_curves_unified.png`;
- `reports/figures/drawdowns_unified.png`;
- `reports/final_results.md`.

## Команды CLI

```bash
python main.py --download              # загрузить raw-данные
python main.py --prepare               # prices, returns, features_panel
python main.py --eda                   # таблицы + графики EDA
python main.py --benchmarks-only       # только классические стратегии
python main.py --train-ppo --fast      # обучить PPO
python main.py --train-dqn --fast      # обучить DQN
python main.py --rolling-backtest --fast
python main.py --generate-report
```

Команды `main.py --train-ppo`, `main.py --train-dqn`,
`src/train_ppo.py` и `src/train_dqn.py` относятся к legacy-контуру
на базе `stable-baselines3`. Они сохранены для сравнения и
экспериментов, но не являются источником итоговых результатов ВКР.

## Структура проекта

```
futures_drl_portfolio/
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
├── data/
│   ├── raw/            # CSV по тикерам + all_futures_raw.csv
│   ├── processed/      # prices.csv, returns.csv, features_panel.csv
│   ├── README.md       # описание данных для воспроизводимости
│   └── reports/        # preprocessing_report.md
├── reports/
│   ├── final_results.md
│   ├── figures/        # итоговые PNG-графики главы 4
│   └── tables/         # unified_comparison.csv/.md
├── scripts/
│   └── unified_experiment.py
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── metrics.py
│   ├── baselines.py
│   ├── backtest.py
│   ├── futures_env.py
│   ├── ppo_agent.py
│   ├── dqn_agent.py
│   └── ...
└── notebooks/
    └── 01_data_check.ipynb ... 05_results.ipynb
```

## Используемые данные

| Тикер | Инструмент |
|---|---|
| ES=F | E-mini S&P 500 Futures |
| NQ=F | Nasdaq 100 Futures |
| YM=F | Dow Jones Futures |
| 6E=F | Euro FX Futures |
| 6J=F | Japanese Yen Futures |
| 6B=F | British Pound Futures |
| 6A=F | Australian Dollar Futures |

Период: `2010-01-01 — 2025-12-31`, частота `daily`.

## Сравниваемые стратегии

- **EqualWeight** — равные веса, ежедневная ребалансировка.
- **BuyAndHold** — в финальном `unified_experiment` реализован как
  статическая равновесная стратегия, совпадающая с `equal_weight`;
  полноценная drift-версия указана как ограничение и направление
  дальнейшей работы.
- **MinVariance** — оптимизация по ковариационной матрице.
- **MeanVariance** — mean-variance с ограничениями.
- **RiskParity** — итеративная схема + fallback на inverse vol.
- **InverseVolatility** — веса обратно пропорциональны исторической
  волатильности.
- **PPO** — continuous-action агент, собственная PyTorch-реализация
  в `src/ppo_agent.py`.
- **DQN** — discrete-action агент, собственная PyTorch-реализация
  в `src/dqn_agent.py`.

Все стратегии учитывают transaction costs `tc_bps × Σ|Δw|` (по умолчанию 5 bps).

## Ключевые файлы результата

- `reports/tables/unified_comparison.csv`
- `reports/tables/unified_comparison.md`
- `reports/figures/equity_curves_unified.png`
- `reports/figures/drawdowns_unified.png`
- `reports/final_results.md`

## Конфигурация

Все параметры собраны в `config.yaml`. В частности:

- `lookback_window`, `train_window_years`, `test_window_years`, `step_years`
- ограничения портфеля: `min_weight`, `max_weight`, `leverage_limit`, `long_only`
- штрафы reward: `lambda_vol`, `lambda_dd`, `lambda_tc`
- параметры PPO/DQN
- `transaction_cost_bps`
- `random_seed`

## Замечания по воспроизводимости

- Все признаки сдвигаются на `shift(1)` — гарантирует отсутствие look-ahead bias.
- В rolling-backtest train и test не пересекаются по датам.
- `random_seed` зашит в `config.yaml`; в каждом окне seed увеличивается на индекс окна для разнообразия инициализации.
- Для точного воспроизведения результатов главы 4 используйте
  сохранённый файл `data/raw/all_futures_raw.csv`; повторная загрузка
  через `yfinance` может дать небольшие отличия из-за обновления
  исторических данных поставщиком.

## Legacy-контур

Файлы `src/train_ppo.py`, `src/train_dqn.py`, `src/portfolio_env.py`,
`src/rolling_backtest.py` и `src/benchmarks.py`, а также команды
`main.py --train-ppo`, `main.py --train-dqn` и
`main.py --rolling-backtest`, относятся к legacy/exploratory pipeline.
Этот контур использует `stable-baselines3` и старую среду, сохранён для
исследовательских проверок и обратной совместимости, но не используется
для итоговых результатов главы 4.

## Sentiment-модуль

В `src/features.py` реализована заглушка `add_sentiment_features()`. Базовый эксперимент проводится без sentiment (нейтральный score = 0). Для подгрузки внешних данных подайте CSV формата `date, ticker, sentiment_score`.
