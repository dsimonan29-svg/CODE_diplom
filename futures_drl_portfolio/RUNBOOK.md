# RUNBOOK

## 1. Быстрая проверка за 5 минут

```bash
python -m src.metrics
python -m src.preprocessing --sanity
python -m src.features --sanity
python -m src.futures_env
python -m src.ppo_agent
python -m src.dqn_agent
```

Эти команды проверяют импорты, формы данных, базовые sanity checks и
smoke-training для ключевых модулей канонического pipeline.

## 2. Воспроизведение финального эксперимента

```bash
python scripts/unified_experiment.py
```

Ожидаемые артефакты:

- `reports/tables/unified_comparison.csv`
- `reports/tables/unified_comparison.md`
- `reports/figures/equity_curves_unified.png`
- `reports/figures/drawdowns_unified.png`
- `reports/final_results.md`

## 3. Канонический pipeline ВКР

`data_loader` → `preprocessing` → `features` → `baselines` →
`futures_env` → `ppo_agent` / `dqn_agent` → `backtest` → `metrics` →
`reports`

Канонический запуск для главы 4 находится в
`scripts/unified_experiment.py`.

## 4. Legacy-контур

`src/train_ppo.py`, `src/train_dqn.py`, `src/portfolio_env.py` и
команды `main.py --train-ppo` / `main.py --train-dqn` относятся к
SB3 legacy-контуру. Он сохранён для альтернативных экспериментов и
не используется для итоговых результатов главы 4.

## 5. Данные

Для точного воспроизведения нужен файл:

`data/raw/all_futures_raw.csv`

Если файла нет, его нужно восстановить через загрузку Yahoo Finance /
`yfinance`, но результаты могут слегка отличаться из-за обновления
исторических рядов поставщиком данных.
