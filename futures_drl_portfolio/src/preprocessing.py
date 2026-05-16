"""Предобработка данных фьючерсов.

Модуль предоставляет два независимых API:

1.  Старый wide-format pipeline (``preprocess``, ``load_processed``).
    Используется большинством существующих модулей
    (``features``, ``eda``, ``report_generator``, ``train_dqn``,
    ``train_ppo``, ``rolling_backtest``). Сохраняется без изменений.

2.  Новый long-format toolbox: ``calculate_returns``, ``align_assets``,
    ``handle_missing_values``, ``normalize_features``,
    ``apply_normalization``, ``prepare_panel_data``. Работает с
    long-таблицей, которую отдаёт ``data_loader.load_price_data``,
    и предназначен для использования в ``features.py``,
    ``baselines.py``, ``futures_env.py``, ``backtest.py``.

Главные инварианты нового API:
- никогда не используются будущие наблюдения (no look-ahead bias);
- тикеры обрабатываются раздельно (никакого pollination между ними);
- нормализация fit-ится строго на train-маске, transform — на всём df;
- технические индикаторы здесь не считаются (это зона ``features.py``);
- логика rolling-window backtesting здесь не реализуется
  (это зона ``backtest.py``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .utils import get_logger, get_paths, load_config, safe_to_csv

logger = get_logger("preprocessing")

ArrayMask = Union[pd.Series, np.ndarray, List[bool]]


# ---------------------------------------------------------------------------
# Внутренние утилиты для long-format API
# ---------------------------------------------------------------------------

def _require_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    """Проверить, что в DataFrame присутствуют все нужные колонки."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Отсутствуют обязательные колонки: {missing}. "
            f"Доступные: {list(df.columns)}."
        )


def _ensure_mask(mask: ArrayMask, expected_len: int) -> np.ndarray:
    """Привести train_mask к булевому ``np.ndarray`` нужной длины."""
    if isinstance(mask, pd.Series):
        arr = mask.to_numpy()
    elif isinstance(mask, np.ndarray):
        arr = mask
    else:
        arr = np.asarray(list(mask))
    if arr.dtype != bool:
        arr = arr.astype(bool)
    if arr.shape != (expected_len,):
        raise ValueError(
            f"train_mask длины {arr.shape}, ожидается ({expected_len},)."
        )
    if not arr.any():
        raise ValueError("train_mask полностью False — не на чем обучать нормализатор.")
    return arr


# ---------------------------------------------------------------------------
# Чтение raw-данных в wide-формат
# ---------------------------------------------------------------------------

def _load_long_raw() -> pd.DataFrame:
    paths = get_paths()
    fp = paths.data_raw / "all_futures_raw.csv"
    if not fp.exists():
        raise FileNotFoundError(
            f"Нет файла {fp}. Запусти `python main.py --download`."
        )
    df = pd.read_csv(fp, parse_dates=["Date"])
    return df


def _wide_close(long: pd.DataFrame) -> pd.DataFrame:
    """Из long-таблицы достать матрицу close-цен.

    Используем Adjusted Close при наличии, иначе Close.
    """
    long = long.copy()
    if "Adj Close" in long.columns:
        long["Price"] = long["Adj Close"].fillna(long["Close"])
    else:
        long["Price"] = long["Close"]
    wide = long.pivot_table(index="Date", columns="Ticker", values="Price", aggfunc="last")
    wide = wide.sort_index()
    return wide


# ---------------------------------------------------------------------------
# Основная обработка
# ---------------------------------------------------------------------------

def preprocess() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Сформировать выровненные prices / returns / log_returns.

    Логика:
    - выбрать Adjusted Close при наличии;
    - выровнять все тикеры по общему календарю (intersection);
    - forward-fill цен (без forward-fill доходностей);
    - удалить начальные строки, где слишком много пропусков;
    - доходности рассчитываются после выравнивания.
    """
    cfg = load_config()
    paths = get_paths()

    long = _load_long_raw()
    prices_full = _wide_close(long)

    expected = list(cfg["tickers"]) + list(cfg.get("optional_tickers", []) or [])
    available = [t for t in expected if t in prices_full.columns]
    missing = sorted(set(expected) - set(available))
    if missing:
        logger.warning("Отсутствуют тикеры в raw-данных: %s", missing)

    prices_full = prices_full[available]

    # Удаляем тикеры со слишком короткой историей или поздним стартом —
    # иначе при выравнивании по common-calendar теряем годы данных.
    # Обязательные (cfg["tickers"]) не выкидываем, только пишем предупреждение.
    optional = list(cfg.get("optional_tickers", []) or [])
    overall_start = pd.to_datetime(cfg.get("start_date", "2010-01-01"))
    max_late_start_days = 365  # допустимое отставание старта (1 год)
    too_short: list = []
    for tk in available:
        s = prices_full[tk].dropna()
        if len(s) < 2:
            tk_start = overall_start
        else:
            tk_start = s.index.min()
        late_days = max(0, (tk_start - overall_start).days)
        if late_days > max_late_start_days and tk in optional:
            too_short.append(tk)
            logger.warning(
                "Optional %s стартует %s — позже базы (%s) — будет исключён",
                tk, tk_start.date(), overall_start.date(),
            )
        elif late_days > max_late_start_days:
            logger.warning(
                "Required %s стартует позже базы (%s vs %s)",
                tk, tk_start.date(), overall_start.date(),
            )
    if too_short:
        prices_full = prices_full.drop(columns=too_short)
        available = [t for t in available if t not in too_short]

    max_missing = float(cfg.get("max_missing_fraction", 0.10))

    # 1. Forward fill для редких внутренних пропусков (< max_missing_fraction)
    prices_ffill = prices_full.ffill(limit=5)

    # 2. Обрезаем начало периода: ждём пока появится хотя бы (1 - max_missing) тикеров
    available_count = prices_ffill.notna().sum(axis=1)
    threshold = int(np.ceil((1.0 - max_missing) * len(available)))
    valid_idx = available_count[available_count >= threshold].index
    if len(valid_idx) == 0:
        raise RuntimeError("После выравнивания не осталось валидных строк.")
    prices = prices_ffill.loc[valid_idx[0]:].copy()

    # 3. После старта тоже даём forward-fill, но не более 5 дней подряд
    prices = prices.ffill(limit=5)

    # 4. Считаем доходности (без ffill)
    returns = prices.pct_change()
    log_returns = np.log(prices / prices.shift(1))

    # 5. Первая строка returns всегда NaN — удаляем
    returns = returns.iloc[1:]
    log_returns = log_returns.iloc[1:]
    # для согласованности дат: prices синхронизуем с returns
    prices = prices.loc[returns.index]

    # 6. Если остались колонки полностью NaN — выкинуть
    drop_cols = [c for c in prices.columns if prices[c].isna().all()]
    if drop_cols:
        logger.warning("Удалены полностью пустые тикеры: %s", drop_cols)
        prices = prices.drop(columns=drop_cols)
        returns = returns.drop(columns=drop_cols)
        log_returns = log_returns.drop(columns=drop_cols)

    # 7. Сохраняем
    safe_to_csv(prices, paths.data_processed / "prices.csv")
    safe_to_csv(returns, paths.data_processed / "returns.csv")
    safe_to_csv(log_returns, paths.data_processed / "log_returns.csv")

    # 8. Отчёт
    _write_preprocessing_report(prices, returns, missing, drop_cols)

    logger.info(
        "Готово: prices=%s, returns=%s, активов=%d",
        prices.shape, returns.shape, prices.shape[1],
    )
    return prices, returns, log_returns


def _write_preprocessing_report(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    missing_in_raw: list,
    dropped_full_nan: list,
) -> None:
    paths = get_paths()
    md = ["# Preprocessing report", ""]
    md.append(f"- Период данных: {prices.index.min().date()} — {prices.index.max().date()}")
    md.append(f"- Количество дней: {len(prices)}")
    md.append(f"- Активов после очистки: {prices.shape[1]}")
    md.append(f"- Тикеры: {', '.join(prices.columns)}")
    if missing_in_raw:
        md.append(f"- Отсутствуют в raw-данных: {', '.join(missing_in_raw)}")
    if dropped_full_nan:
        md.append(f"- Удалены пустые столбцы: {', '.join(dropped_full_nan)}")
    md.append("")
    md.append("## Пропуски (после очистки)")
    md.append("")
    miss = prices.isna().sum()
    miss_ret = returns.isna().sum()
    md.append("| Ticker | NaN prices | NaN returns |")
    md.append("|---|---|---|")
    for tk in prices.columns:
        md.append(f"| {tk} | {int(miss.get(tk, 0))} | {int(miss_ret.get(tk, 0))} |")

    out = paths.data_reports / "preprocessing_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    logger.info("Отчёт сохранён: %s", out)


# ---------------------------------------------------------------------------

def load_processed() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загрузить уже обработанные таблицы."""
    paths = get_paths()
    prices = pd.read_csv(paths.data_processed / "prices.csv", index_col=0, parse_dates=True)
    returns = pd.read_csv(paths.data_processed / "returns.csv", index_col=0, parse_dates=True)
    log_returns = pd.read_csv(paths.data_processed / "log_returns.csv", index_col=0, parse_dates=True)
    return prices, returns, log_returns


# ===========================================================================
# Long-format API (канонический toolbox под промт)
# ===========================================================================

def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Посчитать лог-доходности по каждому тикеру отдельно.

    Внутри каждого тикера ряд сортируется по ``date`` и считается
    ``log_return_t = ln(close_t / close_{t-1})``. Первое наблюдение
    каждого тикера получает ``NaN`` (no past). Никаких строк функция
    молча не удаляет.

    Parameters
    ----------
    df:
        Long-таблица минимум с колонками ``date``, ``ticker``, ``close``.

    Returns
    -------
    pd.DataFrame
        Копия исходной таблицы с дополнительной колонкой ``log_return``,
        отсортированная по ``(date, ticker)``.

    Raises
    ------
    ValueError
        Если отсутствуют обязательные колонки или ``close`` нечисловой.
    """
    _require_columns(df, ["date", "ticker", "close"])
    if not pd.api.types.is_numeric_dtype(df["close"]):
        raise ValueError("Колонка 'close' должна быть числовой.")

    out = df.copy()
    out = out.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    prev_close = out.groupby("ticker", sort=False)["close"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["log_return"] = np.log(out["close"] / prev_close)
    out = out.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    return out


def align_assets(df: pd.DataFrame, method: str = "inner") -> pd.DataFrame:
    """Синхронизировать временные ряды тикеров по общему календарю.

    - ``method="inner"`` оставляет только даты, на которые присутствуют
      ВСЕ тикеры (intersection date sets);
    - ``method="outer"`` достраивает полную решётку ``(date, ticker)``,
      пропуски заполняются ``NaN`` (для последующего ``handle_missing_values``).

    После выравнивания на каждой дате гарантировано одинаковое число
    тикеров; если это не так — поднимается ``ValueError`` (sanity check).

    Returns
    -------
    pd.DataFrame
        Long-таблица, отсортированная по ``(date, ticker)``.
    """
    if method not in ("inner", "outer"):
        raise ValueError(f"Неизвестный method='{method}'. Допустимо: 'inner', 'outer'.")
    _require_columns(df, ["date", "ticker"])

    tickers = sorted(df["ticker"].astype(str).unique())
    if not tickers:
        raise ValueError("В таблице нет ни одного тикера.")

    n_before = len(df)
    if method == "inner":
        date_sets = [set(df.loc[df["ticker"] == t, "date"]) for t in tickers]
        common = sorted(set.intersection(*date_sets)) if date_sets else []
        if not common:
            raise ValueError(
                "align_assets(method='inner'): пересечение дат пусто — "
                "нет ни одной даты, на которой присутствуют все тикеры."
            )
        out = df[df["date"].isin(common)].copy()
    else:
        all_dates = pd.to_datetime(sorted(df["date"].unique()))
        idx = pd.MultiIndex.from_product([all_dates, tickers], names=["date", "ticker"])
        out = (
            df.set_index(["date", "ticker"])
              .sort_index()
              .reindex(idx)
              .reset_index()
        )

    counts = out.groupby("date")["ticker"].nunique()
    if counts.nunique() > 1:
        raise ValueError(
            "После align на разных датах присутствует разное число тикеров: "
            f"min={int(counts.min())}, max={int(counts.max())}."
        )

    n_after = len(out)
    logger.info(
        "align_assets(method='%s'): %d -> %d строк, %d тикеров, %d дат.",
        method, n_before, n_after, len(tickers), counts.size,
    )
    return out.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame, method: str = "ffill",
                          limit: Optional[int] = None) -> pd.DataFrame:
    """Обработать пропуски отдельно по каждому тикеру.

    Parameters
    ----------
    method:
        - ``"ffill"`` — forward fill, разрешён по умолчанию (использует
          только прошлые значения, look-ahead bias отсутствует);
        - ``"drop"`` — удалить строки с NaN в feature-колонках; число
          удалённых пишется в лог;
        - ``"bfill"`` — **запрещён в backtest/обучении**, использует
          БУДУЩИЕ значения и вносит look-ahead bias. Допустим только
          для разведочного анализа; при выборе пишется WARNING в лог.
    limit:
        Максимальное число последовательных NaN, которые будут заполнены.
        ``None`` означает без ограничения.

    Returns
    -------
    pd.DataFrame
        Long-таблица той же структуры; первое наблюдение каждого тикера
        при ``ffill`` остаётся NaN, если у него нет более раннего значения.
    """
    valid = {"ffill", "drop", "bfill"}
    if method not in valid:
        raise ValueError(f"Неизвестный method='{method}'. Допустимо: {sorted(valid)}.")
    _require_columns(df, ["date", "ticker"])

    if method == "bfill":
        logger.warning(
            "handle_missing_values(method='bfill') использует БУДУЩИЕ значения "
            "и создаёт look-ahead bias. Не применять в backtesting и обучении DRL."
        )

    out = df.copy()
    out = out.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    feature_cols = [c for c in out.columns if c not in ("date", "ticker")]

    if not feature_cols:
        return out.sort_values(["date", "ticker"]).reset_index(drop=True)

    if method == "drop":
        n_before = len(out)
        out = out.dropna(subset=feature_cols, how="any").reset_index(drop=True)
        n_dropped = n_before - len(out)
        if n_dropped > 0:
            logger.info(
                "handle_missing_values(method='drop'): удалено %d строк с NaN.",
                n_dropped,
            )
    else:
        fill_fn = "ffill" if method == "ffill" else "bfill"
        out[feature_cols] = (
            out.groupby("ticker", sort=False, group_keys=False)[feature_cols]
               .apply(lambda g: getattr(g, fill_fn)(limit=limit))
        )

    return out.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


def normalize_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    train_mask: ArrayMask,
    method: str = "zscore",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Подогнать нормализатор по train-маске и применить ко всему df.

    Параметры (mean/std или min/max) вычисляются ИСКЛЮЧИТЕЛЬНО на строках
    ``df[train_mask]``. На test-данные они не смотрят. Это критично для
    rolling-window backtesting: для каждого окна нужно отдельно вызвать
    ``normalize_features`` на train, а на test применять ``apply_normalization``
    с уже сохранёнными ``params``.

    Колонки ``date`` и ``ticker`` не нормализуются (и явно запрещены
    в ``feature_cols``).

    Parameters
    ----------
    method:
        - ``"zscore"`` — ``(x - mean) / std`` (mean/std с ddof=1 на train);
        - ``"minmax"`` — ``(x - min) / (max - min)`` на train.

    Returns
    -------
    (pd.DataFrame, dict)
        Нормализованный df (копия входа) и словарь параметров с ключом
        ``"method"`` и набором статистик по каждой ``feature_col``.
        Словарь пригоден для сохранения и повторного использования
        в ``apply_normalization``.
    """
    valid = {"zscore", "minmax"}
    if method not in valid:
        raise ValueError(f"Неизвестный method='{method}'. Допустимо: {sorted(valid)}.")
    if not feature_cols:
        raise ValueError("feature_cols не должен быть пустым.")
    forbidden = {"date", "ticker"}
    bad = [c for c in feature_cols if c in forbidden]
    if bad:
        raise ValueError(f"Колонки {bad} не подлежат нормализации.")
    _require_columns(df, list(feature_cols))

    mask = _ensure_mask(train_mask, len(df))
    train_df = df.loc[mask, feature_cols]

    for c in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"Колонка '{c}' должна быть числовой для нормализации.")

    params: Dict[str, Any] = {"method": method, "feature_cols": list(feature_cols)}

    if method == "zscore":
        mu = train_df.mean(axis=0)
        sigma = train_df.std(axis=0, ddof=1)
        zero_std = sigma[(sigma == 0) | sigma.isna()].index.tolist()
        if zero_std:
            logger.warning(
                "normalize_features(zscore): нулевое std на train для колонок %s "
                "— заменяю на 1.0, чтобы избежать деления на ноль.", zero_std,
            )
            sigma = sigma.replace(0, 1.0).fillna(1.0)
        params["mean"] = {c: float(mu[c]) for c in feature_cols}
        params["std"] = {c: float(sigma[c]) for c in feature_cols}
    else:
        mn = train_df.min(axis=0)
        mx = train_df.max(axis=0)
        rng = mx - mn
        zero_rng = rng[(rng == 0) | rng.isna()].index.tolist()
        if zero_rng:
            logger.warning(
                "normalize_features(minmax): нулевой диапазон на train для колонок %s "
                "— заменяю range на 1.0.", zero_rng,
            )
            rng = rng.replace(0, 1.0).fillna(1.0)
        params["min"] = {c: float(mn[c]) for c in feature_cols}
        params["range"] = {c: float(rng[c]) for c in feature_cols}

    out = apply_normalization(df, feature_cols, params)
    return out, params


def apply_normalization(
    df: pd.DataFrame,
    feature_cols: List[str],
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Применить уже посчитанные параметры нормализации.

    Используется в rolling-window backtesting: на train-окне один раз
    вызывается ``normalize_features``, ``params`` сохраняются и затем
    применяются к каждому test-окну через ``apply_normalization``.
    """
    method = params.get("method")
    if method not in ("zscore", "minmax"):
        raise ValueError(
            f"params['method']='{method}' не поддерживается. Используйте 'zscore' или 'minmax'."
        )
    _require_columns(df, list(feature_cols))

    out = df.copy()
    if method == "zscore":
        mean_map = params["mean"]
        std_map = params["std"]
        for c in feature_cols:
            if c not in mean_map or c not in std_map:
                raise ValueError(f"params не содержит mean/std для колонки '{c}'.")
            std_c = std_map[c] if std_map[c] != 0 else 1.0
            out[c] = (out[c] - mean_map[c]) / std_c
    else:
        min_map = params["min"]
        rng_map = params["range"]
        for c in feature_cols:
            if c not in min_map or c not in rng_map:
                raise ValueError(f"params не содержит min/range для колонки '{c}'.")
            rng_c = rng_map[c] if rng_map[c] != 0 else 1.0
            out[c] = (out[c] - min_map[c]) / rng_c
    return out


def prepare_panel_data(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[np.ndarray, List[pd.Timestamp], List[str]]:
    """Превратить long-таблицу в panel-tensor ``(n_dates, n_tickers, n_features)``.

    Порядок ``tickers`` — стабильный (sorted, лексикографически).
    Порядок ``dates`` — возрастающий.

    Если в panel'е остаются пропуски — поднимается ``ValueError``: до
    вызова этой функции вход должен быть пропущен через ``align_assets``
    + ``handle_missing_values``.

    Returns
    -------
    (np.ndarray, list[pd.Timestamp], list[str])
        - тензор формы ``(n_dates, n_tickers, n_features)``;
        - список дат в возрастающем порядке;
        - список тикеров в стабильном порядке.
    """
    if not feature_cols:
        raise ValueError("feature_cols не должен быть пустым.")
    _require_columns(df, ["date", "ticker"] + list(feature_cols))

    indexed = df.set_index(["date", "ticker"])
    if indexed.index.has_duplicates:
        n_dups = int(indexed.index.duplicated().sum())
        raise ValueError(
            f"Найдено {n_dups} дубликатов по (date, ticker). "
            "Очистите вход перед prepare_panel_data."
        )

    dates = list(pd.to_datetime(sorted(df["date"].unique())))
    tickers = sorted(df["ticker"].astype(str).unique())
    n_dates, n_tickers, n_feats = len(dates), len(tickers), len(feature_cols)

    full_idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    aligned = indexed.reindex(full_idx)

    nan_mask = aligned[feature_cols].isna()
    if nan_mask.any().any():
        n_nan = int(nan_mask.sum().sum())
        raise ValueError(
            f"prepare_panel_data: panel содержит {n_nan} NaN. "
            "Сначала примените align_assets() и handle_missing_values()."
        )

    tensor = (
        aligned[feature_cols]
        .to_numpy(dtype=float)
        .reshape(n_dates, n_tickers, n_feats)
    )
    logger.info(
        "prepare_panel_data: tensor shape=%s (dates=%d, tickers=%d, features=%d).",
        tensor.shape, n_dates, n_tickers, n_feats,
    )
    return tensor, dates, list(tickers)


# ===========================================================================
# Sanity-check / smoke-test
# ===========================================================================

def _sanity_check_long_api() -> None:
    """Минимальная проверка корректности нового long-format API.

    Используется как smoke-test при ``python -m src.preprocessing``.
    """
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=10)
    tickers = ["A", "B"]
    rows = []
    for t in tickers:
        prices = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
        for d, p in zip(dates, prices):
            rows.append({"date": d, "ticker": t, "open": p, "high": p, "low": p,
                         "close": float(p), "volume": 1000})
    df = pd.DataFrame(rows)

    df.loc[(df["ticker"] == "A") & (df["date"] == dates[3]), "close"] = np.nan

    print("=== calculate_returns ===")
    df_ret = calculate_returns(df)
    first_rows = (
        df_ret.sort_values(["ticker", "date"], kind="mergesort")
              .groupby("ticker", group_keys=False)
              .head(1)
    )
    assert first_rows["log_return"].isna().all(), (
        "Первая log_return каждого тикера должна быть NaN."
    )
    print("  OK: первая log_return = NaN по каждому тикеру.")

    print("\n=== align_assets ===")
    df_outer = align_assets(df, method="outer")
    counts = df_outer.groupby("date")["ticker"].nunique()
    assert counts.nunique() == 1, "После outer-align число тикеров не одинаково."
    print(f"  OK: outer -> {len(df_outer)} строк, {counts.iloc[0]} тикеров на дату.")

    print("\n=== handle_missing_values (ffill) ===")
    df_filled = handle_missing_values(df_outer, method="ffill")
    n_nan_before = int(df_outer["close"].isna().sum())
    n_nan_after = int(df_filled["close"].isna().sum())
    print(f"  close NaN: {n_nan_before} -> {n_nan_after}")

    print("\n=== normalize_features (fit only on train) ===")
    n = len(df_filled)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[: n // 2] = True
    df_norm, params = normalize_features(df_filled, ["close", "volume"],
                                         train_mask, method="zscore")
    train_close = df_norm.loc[train_mask, "close"]
    print(f"  train close mean = {train_close.mean():.4f} (expected ~0)")
    print(f"  train close std  = {train_close.std(ddof=1):.4f} (expected ~1)")
    print(f"  params keys: {list(params.keys())}")

    print("\n=== apply_normalization (re-apply same params) ===")
    df_norm2 = apply_normalization(df_filled, ["close", "volume"], params)
    diff = (df_norm[["close", "volume"]] - df_norm2[["close", "volume"]]).abs().max().max()
    assert diff < 1e-12, "apply_normalization не воспроизводит результат."
    print(f"  OK: max abs diff = {diff:.2e}")

    print("\n=== prepare_panel_data ===")
    df_for_panel = handle_missing_values(df_outer, method="ffill")
    df_for_panel = df_for_panel.dropna(subset=["close"]).reset_index(drop=True)
    tensor, panel_dates, panel_tickers = prepare_panel_data(
        df_for_panel, ["open", "high", "low", "close", "volume"]
    )
    print(f"  tensor shape = {tensor.shape}")
    print(f"  tickers      = {panel_tickers}")
    print(f"  dates[0..2]  = {[d.date() for d in panel_dates[:3]]}")
    assert tensor.shape == (len(panel_dates), len(panel_tickers), 5)
    print("  OK: shape == (n_dates, n_tickers, n_features).")


if __name__ == "__main__":
    import sys
    if "--sanity" in sys.argv:
        _sanity_check_long_api()
    else:
        preprocess()
