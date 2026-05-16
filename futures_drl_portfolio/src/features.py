"""Расчёт ценовых, технических и портфельных признаков.

Модуль предоставляет два независимых API:

1.  Старый wide-format pipeline (``build_features``, ``load_features``,
    ``build_asset_features``, ``build_cross_asset_features``,
    ``add_sentiment_features``). Используется существующими модулями
    (``train_dqn``, ``train_ppo``, ``rolling_backtest``,
    ``report_generator``, CLI ``main.py --prepare``). Сохраняется
    без изменений.
2.  Новый long-format API: ``add_return_features``, ``add_trend_indicators``,
    ``add_rsi``, ``add_macd``, ``add_bollinger_bands``, ``add_atr``,
    ``add_volume_features``, ``add_all_features``, ``get_feature_columns``.
    Принимает long-таблицу
    ``[date, ticker, open, high, low, close, volume, log_return, ...]``,
    которую отдают ``data_loader.load_price_data`` и
    ``preprocessing.calculate_returns``. Возвращает обогащённую
    long-таблицу той же структуры.

Главные инварианты нового API
-----------------------------
- никаких centered rolling и никакого bfill;
- все индикаторы считаются ИНДИВИДУАЛЬНО по каждому ``ticker``
  через ``groupby("ticker", group_keys=False)``;
- никаких глобальных статистик по всему датасету;
- начальные NaN из-за warm-up окон сохраняются (rolling ``min_periods=window``);
- технические индикаторы НЕ нормализуются здесь — это зона
  ``preprocessing.normalize_features``;
- никакой логики backtesting — это зона ``backtest.py``.

Все признаки строятся на информации, известной к моменту t (или сдвинутой
дальше через shift в зависимости от функции). За дополнительный
shift(1) для подачи в DRL-агента отвечает caller.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .preprocessing import load_processed
from .utils import get_logger, get_paths, load_config, safe_to_csv

logger = get_logger("features")

#: Базовые колонки long-таблицы (исключаются из feature-списка).
BASE_COLUMNS = frozenset({
    "date", "ticker", "open", "high", "low", "close", "volume",
    "log_return", "adj_close",
})


# ---------------------------------------------------------------------------
# Базовые индикаторы
# ---------------------------------------------------------------------------

def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / n, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / n, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    return macd, sig, hist


def _bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    ma = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std()
    upper = ma + k * sd
    lower = ma - k * sd
    z = (close - ma) / sd.replace(0, np.nan)
    return upper, ma, lower, z


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


# ---------------------------------------------------------------------------
# Per-asset признаки
# ---------------------------------------------------------------------------

def build_asset_features(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Создать панель признаков (long-формат) для каждого актива.

    Возвращает DataFrame с MultiIndex (Date, Ticker) и колонками-признаками.
    """
    feats = []
    for tk in prices.columns:
        p = prices[tk].astype(float)
        r = returns[tk].astype(float)
        log_r = np.log(p / p.shift(1))

        df = pd.DataFrame(index=p.index)
        df["ret"] = r
        df["log_ret"] = log_r
        for n in (5, 10, 20, 60):
            df[f"ret_{n}"] = p.pct_change(n)
            df[f"mom_{n}"] = (p / p.shift(n)) - 1.0
            df[f"vol_{n}"] = r.rolling(n, min_periods=n).std()
        for n in (10, 20, 50):
            df[f"sma_{n}"] = _sma(p, n) / p - 1.0          # отклонение цены от SMA
            df[f"ema_{n}"] = _ema(p, n) / p - 1.0
        df["rsi_14"] = _rsi(p, 14)
        macd, sig, hist = _macd(p)
        df["macd"] = macd
        df["macd_sig"] = sig
        df["macd_hist"] = hist
        ub, mb, lb, bbz = _bollinger(p, 20, 2.0)
        df["bb_z"] = bbz

        df["ticker"] = tk
        df["price"] = p
        df.index.name = "Date"
        feats.append(df)

    panel = pd.concat(feats, axis=0)
    panel = panel.set_index("ticker", append=True).swaplevel(0, 1).sort_index()
    panel.index.names = ["Ticker", "Date"]
    return panel


# ---------------------------------------------------------------------------
# Cross-asset признаки
# ---------------------------------------------------------------------------

def build_cross_asset_features(returns: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Построить cross-asset признаки на единой временной оси.

    - average rolling correlation;
    - rolling volatility равновзвешенного портфеля (proxy режима рынка).
    """
    rets = returns.dropna(how="all")
    eq_w_ret = rets.mean(axis=1)
    market_vol = eq_w_ret.rolling(window, min_periods=window).std()

    n = rets.shape[1]
    avg_corr = pd.Series(index=rets.index, dtype=float)
    if n >= 2:
        for i, end in enumerate(rets.index):
            if i + 1 < window:
                continue
            sub = rets.iloc[i + 1 - window: i + 1]
            corr = sub.corr().values
            iu = np.triu_indices(n, k=1)
            avg_corr.iloc[i] = np.nanmean(corr[iu])
    cross = pd.DataFrame({
        "avg_corr": avg_corr,
        "market_vol": market_vol,
        "market_ret": eq_w_ret,
    })
    return cross


# ---------------------------------------------------------------------------
# Sentiment-заглушка
# ---------------------------------------------------------------------------

def add_sentiment_features(
    panel: pd.DataFrame,
    sentiment_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Добавить sentiment-признак.

    Если CSV не передан — добавляет нулевой neutral score и пишет
    предупреждение в лог. CSV должен иметь колонки: date, ticker, sentiment_score.
    """
    panel = panel.copy()
    if sentiment_csv is None or not Path(sentiment_csv).exists():
        logger.info(
            "Sentiment-данных нет — используется нейтральный score=0. "
            "Подгрузить можно через CSV (date, ticker, sentiment_score)."
        )
        panel["sentiment"] = 0.0
        return panel

    s = pd.read_csv(sentiment_csv, parse_dates=["date"])
    s = s.rename(columns={"date": "Date", "ticker": "Ticker"})
    s = s.set_index(["Ticker", "Date"]).sort_index()["sentiment_score"]
    s.name = "sentiment"
    panel = panel.join(s, how="left")
    panel["sentiment"] = panel["sentiment"].fillna(0.0)
    return panel


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_features(save: bool = True) -> pd.DataFrame:
    """Собрать панель признаков и сохранить её.

    Все признаки шифтятся на 1 день, чтобы исключить look-ahead.
    Колонки price/ret/log_ret оставляем без shift — это «факт дня t»,
    но во всех ML-pipeline мы используем именно shifted-фичи.
    """
    cfg = load_config()
    paths = get_paths()

    prices, returns, _ = load_processed()
    panel = build_asset_features(prices, returns)

    feature_cols = [
        c for c in panel.columns
        if c not in ("price", "ret", "log_ret")
    ]
    panel_shifted = panel.copy()
    panel_shifted[feature_cols] = panel.groupby(level="Ticker")[feature_cols].shift(1)

    panel_shifted = add_sentiment_features(panel_shifted)

    cross = build_cross_asset_features(returns, window=cfg.get("lookback_window", 60))
    cross_shifted = cross.shift(1)
    cross_shifted.columns = [f"cross_{c}" for c in cross_shifted.columns]
    panel_shifted = panel_shifted.join(cross_shifted, on="Date")

    panel_shifted = panel_shifted.dropna(how="all")

    if save:
        out = paths.data_processed / "features_panel.csv"
        panel_shifted.reset_index().to_csv(out, index=False)
        logger.info("Сохранён %s (%d строк, %d колонок)", out, len(panel_shifted), panel_shifted.shape[1])

    return panel_shifted


def load_features() -> pd.DataFrame:
    paths = get_paths()
    fp = paths.data_processed / "features_panel.csv"
    if not fp.exists():
        raise FileNotFoundError(f"Нет файла {fp}. Запусти `python main.py --prepare`.")
    panel = pd.read_csv(fp, parse_dates=["Date"])
    panel = panel.set_index(["Ticker", "Date"]).sort_index()
    return panel


# ===========================================================================
# Long-format API (канонический toolbox под промт)
# ===========================================================================

def _require_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Отсутствуют обязательные колонки: {missing}. "
            f"Доступны: {list(df.columns)}."
        )


def _sort_by_ticker_date(df: pd.DataFrame) -> pd.DataFrame:
    """Каноническая сортировка long-таблицы для groupby-операций."""
    return df.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)


def _restore_canonical_order(df: pd.DataFrame) -> pd.DataFrame:
    """Привести long-таблицу к каноническому порядку (date, ticker)."""
    return df.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


def add_return_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 60),
) -> pd.DataFrame:
    """Добавить momentum / cumulative log-returns / rolling vol per ticker.

    Для каждого окна ``w`` создаются колонки:

    * ``momentum_w``      = ``close_t / close_{t-w} - 1``;
    * ``cum_log_ret_w``   = ``sum(log_return_{t-w+1..t})``;
    * ``mean_ret_w``      = rolling mean of log_return;
    * ``vol_w``           = rolling std (ddof=1) of log_return.

    Все rolling операции — trailing (``centered=False``) и считаются
    отдельно по каждому ``ticker``.
    """
    _require_columns(df, ["date", "ticker", "close", "log_return"])
    if not windows:
        raise ValueError("`windows` не должен быть пустым.")

    out = _sort_by_ticker_date(df.copy())
    g_close = out.groupby("ticker", sort=False, group_keys=False)["close"]
    g_logr = out.groupby("ticker", sort=False, group_keys=False)["log_return"]

    for w in windows:
        if w <= 0:
            raise ValueError(f"window должен быть положительным, получено {w}.")
        out[f"momentum_{w}"] = g_close.transform(
            lambda s, k=w: s / s.shift(k) - 1.0
        )
        out[f"cum_log_ret_{w}"] = g_logr.transform(
            lambda s, k=w: s.rolling(k, min_periods=k).sum()
        )
        out[f"mean_ret_{w}"] = g_logr.transform(
            lambda s, k=w: s.rolling(k, min_periods=k).mean()
        )
        out[f"vol_{w}"] = g_logr.transform(
            lambda s, k=w: s.rolling(k, min_periods=k).std(ddof=1)
        )
    return _restore_canonical_order(out)


def add_trend_indicators(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 50),
) -> pd.DataFrame:
    """Добавить SMA / EMA и относительные отклонения цены от них."""
    _require_columns(df, ["date", "ticker", "close"])
    if not windows:
        raise ValueError("`windows` не должен быть пустым.")

    out = _sort_by_ticker_date(df.copy())
    g = out.groupby("ticker", sort=False, group_keys=False)["close"]

    for w in windows:
        if w <= 0:
            raise ValueError(f"window должен быть положительным, получено {w}.")
        sma = g.transform(lambda s, k=w: s.rolling(k, min_periods=k).mean())
        ema = g.transform(
            lambda s, k=w: s.ewm(span=k, adjust=False, min_periods=k).mean()
        )
        out[f"sma_{w}"] = sma
        out[f"ema_{w}"] = ema
        out[f"price_to_sma_{w}"] = out["close"] / sma - 1.0
        out[f"price_to_ema_{w}"] = out["close"] / ema - 1.0
    return _restore_canonical_order(out)


def _wilder_rsi(close: pd.Series, window: int) -> pd.Series:
    """RSI по Уайлдеру: EMA с alpha=1/window. Использует только прошлое."""
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    roll_up = up.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    roll_down = down.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = roll_up / roll_down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Добавить классический RSI (Wilder smoothing) per ticker.

    Использует только прошлые и текущие значения. Первое валидное
    значение появляется после ``window`` наблюдений каждого ticker.
    """
    _require_columns(df, ["date", "ticker", "close"])
    if window <= 1:
        raise ValueError(f"window должен быть > 1, получено {window}.")

    out = _sort_by_ticker_date(df.copy())
    out[f"rsi_{window}"] = (
        out.groupby("ticker", sort=False, group_keys=False)["close"]
           .transform(lambda s, k=window: _wilder_rsi(s, k))
    )
    return _restore_canonical_order(out)


def _macd_components(close: pd.Series, fast: int, slow: int, signal: int):
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Добавить MACD line / signal / histogram per ticker."""
    _require_columns(df, ["date", "ticker", "close"])
    if not (0 < fast < slow):
        raise ValueError(f"Требуется 0 < fast < slow, получено fast={fast}, slow={slow}.")
    if signal <= 0:
        raise ValueError(f"signal должен быть > 0, получено {signal}.")

    out = _sort_by_ticker_date(df.copy())

    def _compute(group: pd.DataFrame) -> pd.DataFrame:
        macd_line, sig_line, hist = _macd_components(group["close"], fast, slow, signal)
        return pd.DataFrame({
            "macd": macd_line,
            "macd_signal": sig_line,
            "macd_hist": hist,
        }, index=group.index)

    macd_block = (
        out.groupby("ticker", sort=False, group_keys=False)
           .apply(_compute, include_groups=False)
    )
    out[["macd", "macd_signal", "macd_hist"]] = macd_block
    return _restore_canonical_order(out)


def add_bollinger_bands(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Добавить полосы Боллинджера per ticker.

    Колонки:
    - ``bollinger_middle`` (SMA);
    - ``bollinger_upper``  = middle + ``num_std`` * rolling_std;
    - ``bollinger_lower``  = middle - ``num_std`` * rolling_std;
    - ``bollinger_width``  = (upper - lower) / middle;
    - ``close_to_bollinger_middle`` = (close - middle) / rolling_std (z-score внутри окна).
    """
    _require_columns(df, ["date", "ticker", "close"])
    if window <= 1:
        raise ValueError(f"window должен быть > 1, получено {window}.")
    if num_std <= 0:
        raise ValueError(f"num_std должен быть > 0, получено {num_std}.")

    out = _sort_by_ticker_date(df.copy())
    g = out.groupby("ticker", sort=False, group_keys=False)["close"]

    middle = g.transform(lambda s, k=window: s.rolling(k, min_periods=k).mean())
    std = g.transform(lambda s, k=window: s.rolling(k, min_periods=k).std(ddof=1))

    out["bollinger_middle"] = middle
    out["bollinger_upper"] = middle + num_std * std
    out["bollinger_lower"] = middle - num_std * std
    out["bollinger_width"] = (out["bollinger_upper"] - out["bollinger_lower"]) / middle.replace(0.0, np.nan)
    out["close_to_bollinger_middle"] = (out["close"] - middle) / std.replace(0.0, np.nan)
    return _restore_canonical_order(out)


def add_atr(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Добавить True Range, ATR (Wilder) и normalized ATR per ticker.

    True Range = max(high - low, |high - prev_close|, |low - prev_close|).
    ``prev_close`` берётся через ``groupby('ticker').shift(1)`` —
    значит на стыке тикеров не утекают чужие значения.
    """
    _require_columns(df, ["date", "ticker", "high", "low", "close"])
    if window <= 1:
        raise ValueError(f"window должен быть > 1, получено {window}.")

    out = _sort_by_ticker_date(df.copy())
    prev_close = out.groupby("ticker", sort=False)["close"].shift(1)

    tr_component = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1)
    out["true_range"] = tr_component.max(axis=1)

    out["atr"] = (
        out.groupby("ticker", sort=False, group_keys=False)["true_range"]
           .transform(
               lambda s, k=window: s.ewm(alpha=1.0 / k, adjust=False, min_periods=k).mean()
           )
    )
    out["atr_normalized"] = out["atr"] / out["close"].replace(0.0, np.nan)
    return _restore_canonical_order(out)


def add_volume_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 20),
) -> pd.DataFrame:
    """Добавить volume-based признаки per ticker.

    Для каждого окна ``w`` создаются колонки:

    * ``volume_mean_w``  — rolling mean объёма;
    * ``volume_zscore_w``— z-score внутри rolling-окна
      (``(volume - mean) / std``).

    Также добавляется per-ticker ``volume_change`` =
    ``volume / volume.shift(1) - 1``.

    Если колонка ``volume`` отсутствует или полностью нулевая —
    пишется WARNING, а признаки заполняются ``NaN`` (без падения).
    """
    _require_columns(df, ["date", "ticker"])
    if not windows:
        raise ValueError("`windows` не должен быть пустым.")

    out = _sort_by_ticker_date(df.copy())

    if "volume" not in out.columns:
        logger.warning(
            "add_volume_features: колонка 'volume' отсутствует — "
            "признаки будут NaN, чтобы не ломать downstream pipeline."
        )
        out["volume_change"] = np.nan
        for w in windows:
            out[f"volume_mean_{w}"] = np.nan
            out[f"volume_zscore_{w}"] = np.nan
        return _restore_canonical_order(out)

    if pd.api.types.is_numeric_dtype(out["volume"]):
        if (out["volume"].fillna(0) == 0).all():
            logger.warning(
                "add_volume_features: 'volume' полностью нулевой — "
                "z-score и change будут NaN."
            )

    g = out.groupby("ticker", sort=False, group_keys=False)["volume"]
    out["volume_change"] = g.transform(
        lambda s: s / s.shift(1).where(s.shift(1) != 0) - 1.0
    )

    for w in windows:
        if w <= 1:
            raise ValueError(f"window должен быть > 1, получено {w}.")
        mean_w = g.transform(lambda s, k=w: s.rolling(k, min_periods=k).mean())
        std_w = g.transform(lambda s, k=w: s.rolling(k, min_periods=k).std(ddof=1))
        out[f"volume_mean_{w}"] = mean_w
        out[f"volume_zscore_{w}"] = (out["volume"] - mean_w) / std_w.replace(0.0, np.nan)
    return _restore_canonical_order(out)


_DEFAULT_FEATURE_CONFIG: Dict[str, Any] = {
    "return_windows": (5, 10, 20, 60),
    "trend_windows": (5, 10, 20, 50),
    "rsi_window": 14,
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bollinger": {"window": 20, "num_std": 2.0},
    "atr_window": 14,
    "volume_windows": (5, 20),
}


def add_all_features(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Применить все ``add_*`` функции последовательно.

    Возвращает long-таблицу, дополненную полным набором признаков.
    Не нормализует, не делает train/test split, не удаляет строки.
    Initial NaN из rolling-окон сохраняются — это нормальное поведение.
    """
    cfg = {**_DEFAULT_FEATURE_CONFIG, **(config or {})}
    _require_columns(df, ["date", "ticker", "open", "high", "low", "close", "volume"])

    out = df.copy()
    if "log_return" not in out.columns:
        from .preprocessing import calculate_returns
        out = calculate_returns(out)

    n_before = len(out)
    cols_before = set(out.columns)

    out = add_return_features(out, windows=cfg["return_windows"])
    out = add_trend_indicators(out, windows=cfg["trend_windows"])
    out = add_rsi(out, window=cfg["rsi_window"])
    out = add_macd(out, **cfg["macd"])
    out = add_bollinger_bands(out, **cfg["bollinger"])
    out = add_atr(out, window=cfg["atr_window"])
    out = add_volume_features(out, windows=cfg["volume_windows"])

    n_after = len(out)
    n_new_cols = len(set(out.columns) - cols_before)
    if n_after != n_before:
        raise RuntimeError(
            f"add_all_features изменил число строк: {n_before} -> {n_after}. "
            "Это контрактная ошибка."
        )
    logger.info(
        "add_all_features: добавлено %d новых признаков, итого %d колонок, %d строк.",
        n_new_cols, out.shape[1], len(out),
    )
    return out


def get_feature_columns(
    df: pd.DataFrame,
    exclude_base_cols: bool = True,
) -> List[str]:
    """Вернуть список feature-колонок для ``normalize_features`` /
    ``prepare_panel_data``.

    По умолчанию исключаются базовые поля (``date``, ``ticker``, OHLCV,
    ``log_return``, ``adj_close``) — остаются только производные признаки.
    """
    if exclude_base_cols:
        return [c for c in df.columns if c not in BASE_COLUMNS]
    return [c for c in df.columns if c not in ("date", "ticker")]


# ===========================================================================
# Sanity-check
# ===========================================================================

def _sanity_check_long_api() -> None:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=120)
    tickers = ["A", "B"]
    rows = []
    for t in tickers:
        prices = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
        for d, p in zip(dates, prices):
            high = p + abs(rng.normal(0, 0.5))
            low = p - abs(rng.normal(0, 0.5))
            rows.append({"date": d, "ticker": t,
                         "open": float(p), "high": float(high), "low": float(low),
                         "close": float(p), "volume": int(rng.integers(1000, 5000))})
    df = pd.DataFrame(rows)
    from .preprocessing import calculate_returns
    df = calculate_returns(df)

    print("=== add_return_features ===")
    df_r = add_return_features(df, windows=[5, 20])
    assert {"momentum_5", "vol_20", "cum_log_ret_5", "mean_ret_20"} <= set(df_r.columns)
    print(f"  cols added: {sorted(set(df_r.columns) - set(df.columns))}")

    print("\n=== add_trend_indicators ===")
    df_t = add_trend_indicators(df_r, windows=[10, 50])
    print(f"  cols added: {sorted(set(df_t.columns) - set(df_r.columns))}")

    print("\n=== add_rsi ===")
    df_rsi = add_rsi(df_t, window=14)
    rsi_vals = df_rsi["rsi_14"].dropna()
    assert (rsi_vals >= 0).all() and (rsi_vals <= 100).all(), "RSI вне [0, 100]."
    print(f"  rsi_14 range: [{rsi_vals.min():.2f}, {rsi_vals.max():.2f}]")

    print("\n=== add_macd ===")
    df_macd = add_macd(df_rsi)
    print(f"  cols added: {sorted(set(df_macd.columns) - set(df_rsi.columns))}")

    print("\n=== add_bollinger_bands ===")
    df_bb = add_bollinger_bands(df_macd, window=20, num_std=2.0)
    bb = df_bb.dropna(subset=["bollinger_upper", "bollinger_lower"])
    assert (bb["bollinger_upper"] >= bb["bollinger_lower"]).all(), "upper < lower"
    print(f"  cols added: {sorted(set(df_bb.columns) - set(df_macd.columns))}")

    print("\n=== add_atr ===")
    df_atr = add_atr(df_bb, window=14)
    atr_vals = df_atr["atr"].dropna()
    assert (atr_vals >= 0).all(), "ATR должен быть >= 0."
    print(f"  cols added: {sorted(set(df_atr.columns) - set(df_bb.columns))}")

    print("\n=== add_volume_features ===")
    df_v = add_volume_features(df_atr, windows=[5, 20])
    print(f"  cols added: {sorted(set(df_v.columns) - set(df_atr.columns))}")

    print("\n=== Cross-ticker isolation: первое значение каждого индикатора per ticker = NaN ===")
    df_all = add_all_features(df)
    for t in tickers:
        first = df_all[df_all["ticker"] == t].sort_values("date").iloc[0]
        assert pd.isna(first["momentum_5"]), f"ticker {t}: первый momentum_5 должен быть NaN."
    print("  OK: warmup NaN сохраняются на стыке тикеров (нет утечки между группами).")

    print("\n=== get_feature_columns ===")
    fcols = get_feature_columns(df_all)
    print(f"  всего feature-колонок: {len(fcols)}")
    print(f"  пример: {fcols[:6]} ...")
    assert all(c not in BASE_COLUMNS for c in fcols)
    print("  OK: базовые колонки исключены.")


if __name__ == "__main__":
    import sys
    if "--sanity" in sys.argv:
        _sanity_check_long_api()
    else:
        build_features()
