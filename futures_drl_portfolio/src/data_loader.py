"""Загрузка дневных данных фьючерсов.

Модуль решает две независимые задачи:

1.  Скачивание сырых OHLCV для портфеля валютных и индексных фьючерсов
    через ``yfinance`` (``download_futures_data``, ``run``).
    Использует CLI-команду ``python main.py --download``.
2.  Чтение уже сохранённых CSV в каноническую long-таблицу для
    последующего препроцессинга и rolling-window backtesting
    (``load_price_data``, ``load_panel_from_dir``).

Бизнес-логика roll-over намеренно не реализуется здесь и остаётся
в ``preprocessing.py`` (или будущем отдельном модуле). Этот файл
отвечает только за корректность ввода данных.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd

from .utils import get_logger, get_paths, load_config, safe_to_csv

logger = get_logger("data_loader")

PathLike = Union[str, Path]

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
NUMERIC_OHLCV: Tuple[str, ...] = ("open", "high", "low", "close", "volume")


# ---------------------------------------------------------------------------
# Загрузка
# ---------------------------------------------------------------------------

def _yf_download(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Скачать OHLCV для одного тикера."""
    import yfinance as yf

    df = yf.download(
        tickers=ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance иногда возвращает MultiIndex (Field, Ticker) даже для одного тикера
        try:
            df = df.xs(ticker, axis=1, level=-1)
        except Exception:  # noqa: BLE001
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = df.rename(columns=str)
    keep = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    return df


def download_futures_data(
    tickers: Iterable[str],
    start: str,
    end: str,
    out_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Скачать OHLCV для списка тикеров и сохранить в CSV.

    Возвращает long-таблицу с колонками
    ``[Date, Ticker, Open, High, Low, Close, Adj Close, Volume]``.
    """
    paths = get_paths()
    out_dir = Path(out_dir) if out_dir is not None else paths.data_raw
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: List[pd.DataFrame] = []
    summaries: List[dict] = []

    for tk in tickers:
        logger.info("Скачиваем %s ...", tk)
        try:
            df = _yf_download(tk, start, end)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Не удалось скачать %s: %s", tk, exc)
            df = pd.DataFrame()

        if df.empty:
            logger.warning("Пустые данные для %s — тикер пропущен", tk)
            summaries.append({
                "ticker": tk, "rows": 0, "start": None, "end": None,
                "missing_close": None,
            })
            continue

        safe_path = out_dir / f"{tk.replace('=', '_').replace('/', '_')}.csv"
        df.to_csv(safe_path)

        wide = df.copy()
        wide.insert(0, "Ticker", tk)
        wide = wide.reset_index()
        frames.append(wide)

        summaries.append({
            "ticker": tk,
            "rows": len(df),
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
            "missing_close": int(df["Close"].isna().sum()) if "Close" in df.columns else None,
        })
        logger.info(
            "  -> %s: %d строк (%s — %s)",
            tk, len(df), df.index.min().date(), df.index.max().date(),
        )

    if not frames:
        logger.error("Ни один тикер не загрузился. Проверьте соединение или yfinance.")
        return pd.DataFrame()

    long = pd.concat(frames, ignore_index=True)
    safe_to_csv(long, paths.data_raw / "all_futures_raw.csv", index=False)

    summary_df = pd.DataFrame(summaries)
    safe_to_csv(summary_df, paths.data_raw / "_download_summary.csv", index=False)
    logger.info("Готово. Скачано тикеров: %d", len(frames))
    return long


# ---------------------------------------------------------------------------
# Валидация
# ---------------------------------------------------------------------------

def validate_raw_data() -> pd.DataFrame:
    """Проанализировать raw-данные и сохранить отчёт о качестве."""
    paths = get_paths()
    cfg = load_config()
    raw_path = paths.data_raw / "all_futures_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Не найден файл {raw_path}. Сначала запусти --download.")

    df = pd.read_csv(raw_path, parse_dates=["Date"])

    rows = []
    min_years = float(cfg.get("min_history_years", 4))
    for tk, sub in df.groupby("Ticker"):
        sub = sub.set_index("Date").sort_index()
        n = len(sub)
        years = (sub.index.max() - sub.index.min()).days / 365.25 if n else 0.0
        rec = {
            "ticker": tk,
            "rows": n,
            "start": str(sub.index.min().date()) if n else None,
            "end": str(sub.index.max().date()) if n else None,
            "years": round(years, 2),
            "missing_close": int(sub["Close"].isna().sum()) if "Close" in sub.columns else None,
            "has_adj_close": "Adj Close" in sub.columns,
            "missing_adj_close": int(sub["Adj Close"].isna().sum())
            if "Adj Close" in sub.columns else None,
            "short_history": years < min_years,
        }
        rows.append(rec)

    report = pd.DataFrame(rows).sort_values("ticker")
    safe_to_csv(report, paths.out_tables / "data_quality_report.csv", index=False)
    logger.info("Отчёт о качестве данных: %s", paths.out_tables / "data_quality_report.csv")
    for r in rows:
        if r["short_history"]:
            logger.warning(
                "Тикер %s имеет историю только %.2f лет (< %.1f)",
                r["ticker"], r["years"], min_years,
            )
    return report


# ---------------------------------------------------------------------------
# Канонический загрузчик: CSV -> long-DataFrame
# ---------------------------------------------------------------------------

def _normalize_column_name(name: object) -> str:
    """Привести имя колонки к каноническому виду.

    ``Date`` -> ``date``, ``Adj Close`` -> ``adj_close``,
    ``  ticker `` -> ``ticker``.
    """
    return str(name).strip().lower().replace(" ", "_")


def _coerce_numeric(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Привести указанные колонки к числовому типу.

    Если колонка уже числовая — оставляем как есть. Если в ней встречаются
    нечисловые строки (например, ``"NA"``, ``"-"``), которые нельзя
    преобразовать в число, поднимается ``ValueError`` с примерами.
    NaN-значения сохраняются — это легитимные пропуски, которые обработает
    ``preprocessing.py``.
    """
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"Отсутствует обязательная колонка '{col}'.")
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        original_nan = int(df[col].isna().sum())
        coerced = pd.to_numeric(df[col], errors="coerce")
        new_nan = int(coerced.isna().sum()) - original_nan
        if new_nan > 0:
            bad = df.loc[coerced.isna() & df[col].notna(), col].head(3).tolist()
            raise ValueError(
                f"Колонка '{col}' содержит {new_nan} нечисловых значений, "
                f"не приводимых к числу. Примеры: {bad}."
            )
        df[col] = coerced
    return df


def _ensure_required_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "В таблице отсутствуют обязательные колонки: "
            f"{missing}. Доступные колонки: {list(df.columns)}. "
            "Ожидается long-формат "
            "[date, ticker, open, high, low, close, volume]."
        )


def load_price_data(path: PathLike) -> pd.DataFrame:
    """Загрузить и валидировать таблицу цен фьючерсов.

    Parameters
    ----------
    path:
        Путь к CSV-файлу в long-формате. Допускаются произвольные
        регистры заголовков (``Date``/``date``/``DATE``) и пробелы
        (``Adj Close`` -> ``adj_close``). В таблице обязательно должны
        присутствовать колонки ``date``, ``ticker``, ``open``, ``high``,
        ``low``, ``close``, ``volume``.

    Returns
    -------
    pd.DataFrame
        Аккуратная long-таблица с нижнерегистровыми колонками,
        отсортированная по ``(date, ticker)``, без дубликатов
        пары ``(date, ticker)``. Дополнительные колонки исходного CSV
        (например, ``adj_close``) сохраняются после канонических.

    Raises
    ------
    FileNotFoundError
        Если файл не найден.
    ValueError
        При пустом файле, отсутствии обязательных колонок,
        непарсимых датах, нечисловых OHLCV или отрицательных/нулевых
        значениях ``close``.

    Notes
    -----
    Функция намеренно не реализует roll-over между контрактами
    и не подменяет close на adjusted close — эти решения относятся
    к ``preprocessing.py``. Здесь — только чистый ввод данных,
    пригодный для дальнейшего использования в ``preprocessing.py``,
    ``features.py`` и ``backtest.py``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {p}")
    if p.is_dir():
        raise IsADirectoryError(
            f"{p} — каталог. Для папки с per-ticker CSV "
            "используйте load_panel_from_dir()."
        )
    if p.suffix.lower() not in (".csv", ".txt"):
        logger.warning("Расширение %s не CSV — будет прочитано как CSV", p.suffix)

    try:
        df = pd.read_csv(p)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Не удалось прочитать CSV {p}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Файл {p} пустой или содержит только заголовок.")

    df.columns = [_normalize_column_name(c) for c in df.columns]
    _ensure_required_columns(df)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n_bad_dates = int(df["date"].isna().sum())
    if n_bad_dates > 0:
        sample = df.index[df["date"].isna()].tolist()[:5]
        raise ValueError(
            f"Не удалось распарсить {n_bad_dates} дат в колонке 'date'. "
            f"Примеры строк: {sample}."
        )

    df["ticker"] = df["ticker"].astype(str).str.strip()
    if (df["ticker"] == "").any() or df["ticker"].isna().any():
        raise ValueError("В колонке 'ticker' найдены пустые значения.")

    df = _coerce_numeric(df, NUMERIC_OHLCV)

    df = df.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)

    before = len(df)
    df = df.drop_duplicates(subset=["date", "ticker"], keep="last").reset_index(drop=True)
    n_dup = before - len(df)
    if n_dup > 0:
        logger.warning("Удалено %d дубликатов по (date, ticker).", n_dup)

    close_no_nan = df["close"].dropna()
    if (close_no_nan <= 0).any():
        bad_rows = df.loc[df["close"] <= 0, ["date", "ticker", "close"]].head(5)
        raise ValueError(
            "Все значения 'close' должны быть строго положительными. "
            f"Найдены некорректные строки:\n{bad_rows.to_string(index=False)}"
        )

    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    df = df[list(REQUIRED_COLUMNS) + extra_cols]

    logger.info(
        "load_price_data: %d строк, %d тикеров, период %s — %s",
        len(df),
        df["ticker"].nunique(),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def load_panel_from_dir(
    dir_path: PathLike,
    pattern: str = "*.csv",
    ticker_from_filename: bool = True,
) -> pd.DataFrame:
    """Загрузить per-ticker CSV-файлы из каталога в единую long-таблицу.

    Параметр ``ticker_from_filename`` контролирует поведение для файлов,
    в которых нет колонки ``ticker``: если ``True``, тикер берётся из
    имени файла (с восстановлением символа ``=`` из ``_``, как это
    делает ``download_futures_data``).

    Файлы со служебными именами (``_download_summary.csv``,
    ``all_futures_raw.csv`` и пр., начинающиеся с ``_`` или ``all_``)
    игнорируются.
    """
    d = Path(dir_path)
    if not d.exists() or not d.is_dir():
        raise NotADirectoryError(f"Каталог не найден: {d}")

    files = sorted(p for p in d.glob(pattern) if not p.name.startswith(("_", "all_")))
    if not files:
        raise FileNotFoundError(f"В {d} не найдено файлов по шаблону {pattern}.")

    frames: List[pd.DataFrame] = []
    for f in files:
        raw = pd.read_csv(f)
        raw.columns = [_normalize_column_name(c) for c in raw.columns]
        if "ticker" not in raw.columns:
            if not ticker_from_filename:
                raise ValueError(
                    f"В файле {f.name} нет колонки 'ticker' и "
                    "ticker_from_filename=False."
                )
            ticker = f.stem.replace("_", "=") if "_" in f.stem else f.stem
            raw.insert(0, "ticker", ticker)
        frames.append(raw)

    long_df = pd.concat(frames, ignore_index=True)
    tmp_path = d / "_panel_tmp_load.csv"
    try:
        long_df.to_csv(tmp_path, index=False)
        return load_price_data(tmp_path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run(include_optional: bool = True) -> pd.DataFrame:
    cfg = load_config()
    tickers = list(cfg["tickers"])
    if include_optional:
        tickers += list(cfg.get("optional_tickers", []) or [])
    long = download_futures_data(tickers, cfg["start_date"], cfg["end_date"])
    validate_raw_data()
    return long


if __name__ == "__main__":
    run()
