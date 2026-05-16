"""Нормализация признаков для DRL-агентов.

Scaler обучается **только на train-окне** и применяется к train/test, что
исключает look-ahead bias через статистики и нормирует разный масштаб
индикаторов (RSI ~ 0..100 vs returns ~ 1e-3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .utils import get_logger

logger = get_logger("scaling")


# Колонки, которые не трогаем нормировкой:
# - price: абсолютная цена, в env не используется как признак;
# - ret/log_ret: оставляем как есть (масштаб уже ~1e-3, а нормировка
#   реализованных доходностей делает интерпретацию reward неустойчивой).
_NON_SCALED = {"price", "ret", "log_ret"}


def _scalable_columns(df: pd.DataFrame) -> List[str]:
    cols = [
        c for c in df.columns
        if c not in _NON_SCALED and df[c].dtype.kind in "fiu"
    ]
    return sorted(cols)


@dataclass
class FeatureScaler:
    """Обёртка над StandardScaler для long-панели (Ticker, Date)."""

    scaler: StandardScaler
    feature_cols: List[str]
    enabled: bool = True

    def transform(self, panel: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled or not self.feature_cols:
            return panel
        out = panel.copy()
        sub = out[self.feature_cols].astype(float).replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0).values
        scaled = self.scaler.transform(sub)
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        out[self.feature_cols] = scaled.astype(np.float32)
        return out


def fit_feature_scaler(
    train_panel: pd.DataFrame,
    mode: str = "standard",
) -> FeatureScaler:
    """Обучить scaler на train-окне.

    Parameters
    ----------
    train_panel : pd.DataFrame
        Long-панель признаков c MultiIndex (Ticker, Date), уже сдвинутая.
    mode : str
        "standard" — StandardScaler; "none" — отключить нормировку.
    """
    if mode == "none":
        logger.info("feature_scaling=none — нормировка отключена")
        return FeatureScaler(
            scaler=StandardScaler(),
            feature_cols=[],
            enabled=False,
        )

    cols = _scalable_columns(train_panel)
    if not cols:
        logger.warning("Не найдено числовых колонок для scaling")
        return FeatureScaler(scaler=StandardScaler(), feature_cols=[], enabled=False)

    sub = train_panel[cols].astype(float).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0).values
    scaler = StandardScaler()
    scaler.fit(sub)
    # защита от деления на ноль для константных колонок
    scaler.scale_ = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_)
    logger.info("Scaler обучен на %d строк × %d признаков", sub.shape[0], sub.shape[1])
    return FeatureScaler(scaler=scaler, feature_cols=cols, enabled=True)


def apply_scaler(
    panel: pd.DataFrame,
    scaler: FeatureScaler,
) -> pd.DataFrame:
    """Применить обученный scaler к произвольному (train/test) окну."""
    return scaler.transform(panel)


def feature_stats(panel: pd.DataFrame) -> pd.DataFrame:
    """Краткая статистика признаков (для validation_report)."""
    cols = _scalable_columns(panel)
    if not cols:
        return pd.DataFrame()
    sub = panel[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    stats = pd.DataFrame({
        "mean": sub.mean(),
        "std": sub.std(),
        "min": sub.min(),
        "max": sub.max(),
        "nan_share": sub.isna().mean(),
    })
    return stats
