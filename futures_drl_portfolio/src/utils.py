"""Общие утилиты: конфиг, логирование, пути, сиды."""
from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Пути проекта
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectPaths:
    """Стандартные пути проекта.

    Все пути являются абсолютными, чтобы скрипт корректно работал из любой
    рабочей директории.
    """

    root: Path
    data_raw: Path
    data_processed: Path
    data_reports: Path
    out_figures: Path
    out_tables: Path
    out_models: Path
    out_logs: Path
    out_reports: Path

    @classmethod
    def from_root(cls, root: Path) -> "ProjectPaths":
        root = Path(root).resolve()
        return cls(
            root=root,
            data_raw=root / "data" / "raw",
            data_processed=root / "data" / "processed",
            data_reports=root / "data" / "reports",
            out_figures=root / "outputs" / "figures",
            out_tables=root / "outputs" / "tables",
            out_models=root / "outputs" / "models",
            out_logs=root / "outputs" / "logs",
            out_reports=root / "outputs" / "reports",
        )

    def ensure(self) -> None:
        """Создать все директории, если их ещё нет."""
        for p in self.__dict__.values():
            if isinstance(p, Path):
                p.mkdir(parents=True, exist_ok=True)


def get_project_root() -> Path:
    """Корень проекта = директория, содержащая config.yaml."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "config.yaml").exists():
            return parent
    return here.parent.parent


def get_paths() -> ProjectPaths:
    paths = ProjectPaths.from_root(get_project_root())
    paths.ensure()
    return paths


# ---------------------------------------------------------------------------
# Загрузка конфига
# ---------------------------------------------------------------------------

def load_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Загрузить YAML-конфиг."""
    if path is None:
        path = get_project_root() / "config.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file is empty: {path}")
    return cfg


# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------

_LOGGERS_CONFIGURED: set[str] = set()


def get_logger(name: str = "futures_drl", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if name in _LOGGERS_CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler()
    sh.setLevel(level)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    try:
        paths = get_paths()
        fh = logging.FileHandler(paths.out_logs / f"{name}.log", encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:  # noqa: BLE001
        pass

    _LOGGERS_CONFIGURED.add(name)
    return logger


# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    """Установить seed numpy, random, torch (если доступен)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Прочее
# ---------------------------------------------------------------------------

def safe_to_csv(df, path: os.PathLike, **kwargs) -> None:
    """Сохранить DataFrame в CSV, гарантировав существование директории."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **kwargs)


def dump_json(obj: Any, path: os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def annualization_factor(trading_days: int = 252) -> float:
    return float(trading_days)
