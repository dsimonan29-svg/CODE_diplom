"""CLI для запуска полного pipeline исследовательского проекта.

Примеры:
    python main.py --download
    python main.py --prepare
    python main.py --eda
    python main.py --benchmarks-only
    python main.py --train-ppo
    python main.py --train-dqn
    python main.py --rolling-backtest --fast
    python main.py --full-pipeline --fast
    python main.py --generate-report
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

# Чтобы можно было запускать `python main.py` из корня проекта
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_logger, load_config, set_global_seed  # noqa: E402

logger = get_logger("main")


def cmd_download() -> None:
    from src.data_loader import run as run_download

    run_download(include_optional=True)


def cmd_prepare() -> None:
    from src.features import build_features
    from src.preprocessing import preprocess

    preprocess()
    build_features()


def cmd_eda() -> None:
    from src.eda import run_eda

    run_eda()


def cmd_benchmarks_only() -> None:
    from src.rolling_backtest import run_rolling

    run_rolling(benchmarks_only=True)


def cmd_train_ppo(fast: bool) -> None:
    from src.train_ppo import run_default

    run_default(fast=fast)


def cmd_train_dqn(fast: bool) -> None:
    from src.train_dqn import run_default

    run_default(fast=fast)


def cmd_rolling(fast: bool, benchmarks_only: bool = False) -> None:
    from src.rolling_backtest import run_rolling

    run_rolling(fast=fast, benchmarks_only=benchmarks_only)


def cmd_report() -> None:
    from src.report_generator import generate_all_reports

    generate_all_reports()


def cmd_full(fast: bool) -> None:
    """Полный pipeline."""
    cmd_download()
    cmd_prepare()
    cmd_eda()
    cmd_rolling(fast=fast, benchmarks_only=False)
    cmd_report()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Futures DRL Portfolio research pipeline")
    p.add_argument("--download", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--eda", action="store_true")
    p.add_argument("--benchmarks-only", action="store_true")
    p.add_argument("--train-ppo", action="store_true")
    p.add_argument("--train-dqn", action="store_true")
    p.add_argument("--rolling-backtest", action="store_true")
    p.add_argument("--full-pipeline", action="store_true")
    p.add_argument("--generate-report", action="store_true")
    p.add_argument("--fast", action="store_true",
                   help="Использовать сокращённое количество timesteps для PPO/DQN.")
    args = p.parse_args(argv)

    cfg = load_config()
    set_global_seed(int(cfg.get("random_seed", 42)))

    fast = bool(args.fast or cfg.get("fast_mode", False))

    actions_taken = False
    try:
        if args.full_pipeline:
            cmd_full(fast=fast)
            actions_taken = True
        else:
            if args.download:
                cmd_download()
                actions_taken = True
            if args.prepare:
                cmd_prepare()
                actions_taken = True
            if args.eda:
                cmd_eda()
                actions_taken = True
            if args.benchmarks_only:
                cmd_benchmarks_only()
                actions_taken = True
            if args.train_ppo:
                cmd_train_ppo(fast=fast)
                actions_taken = True
            if args.train_dqn:
                cmd_train_dqn(fast=fast)
                actions_taken = True
            if args.rolling_backtest:
                cmd_rolling(fast=fast)
                actions_taken = True
            if args.generate_report:
                cmd_report()
                actions_taken = True

        if not actions_taken:
            p.print_help()
            return 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Pipeline упал: %s", exc)
        logger.error("Traceback:\n%s", traceback.format_exc())
        return 2

    logger.info("Готово.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
