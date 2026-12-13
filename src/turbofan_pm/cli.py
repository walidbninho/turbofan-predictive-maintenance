"""Command-line entry point: ``python main.py --stage <stage> --dataset FD001``."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from turbofan_pm.config import Config, load_config
from turbofan_pm.data_loader import download_dataset
from turbofan_pm.evaluation import run_evaluation_stage
from turbofan_pm.features import engineer_features
from turbofan_pm.models import run_training_stage
from turbofan_pm.preprocessing import prepare_dataset
from turbofan_pm.reliability import run_reliability_analysis
from turbofan_pm.visualization.animations import generate_animations
from turbofan_pm.visualization.plots import generate_plots

logger = logging.getLogger("turbofan_pm")

STAGES: tuple[str, ...] = (
    "download",
    "prepare",
    "reliability",
    "train",
    "evaluate",
    "plots",
    "animations",
)


def _stub(name: str) -> Callable[[Config, str], None]:
    def run(cfg: Config, dataset: str) -> None:
        logger.info("Stage '%s' on %s: not implemented yet.", name, dataset)

    return run


def _stage_download(cfg: Config, dataset: str) -> None:
    _ = dataset
    download_dataset(cfg)


def _stage_prepare(cfg: Config, dataset: str) -> None:
    summary = prepare_dataset(dataset, cfg)
    train_prepared = pd.read_parquet(cfg.paths.processed / f"train_{dataset}.parquet")
    test_prepared = pd.read_parquet(cfg.paths.processed / f"test_{dataset}.parquet")
    engineer_features(
        train_prepared,
        test_prepared,
        selected_sensors=summary["selected_sensors"],
        cfg=cfg,
        subset=dataset,
        save_outputs=True,
    )


def _stage_reliability(cfg: Config, dataset: str) -> None:
    run_reliability_analysis(cfg, dataset, save_outputs=True)


def _stage_train(cfg: Config, dataset: str) -> None:
    run_training_stage(cfg, dataset, save_outputs=True)


def _stage_evaluate(cfg: Config, dataset: str) -> None:
    run_evaluation_stage(cfg, dataset, save_outputs=True)


def _stage_plots(cfg: Config, dataset: str) -> None:
    generate_plots(cfg, dataset)


def _stage_animations(cfg: Config, dataset: str) -> None:
    generate_animations(cfg, dataset)


STAGE_FUNCS: dict[str, Callable[[Config, str], None]] = {
    **{s: _stub(s) for s in STAGES},
    "download": _stage_download,
    "prepare": _stage_prepare,
    "reliability": _stage_reliability,
    "train": _stage_train,
    "evaluate": _stage_evaluate,
    "plots": _stage_plots,
    "animations": _stage_animations,
}


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser listing every pipeline stage."""
    parser = argparse.ArgumentParser(
        prog="turbofan-pm",
        description="NASA C-MAPSS predictive maintenance & reliability pipeline.",
    )
    parser.add_argument(
        "--stage",
        choices=[*STAGES, "all"],
        default="all",
        help="Pipeline stage to run: %(choices)s (default: all).",
    )
    parser.add_argument(
        "--dataset",
        choices=["FD001", "FD002", "FD003", "FD004"],
        default="FD001",
        help="C-MAPSS subset (default: FD001).",
    )
    parser.add_argument("--config", default=None, help="Path to a YAML config file.")
    return parser


def run_pipeline(
    cfg: Config,
    dataset: str,
    stages: Sequence[str],
    *,
    write_timing: bool = False,
) -> dict[str, Any]:
    """Execute ``stages`` in order, logging wall-clock duration per stage and total."""
    stage_timings: dict[str, float] = {}
    t_total_start = time.perf_counter()

    for stage in stages:
        logger.info("=== Starting stage '%s' on %s ===", stage, dataset)
        t0 = time.perf_counter()
        STAGE_FUNCS[stage](cfg, dataset)
        elapsed = time.perf_counter() - t0
        stage_timings[stage] = round(elapsed, 3)
        logger.info("=== Finished stage '%s' on %s in %.2fs ===", stage, dataset, elapsed)

    total_seconds = round(time.perf_counter() - t_total_start, 3)
    logger.info(
        "Pipeline [%s] completed (%d stage%s) in %.2fs.",
        dataset,
        len(stages),
        "" if len(stages) == 1 else "s",
        total_seconds,
    )

    summary: dict[str, Any] = {
        "dataset": dataset,
        "seed": cfg.seed,
        "stages": stage_timings,
        "total_seconds": total_seconds,
    }
    if write_timing:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        out_path = cfg.paths.metrics / f"pipeline_timing_{dataset}.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved pipeline timing summary to %s", out_path)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run the requested stage(s). Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    stages = STAGES if args.stage == "all" else (args.stage,)
    run_pipeline(cfg, args.dataset, stages, write_timing=(args.stage == "all"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
