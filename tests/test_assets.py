"""Asset verification tests (SPEC §9 & §10): all 9 PNGs, 3 GIFs, and metrics reports."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from turbofan_pm.config import Config

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIF_SIGNATURES = (b"GIF87a", b"GIF89a")

EXPECTED_PNGS: tuple[str, ...] = (
    "01_sensor_overview.png",
    "02_degradation_trajectories.png",
    "03_rul_target_piecewise.png",
    "04_health_index.png",
    "05_weibull_reliability.png",
    "06_cv_model_benchmark.png",
    "07_test_parity_residuals.png",
    "08_feature_importance_subsystem.png",
    "09_prediction_intervals.png",
)

EXPECTED_GIFS: tuple[str, ...] = (
    "01_data_cleaning.gif",
    "02_learning_curve.gif",
    "03_engine_rul_tracking.gif",
)

EXPECTED_METRICS: tuple[str, ...] = (
    "selected_sensors.json",
    "health_index_comparison.json",
    "weibull.json",
    "cv_results.csv",
    "tuning_results.json",
    "test_metrics.json",
    "test_predictions_FD001.csv",
    "feature_importance_FD001.json",
    "pipeline_timing_FD001.json",
)


@pytest.mark.assets
def test_all_static_plots_exist_and_within_limits(cfg: Config) -> None:
    """All 9 static plots (01–09) exist, are valid PNGs, non-empty, and ≤ 1.5 MB."""
    max_png_bytes = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for name in EXPECTED_PNGS:
        p = cfg.paths.plots / name
        assert p.is_file(), f"Missing plot asset: {p}"
        size = p.stat().st_size
        assert 0 < size <= max_png_bytes, f"{name} size {size} exceeds {max_png_bytes}"
        assert p.read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.assets
def test_all_animations_exist_and_within_limits(cfg: Config) -> None:
    """All 3 animations (01–03) exist, are looping multi-frame GIFs ≤ 8 MB and ≤ 900 px wide."""
    max_gif_bytes = int(float(cfg.viz["gif_max_mb"]) * 1024 * 1024)
    max_width_px = int(cfg.viz["gif_max_width_px"])
    for gif_name in EXPECTED_GIFS:
        gif_path = cfg.paths.animations / gif_name
        assert gif_path.is_file(), f"Missing animation asset: {gif_path}"
        size = gif_path.stat().st_size
        assert 0 < size <= max_gif_bytes, f"{gif_name} size {size} exceeds {max_gif_bytes}"
        assert gif_path.read_bytes()[:6] in GIF_SIGNATURES
        with Image.open(gif_path) as im:
            assert im.is_animated, f"{gif_name} is not animated"
            assert im.n_frames >= 20, f"{gif_name} has too few frames ({im.n_frames})"
            assert im.size[0] <= max_width_px, (
                f"{gif_name} width {im.size[0]}px exceeds {max_width_px}px"
            )
            assert im.info.get("loop", 0) == 0, f"{gif_name} does not loop forever"


@pytest.mark.assets
def test_metrics_reports_exist_and_valid(cfg: Config) -> None:
    """All pipeline metrics artifacts exist and pass sanity checks."""
    for metric_file in EXPECTED_METRICS:
        p = cfg.paths.metrics / metric_file
        assert p.is_file(), f"Missing metric report: {p}"
        assert p.stat().st_size > 0

    wb = json.loads((cfg.paths.metrics / "weibull.json").read_text(encoding="utf-8"))
    assert wb["complete_fit"]["beta"] > 1.0
    assert wb["complete_fit"]["n_failures"] == 100
    assert wb["censored_fit"]["n_censored"] == 100

    timing = json.loads(
        (cfg.paths.metrics / "pipeline_timing_FD001.json").read_text(encoding="utf-8")
    )
    assert timing["dataset"] == "FD001"
    assert timing["total_seconds"] > 0.0
    assert list(timing["stages"].keys()) == [
        "download",
        "prepare",
        "reliability",
        "train",
        "evaluate",
        "plots",
        "animations",
    ]
