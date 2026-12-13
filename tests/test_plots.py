"""Unit tests for visualization style, static plots 01–04, and GIF 01 (T1.5, T2.4)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.preprocessing import add_train_rul
from turbofan_pm.visualization.animations import animate_data_cleaning
from turbofan_pm.visualization.plots import (
    plot_degradation_trajectories,
    plot_health_index,
    plot_rul_target_piecewise,
    plot_sensor_overview,
)
from turbofan_pm.visualization.style import SUBSYSTEM_COLORS, source_caption

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIF_SIGNATURES = (b"GIF87a", b"GIF89a")


def test_style_covers_all_sensor_subsystems(cfg: Config) -> None:
    """Every subsystem in configs/default.yaml has a mapped color in SUBSYSTEM_COLORS."""
    for meta in cfg.sensor_metadata.values():
        assert meta.subsystem in SUBSYSTEM_COLORS
    assert "FD001" in source_caption("FD001")
    assert "Saxena" in source_caption("FD001")


def test_phase1_plots_generate_valid_pngs_on_synthetic(
    synthetic_train: pd.DataFrame, tmp_path: Path
) -> None:
    """Plots 01–03 generate valid, non-empty PNGs within the 1.5 MB budget offline."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)

    paths = [
        plot_sensor_overview(labeled, cfg, subset="FD001"),
        plot_degradation_trajectories(labeled, cfg, subset="FD001"),
        plot_rul_target_piecewise(labeled, cfg, subset="FD001"),
        plot_health_index(labeled, cfg, subset="FD001"),
    ]
    max_bytes = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for p in paths:
        assert p.is_file()
        size = p.stat().st_size
        assert 0 < size <= max_bytes
        assert p.read_bytes()[:8] == PNG_SIGNATURE


def test_gif01_data_cleaning_generates_valid_looping_gif_on_synthetic(
    synthetic_train: pd.DataFrame, tmp_path: Path
) -> None:
    """GIF 01 renders a valid, looping, ≤900px, ≤8MB animated GIF offline on synthetic data."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    gif_path = animate_data_cleaning(
        labeled,
        cfg,
        subset="FD001",
        frames_per_stage=(2, 2, 2, 2),
    )
    assert gif_path.is_file()
    max_bytes = int(float(cfg.viz["gif_max_mb"]) * 1024 * 1024)
    assert 0 < gif_path.stat().st_size <= max_bytes
    assert gif_path.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(gif_path) as im:
        assert im.is_animated
        assert im.n_frames >= 4
        assert im.size[0] <= int(cfg.viz["gif_max_width_px"])
        assert im.info.get("loop", 0) == 0


@pytest.mark.assets
def test_phase1_and_phase2_real_assets_exist_and_within_limits(cfg: Config) -> None:
    """Generated PNGs (01–04) and GIF 01 exist, are non-empty, and satisfy SPEC size limits."""
    expected_pngs = (
        "01_sensor_overview.png",
        "02_degradation_trajectories.png",
        "03_rul_target_piecewise.png",
        "04_health_index.png",
    )
    max_png_bytes = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for name in expected_pngs:
        p = cfg.paths.plots / name
        assert p.is_file(), f"Missing plot asset: {p}"
        size = p.stat().st_size
        assert 0 < size <= max_png_bytes, f"{name} size {size} exceeds {max_png_bytes}"
        assert p.read_bytes()[:8] == PNG_SIGNATURE

    gif_path = cfg.paths.animations / "01_data_cleaning.gif"
    assert gif_path.is_file(), f"Missing animation asset: {gif_path}"
    max_gif_bytes = int(float(cfg.viz["gif_max_mb"]) * 1024 * 1024)
    assert 0 < gif_path.stat().st_size <= max_gif_bytes
    assert gif_path.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(gif_path) as im:
        assert im.is_animated
        assert im.n_frames >= 20
        assert im.size[0] <= int(cfg.viz["gif_max_width_px"])
        assert im.info.get("loop", 0) == 0
