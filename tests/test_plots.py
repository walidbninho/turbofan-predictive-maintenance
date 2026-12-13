"""Unit tests for Phase 1 visualization style and static plots 01–03 (T1.5)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.preprocessing import add_train_rul
from turbofan_pm.visualization.plots import (
    plot_degradation_trajectories,
    plot_rul_target_piecewise,
    plot_sensor_overview,
)
from turbofan_pm.visualization.style import SUBSYSTEM_COLORS, source_caption

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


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
    ]
    max_bytes = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for p in paths:
        assert p.is_file()
        size = p.stat().st_size
        assert 0 < size <= max_bytes
        assert p.read_bytes()[:8] == PNG_SIGNATURE


@pytest.mark.assets
def test_phase1_real_plot_assets_exist_and_within_limits(cfg: Config) -> None:
    """Generated Phase 1 PNGs in assets/plots/ exist, are non-empty, and <= 1.5 MB."""
    expected = (
        "01_sensor_overview.png",
        "02_degradation_trajectories.png",
        "03_rul_target_piecewise.png",
    )
    max_bytes = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for name in expected:
        p = cfg.paths.plots / name
        assert p.is_file(), f"Missing plot asset: {p}"
        size = p.stat().st_size
        assert 0 < size <= max_bytes, f"{name} size {size} bytes exceeds limit {max_bytes}"
        assert p.read_bytes()[:8] == PNG_SIGNATURE
