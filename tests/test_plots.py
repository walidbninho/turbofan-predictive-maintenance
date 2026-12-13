"""Unit tests for visualization style, static plots 01–09, and GIFs 01–03."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.evaluation import compute_feature_importance, evaluate_test_last_cycle
from turbofan_pm.models import (
    build_model_pipelines,
    get_feature_columns,
    predict_prediction_intervals,
    run_cv_benchmark,
    train_quantile_models,
)
from turbofan_pm.preprocessing import add_train_rul
from turbofan_pm.visualization.animations import (
    animate_data_cleaning,
    animate_learning_curve,
    generate_engine_rul_tracking_gif,
    generate_weibull_fleet_gif,
)
from turbofan_pm.visualization.plots import (
    plot_cv_model_benchmark,
    plot_degradation_trajectories,
    plot_feature_importance_subsystem,
    plot_health_index,
    plot_prediction_intervals,
    plot_rul_target_piecewise,
    plot_sensor_overview,
    plot_test_parity_residuals,
    plot_weibull_reliability,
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
    """Plots 01–05 generate valid, non-empty PNGs within the 1.5 MB budget offline."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    max_cycles = synthetic_train.groupby("unit_id")["cycle"].transform("max")
    synthetic_test = synthetic_train[synthetic_train["cycle"] <= (max_cycles * 0.7).astype(int)]

    paths = [
        plot_sensor_overview(labeled, cfg, subset="FD001"),
        plot_degradation_trajectories(labeled, cfg, subset="FD001"),
        plot_rul_target_piecewise(labeled, cfg, subset="FD001"),
        plot_health_index(labeled, cfg, subset="FD001"),
        plot_weibull_reliability(
            labeled, synthetic_test, cfg, subset="FD001", n_bootstrap=50
        ),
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


def test_phase4_plots_and_gif02_on_synthetic(
    synthetic_train: pd.DataFrame, tmp_path: Path
) -> None:
    """Plots 06–09 and GIF 02 generate valid PNGs/GIF offline on synthetic data."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    labeled = add_train_rul(synthetic_train, r_early=cfg.r_early)
    feat_cols = get_feature_columns(labeled)

    all_pipes = build_model_pipelines(42)
    fast_pipes = {
        "DummyMean": all_pipes["DummyMean"],
        "Ridge": all_pipes["Ridge"],
        "HistGradientBoosting": all_pipes["HistGradientBoosting"],
    }
    cv_df = run_cv_benchmark(labeled, cfg, models=fast_pipes, n_splits=5, save_outputs=False)

    ridge = all_pipes["Ridge"].fit(
        labeled[feat_cols].to_numpy(dtype=float), labeled["rul"].to_numpy(dtype=float)
    )
    preds_all = ridge.predict(labeled[feat_cols].to_numpy(dtype=float))
    rul_true = np.array([140.0, 90.0, 50.0, 25.0, 10.0])
    eval_res = evaluate_test_last_cycle(labeled, preds_all, rul_true, r_early=cfg.r_early)
    preds_df = eval_res["predictions"]

    q_bundle = train_quantile_models(
        labeled, cfg, subset="FD001", n_estimators=20, max_depth=3, save_outputs=False
    )
    last_idx = labeled.groupby("unit_id", sort=True)["cycle"].idxmax().to_numpy()
    pi_low, pi_high = predict_prediction_intervals(
        q_bundle, labeled.loc[last_idx, feat_cols].to_numpy(dtype=float)
    )
    preds_df["pi_low"] = pi_low
    preds_df["pi_high"] = pi_high

    test_metrics = {
        "model": "Ridge",
        "r_early": cfg.r_early,
        "uncapped": eval_res["uncapped"],
        "capped": eval_res["capped"],
    }
    imp_payload = compute_feature_importance(
        labeled, ridge, feat_cols, cfg, n_splits=5, n_repeats=2, save_outputs=False
    )

    png_paths = [
        plot_cv_model_benchmark(cv_df, cfg, subset="FD001"),
        plot_test_parity_residuals(preds_df, test_metrics, cfg, subset="FD001"),
        plot_feature_importance_subsystem(imp_payload, cfg, subset="FD001"),
        plot_prediction_intervals(preds_df, test_metrics, cfg, subset="FD001"),
    ]
    max_png = int(float(cfg.viz["png_max_mb"]) * 1024 * 1024)
    for p in png_paths:
        assert p.is_file()
        assert 0 < p.stat().st_size <= max_png
        assert p.read_bytes()[:8] == PNG_SIGNATURE

    gif02 = animate_learning_curve(
        labeled, cfg, subset="FD001", n_estimators=20, n_frames=6, hold_frames=2
    )
    max_gif = int(float(cfg.viz["gif_max_mb"]) * 1024 * 1024)
    assert gif02.is_file()
    assert 0 < gif02.stat().st_size <= max_gif
    assert gif02.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(gif02) as im:
        assert im.is_animated
        assert im.n_frames >= 4
        assert im.size[0] <= int(cfg.viz["gif_max_width_px"])
        assert im.info.get("loop", 0) == 0

    gif03 = generate_engine_rul_tracking_gif(
        labeled,
        ridge,
        feat_cols,
        q_bundle,
        cfg,
        subset="FD001",
        n_frames=6,
        hold_frames=2,
    )
    assert gif03.is_file()
    assert 0 < gif03.stat().st_size <= max_gif
    assert gif03.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(gif03) as im:
        assert im.is_animated
        assert im.n_frames >= 4
        assert im.size[0] <= int(cfg.viz["gif_max_width_px"])
        assert im.info.get("loop", 0) == 0


def test_gif04_weibull_fleet_on_synthetic(
    synthetic_train: pd.DataFrame, tmp_path: Path
) -> None:
    """GIF 04 generates a valid looping multi-frame Weibull survival GIF offline."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    gif04 = generate_weibull_fleet_gif(
        synthetic_train, cfg, subset="FD001", n_frames=8, hold_frames=2
    )
    max_gif = int(float(cfg.viz["gif_max_mb"]) * 1024 * 1024)
    assert gif04.is_file()
    assert 0 < gif04.stat().st_size <= max_gif
    assert gif04.read_bytes()[:6] in GIF_SIGNATURES
    with Image.open(gif04) as im:
        assert im.is_animated
        assert im.n_frames >= 4
        assert im.size[0] <= int(cfg.viz["gif_max_width_px"])
        assert im.info.get("loop", 0) == 0
