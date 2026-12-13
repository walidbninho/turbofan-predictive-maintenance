"""Unit tests for the project skeleton: config, CLI, and deterministic synthetic fixture."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from conftest import CONSTANT_SENSORS, make_synthetic_cmapss
from turbofan_pm import cli
from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config


def test_config_loads_all_spec_constants(cfg: Config) -> None:
    assert cfg.seed == 42
    assert cfg.random_state == 42
    assert cfg.rul_cap == 125
    assert cfg.r_early == 125
    assert cfg.std_threshold == pytest.approx(0.01)
    assert cfg.windows == [5, 15, 30]
    assert cfg.slope_window == 15
    assert cfg.alert_threshold == 30
    assert len(cfg.all_columns) == 26
    assert cfg.all_columns[:2] == ["unit_id", "cycle"]
    assert cfg.paths.raw.name == "raw"
    assert cfg.data["sha256"] == "74BEF434A34DB25C7BF72E668EA4CD52AFE5F2CF8E44367C55A82BFD91A5A34F"


def test_config_sensor_metadata_complete(cfg: Config) -> None:
    sensors = cfg.columns["sensors"]
    assert len(sensors) == 21
    assert set(cfg.sensor_metadata.keys()) == set(sensors)
    assert cfg.sensor_metadata["s3"].symbol == "T30"
    assert cfg.sensor_metadata["s3"].subsystem == "HPC"
    assert cfg.sensor_metadata["s11"].symbol == "Ps30"
    assert cfg.sensor_metadata["s21"].subsystem == "Turbine cooling"


def test_config_custom_root_resolution(tmp_path: Path) -> None:
    custom_cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    assert custom_cfg.paths.raw == (tmp_path / "data" / "raw").resolve()
    assert custom_cfg.paths.plots == (tmp_path / "assets" / "plots").resolve()


def test_cli_help_lists_stages(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for stage in (*cli.STAGES, "all"):
        assert stage in out


def test_cli_stage_dispatch_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    called: list[tuple[str, str]] = []

    def _make_recorder(stage_name: str):
        def _record(cfg: Config, dataset: str) -> None:
            _ = cfg
            called.append((stage_name, dataset))

        return _record

    fake_funcs = {s: _make_recorder(s) for s in cli.STAGES}
    tmp_cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    monkeypatch.setattr(cli, "STAGE_FUNCS", fake_funcs)
    monkeypatch.setattr(cli, "load_config", lambda path=None: tmp_cfg)

    assert cli.main(["--stage", "prepare", "--dataset", "FD001"]) == 0
    assert called == [("prepare", "FD001")]
    assert not (tmp_cfg.paths.metrics / "pipeline_timing_FD001.json").exists()

    called.clear()
    assert cli.main(["--stage", "all", "--dataset", "FD001"]) == 0
    assert called == [(s, "FD001") for s in cli.STAGES]

    timing_path = tmp_cfg.paths.metrics / "pipeline_timing_FD001.json"
    assert timing_path.is_file()
    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert payload["dataset"] == "FD001"
    assert payload["seed"] == 42
    assert list(payload["stages"].keys()) == list(cli.STAGES)
    assert payload["total_seconds"] >= 0.0


def test_synthetic_fixture_shape_and_determinism(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    df = synthetic_train
    assert list(df.columns) == cfg.all_columns
    assert df["unit_id"].nunique() == 5
    assert not df.isna().any().any()
    assert not df.duplicated(["unit_id", "cycle"]).any()
    for _, g in df.groupby("unit_id"):
        assert (g["cycle"].to_numpy() == range(1, len(g) + 1)).all()

    for s in CONSTANT_SENSORS:
        assert df[s].std() == 0.0

    # Deterministic given seed=42
    df_repeat = make_synthetic_cmapss(cfg.all_columns, n_units=5, seed=42)
    pd.testing.assert_frame_equal(df, df_repeat)
