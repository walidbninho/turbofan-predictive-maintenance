"""Offline unit tests for C-MAPSS download, checksum, and fallback logic (T1.1)."""

from __future__ import annotations

import dataclasses
import io
import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from conftest import make_synthetic_cmapss
from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.data_loader import (
    compute_sha256,
    download_dataset,
    expected_txt_files,
    has_extracted_files,
    load_subset,
    validate_cmapss_frame,
    verify_checksum,
)


def _make_fake_cmapss_zip(zip_path: Path, subsets: list[str]) -> str:
    """Create a minimal valid C-MAPSS zip containing the 12 subset txt files; return SHA256."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in expected_txt_files(subsets):
            zf.writestr(name, "1 1 0.0\n")
    return compute_sha256(zip_path)


def _cfg_with_sha(tmp_path: Path, sha256: str) -> Config:
    base = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    data = dict(base.data)
    data["sha256"] = sha256
    return dataclasses.replace(base, data=data)


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def test_checksum_and_idempotency_skips_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When zip SHA256 matches and all 12 txt files exist, no network request is made."""
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    raw_dir = tmp_path / "data" / "raw"
    zip_path = raw_dir / "CMAPSSData.zip"
    sha = _make_fake_cmapss_zip(zip_path, subsets)
    for name in expected_txt_files(subsets):
        (raw_dir / name).write_text("1 1 0.0\n", encoding="utf-8")

    cfg = _cfg_with_sha(tmp_path, sha)
    assert verify_checksum(zip_path, sha)
    assert has_extracted_files(raw_dir, subsets)

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network should not be called when dataset is already valid")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    out_dir = download_dataset(cfg)
    assert out_dir == raw_dir.resolve()


def test_primary_download_uses_get_and_browser_ua(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Primary download issues HTTP GET with browser User-Agent, verifies SHA256, and extracts."""
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    staged_zip = tmp_path / "staged" / "CMAPSSData.zip"
    sha = _make_fake_cmapss_zip(staged_zip, subsets)
    zip_bytes = staged_zip.read_bytes()

    cfg = _cfg_with_sha(tmp_path, sha)
    seen_requests: list[urllib.request.Request] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> _FakeResponse:
        seen_requests.append(req)
        return _FakeResponse(zip_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out_dir = download_dataset(cfg)

    assert len(seen_requests) == 1
    assert seen_requests[0].get_method() == "GET"
    assert "Mozilla" in seen_requests[0].get_header("User-agent")
    assert verify_checksum(out_dir / "CMAPSSData.zip", sha)
    assert has_extracted_files(out_dir, subsets)


def test_zenodo_fallback_on_primary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When primary NASA URL fails, fallback resolves Zenodo API record and downloads the zip."""
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    staged_zip = tmp_path / "staged" / "CMAPSSData.zip"
    sha = _make_fake_cmapss_zip(staged_zip, subsets)
    zip_bytes = staged_zip.read_bytes()

    cfg = _cfg_with_sha(tmp_path, sha)
    zenodo_file_url = "https://zenodo.org/api/records/15346912/files/CMAPSSData.zip/content"
    zenodo_record = {
        "files": [
            {
                "key": "CMAPSSData.zip",
                "links": {"self": zenodo_file_url},
            }
        ]
    }
    calls: list[str] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> _FakeResponse:
        url = req.full_url
        calls.append(url)
        if url == cfg.data["url"]:
            raise urllib.error.URLError("NASA primary unavailable")
        if url == cfg.data["zenodo_api_url"]:
            return _FakeResponse(json.dumps(zenodo_record).encode("utf-8"))
        if url == zenodo_file_url:
            return _FakeResponse(zip_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    out_dir = download_dataset(cfg)

    assert calls == [cfg.data["url"], cfg.data["zenodo_api_url"], zenodo_file_url]
    assert has_extracted_files(out_dir, subsets)


def test_checksum_mismatch_triggers_fallback_and_manual_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raise a clear manual-placement error when both primary and Zenodo fail."""
    cfg = _cfg_with_sha(tmp_path, "0" * 64)

    def _fake_urlopen(req: urllib.request.Request, timeout: int = 60) -> _FakeResponse:
        if req.full_url == cfg.data["url"]:
            return _FakeResponse(b"corrupted-zip-bytes")
        raise urllib.error.URLError("Zenodo offline")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    with pytest.raises(RuntimeError) as exc_info:
        download_dataset(cfg)

    msg = str(exc_info.value)
    assert "Manual placement instructions" in msg
    assert "CMAPSSData.zip" in msg
    assert str(cfg.paths.raw) in msg
    assert not (cfg.paths.raw / "CMAPSSData.zip").exists()


# ---------------------------------------------------------------------------
# T1.2: Parse & validate (offline synthetic + guarded real FD001)
# ---------------------------------------------------------------------------


def _write_cmapss_txt(df: pd.DataFrame, path: Path, trailing_spaces: bool = True) -> None:
    """Serialize a C-MAPSS DataFrame to whitespace-delimited txt (with optional trailing spaces)."""
    lines: list[str] = []
    for row in df.itertuples(index=False, name=None):
        parts = [str(int(row[0])), str(int(row[1])), *(f"{v:.4f}" for v in row[2:])]
        suffix = "  " if trailing_spaces else ""
        lines.append(" ".join(parts) + suffix)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_subset_synthetic_trailing_whitespace(tmp_path: Path) -> None:
    """load_subset parses 26 columns, strips trailing whitespace, and validates schema."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    cfg.paths.raw.mkdir(parents=True, exist_ok=True)

    train_syn = make_synthetic_cmapss(cfg.all_columns, n_units=5, seed=42)
    test_syn = make_synthetic_cmapss(cfg.all_columns, n_units=4, seed=99)
    rul_values = [10, 45, 120, 140]

    _write_cmapss_txt(train_syn, cfg.paths.raw / "train_FD001.txt", trailing_spaces=True)
    _write_cmapss_txt(test_syn, cfg.paths.raw / "test_FD001.txt", trailing_spaces=True)
    (cfg.paths.raw / "RUL_FD001.txt").write_text(
        "\n".join(f"{v} " for v in rul_values) + "\n", encoding="utf-8"
    )

    train_df, test_df, rul_s = load_subset("FD001", cfg)
    assert list(train_df.columns) == cfg.all_columns
    assert list(test_df.columns) == cfg.all_columns
    assert train_df.shape == train_syn.shape
    assert test_df.shape == test_syn.shape
    assert train_df["unit_id"].dtype == np.int64
    assert train_df["cycle"].dtype == np.int64
    assert train_df["s2"].dtype == np.float64
    assert list(rul_s.index) == [1, 2, 3, 4]
    assert list(rul_s.to_numpy()) == rul_values
    assert rul_s.name == "rul"


def test_validate_cmapss_frame_rejects_corrupt_data(
    synthetic_train: pd.DataFrame, cfg: Config
) -> None:
    """Schema validation catches NaNs, duplicates, and non-contiguous cycles."""
    # NaN
    bad_nan = synthetic_train.copy()
    bad_nan.loc[0, "s2"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_cmapss_frame(bad_nan, cfg)

    # Duplicate (unit_id, cycle)
    bad_dup = pd.concat([synthetic_train.iloc[[0]], synthetic_train], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_cmapss_frame(bad_dup, cfg)

    # Non-contiguous cycle (skip cycle 2 of unit 1)
    bad_gap = synthetic_train.drop(index=1).reset_index(drop=True)
    with pytest.raises(ValueError, match="contiguous"):
        validate_cmapss_frame(bad_gap, cfg)


def test_load_subset_rejects_rul_length_mismatch(tmp_path: Path) -> None:
    """Mismatched RUL_FD001.txt length raises ValueError."""
    cfg = load_config(path=DEFAULT_CONFIG_PATH, root=tmp_path)
    cfg.paths.raw.mkdir(parents=True, exist_ok=True)
    train_syn = make_synthetic_cmapss(cfg.all_columns, n_units=3, seed=42)
    test_syn = make_synthetic_cmapss(cfg.all_columns, n_units=3, seed=7)
    _write_cmapss_txt(train_syn, cfg.paths.raw / "train_FD001.txt")
    _write_cmapss_txt(test_syn, cfg.paths.raw / "test_FD001.txt")
    (cfg.paths.raw / "RUL_FD001.txt").write_text("10\n20\n", encoding="utf-8")

    with pytest.raises(ValueError, match="RUL count"):
        load_subset("FD001", cfg)


_DEFAULT_CFG = load_config()
_RAW_FD001_EXISTS = all(
    (_DEFAULT_CFG.paths.raw / f).is_file()
    for f in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
)


@pytest.mark.skipif(not _RAW_FD001_EXISTS, reason="Real FD001 files not present in data/raw/")
def test_real_fd001_verified_facts(cfg: Config) -> None:
    """Assert every verified FD001 fact from SPEC §4."""
    train_df, test_df, rul_s = load_subset("FD001", cfg)

    assert len(train_df.columns) == 26
    assert len(test_df.columns) == 26
    assert train_df["unit_id"].nunique() == 100
    assert test_df["unit_id"].nunique() == 100
    assert len(rul_s) == 100

    train_lifetimes = train_df.groupby("unit_id")["cycle"].max()
    assert int(train_lifetimes.min()) == 128
    assert int(train_lifetimes.max()) == 362
    assert float(train_lifetimes.mean()) == pytest.approx(206.31, abs=0.02)

    test_lengths = test_df.groupby("unit_id")["cycle"].max()
    assert int(test_lengths.min()) == 31
    assert int(test_lengths.max()) == 303

    assert int(rul_s.min()) == 7
    assert int(rul_s.max()) == 145
    assert int((rul_s > 125).sum()) == 11

