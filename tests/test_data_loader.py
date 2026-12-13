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

import pytest

from turbofan_pm.config import DEFAULT_CONFIG_PATH, Config, load_config
from turbofan_pm.data_loader import (
    compute_sha256,
    download_dataset,
    expected_txt_files,
    has_extracted_files,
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
