"""NASA C-MAPSS dataset download, checksum verification, parsing, and validation."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from turbofan_pm.config import Config, load_config

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 65_536


def expected_txt_files(subsets: Sequence[str]) -> list[str]:
    """Return the expected C-MAPSS text filenames (train/test/RUL) for ``subsets``."""
    names: list[str] = []
    for subset in subsets:
        names.extend((f"train_{subset}.txt", f"test_{subset}.txt", f"RUL_{subset}.txt"))
    return names


def compute_sha256(path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_checksum(path: Path, expected_sha256: str) -> bool:
    """Return True iff ``path`` exists and matches ``expected_sha256``."""
    if not path.is_file():
        return False
    return compute_sha256(path) == expected_sha256.upper()


def has_extracted_files(raw_dir: Path, subsets: Sequence[str]) -> bool:
    """Return True iff all expected train/test/RUL text files exist and are non-empty."""
    for name in expected_txt_files(subsets):
        p = raw_dir / name
        if not p.is_file() or p.stat().st_size == 0:
            return False
    return True


def _download_file(url: str, dest: Path, user_agent: str, timeout: int = 60) -> None:
    """Download ``url`` to ``dest`` via HTTP GET with a browser User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent}, method="GET")
    part_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part_path.open("wb") as out:
            shutil.copyfileobj(resp, out, length=_CHUNK_SIZE)
        part_path.replace(dest)
    except Exception:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        raise


def _resolve_zenodo_url(
    api_url: str, zip_name: str, user_agent: str, timeout: int = 30
) -> str:
    """Resolve the direct download URL for ``zip_name`` from the Zenodo record API."""
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": user_agent, "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    files = payload.get("files", [])
    for entry in files:
        key = str(entry.get("key", ""))
        if key == zip_name or key.lower().endswith(".zip"):
            links = entry.get("links", {})
            url = links.get("self") or links.get("download")
            if url:
                return str(url)
    raise ValueError(f"No matching zip file '{zip_name}' found in Zenodo record {api_url}.")


def _extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract ``zip_path`` into ``dest_dir`` and return extracted file paths."""
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_resolved / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
            extracted.append(target)
    return extracted


def download_dataset(cfg: Config, force: bool = False) -> Path:
    """Download, verify (SHA-256), and extract NASA C-MAPSS into ``cfg.paths.raw``.

    Idempotent: skips network calls when ``CMAPSSData.zip`` passes SHA-256 verification
    and all 12 subset text files are already extracted.
    Falls back from the NASA primary URL to the Zenodo record API, and raises a clear
    manual-placement error if every source fails.
    """
    raw_dir = cfg.paths.raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_name = str(cfg.data["zip_name"])
    zip_path = raw_dir / zip_name
    expected_sha = str(cfg.data["sha256"]).upper()
    subsets = [str(s) for s in cfg.data["subsets"]]
    user_agent = str(cfg.data["user_agent"])
    primary_url = str(cfg.data["url"])
    zenodo_api_url = str(cfg.data["zenodo_api_url"])
    zenodo_url = str(cfg.data["zenodo_url"])

    if not force and verify_checksum(zip_path, expected_sha):
        if has_extracted_files(raw_dir, subsets):
            logger.info(
                "Dataset %s already present and SHA-256 verified in %s; skipping download.",
                zip_name,
                raw_dir,
            )
            return raw_dir
        logger.info("Archive %s verified; extracting missing subset files.", zip_path)
        _extract_zip(zip_path, raw_dir)
        return raw_dir

    errors: list[str] = []

    # 1. Primary NASA source (GET with browser User-Agent; HEAD returns 403)
    try:
        logger.info("Downloading %s from primary NASA source...", zip_name)
        _download_file(primary_url, zip_path, user_agent=user_agent)
        if verify_checksum(zip_path, expected_sha):
            _extract_zip(zip_path, raw_dir)
            if has_extracted_files(raw_dir, subsets):
                logger.info("Downloaded and extracted %s from NASA source.", zip_name)
                return raw_dir
            raise RuntimeError(
                "Archive extracted cleanly but expected subset txt files are missing."
            )
        actual = compute_sha256(zip_path)
        zip_path.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch (expected {expected_sha}, got {actual})")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Primary NASA URL ({primary_url}): {exc}")
        logger.warning("Primary download failed (%s). Trying Zenodo fallback...", exc)

    # 2. Fallback Zenodo record API
    try:
        resolved_url = _resolve_zenodo_url(zenodo_api_url, zip_name, user_agent=user_agent)
        logger.info("Downloading %s from Zenodo fallback (%s)...", zip_name, resolved_url)
        _download_file(resolved_url, zip_path, user_agent=user_agent)
        if verify_checksum(zip_path, expected_sha):
            _extract_zip(zip_path, raw_dir)
            if has_extracted_files(raw_dir, subsets):
                logger.info("Downloaded and extracted %s from Zenodo fallback.", zip_name)
                return raw_dir
            raise RuntimeError(
                "Archive extracted cleanly but expected subset txt files are missing."
            )
        actual = compute_sha256(zip_path)
        zip_path.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch (expected {expected_sha}, got {actual})")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Zenodo fallback ({zenodo_api_url}): {exc}")
        logger.error("Zenodo fallback failed: %s", exc)

    details = "\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(
        f"Failed to download {zip_name} from all configured sources.\n"
        f"{details}\n"
        f"Manual placement instructions:\n"
        f"  1. Download {zip_name} from {primary_url} or {zenodo_url}\n"
        f"  2. Verify SHA-256 == {expected_sha}\n"
        f"  3. Place {zip_name} inside: {raw_dir}\n"
        f"  4. Re-run: python main.py --stage download"
    )


download = download_dataset


def validate_cmapss_frame(df: pd.DataFrame, cfg: Config, *, name: str = "dataset") -> None:
    """Validate C-MAPSS DataFrame schema, dtypes, finiteness, and contiguous cycles."""
    expected_cols = cfg.all_columns
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"{name}: expected columns {expected_cols}, got {list(df.columns)}."
        )
    if df.empty:
        raise ValueError(f"{name}: DataFrame is empty.")
    if df.isna().any().any():
        bad_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"{name}: NaN values detected in columns {bad_cols}.")

    id_cols = cfg.columns["id"]
    float_cols = [*cfg.columns["op_settings"], *cfg.columns["sensors"]]
    for col in id_cols:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise TypeError(f"{name}: column '{col}' must be integer, got {df[col].dtype}.")
    for col in float_cols:
        if not pd.api.types.is_float_dtype(df[col]):
            raise TypeError(f"{name}: column '{col}' must be float, got {df[col].dtype}.")

    if not np.isfinite(df[float_cols].to_numpy()).all():
        raise ValueError(f"{name}: non-finite values detected in numeric columns.")

    if df.duplicated(subset=["unit_id", "cycle"]).any():
        raise ValueError(f"{name}: duplicate (unit_id, cycle) rows detected.")

    for unit_id, grp in df.groupby("unit_id", sort=True):
        cycles = grp["cycle"].to_numpy()
        expected = np.arange(1, len(cycles) + 1, dtype=cycles.dtype)
        if not np.array_equal(cycles, expected):
            raise ValueError(
                f"{name}: unit_id={unit_id} cycles are not contiguous 1..{len(cycles)}."
            )


def _read_cmapss_txt(path: Path, cfg: Config) -> pd.DataFrame:
    """Read a whitespace-delimited C-MAPSS train/test text file with strict typing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing C-MAPSS file: {path}. Run `python main.py --stage download` first."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # Strip any all-NaN trailing columns caused by trailing whitespace (defensive)
    df = df.dropna(axis=1, how="all")
    expected_cols = cfg.all_columns
    if df.shape[1] != len(expected_cols):
        raise ValueError(
            f"{path.name}: expected {len(expected_cols)} columns, found {df.shape[1]}."
        )
    df.columns = expected_cols

    id_cols = cfg.columns["id"]
    float_cols = [*cfg.columns["op_settings"], *cfg.columns["sensors"]]
    dtype_map: dict[str, str] = {c: "int64" for c in id_cols}
    dtype_map.update({c: "float64" for c in float_cols})
    return df.astype(dtype_map)


def _read_rul_txt(path: Path, test_df: pd.DataFrame) -> pd.Series:
    """Read a C-MAPSS RUL_FD00x.txt file and index it by sorted test ``unit_id``."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing C-MAPSS RUL file: {path}. Run `python main.py --stage download` first."
        )
    raw = pd.read_csv(path, sep=r"\s+", header=None).dropna(axis=1, how="all")
    if raw.shape[1] != 1:
        raise ValueError(f"{path.name}: expected 1 column, found {raw.shape[1]}.")
    if raw.isna().any().any():
        raise ValueError(f"{path.name}: NaN values detected in RUL targets.")

    unit_ids = np.sort(test_df["unit_id"].unique())
    if len(raw) != len(unit_ids):
        raise ValueError(
            f"{path.name}: RUL count ({len(raw)}) != test unit count ({len(unit_ids)})."
        )
    values = raw.iloc[:, 0].astype("int64").to_numpy()
    if (values < 0).any():
        raise ValueError(f"{path.name}: negative RUL values detected.")

    return pd.Series(values, index=pd.Index(unit_ids, name="unit_id"), name="rul")


def load_subset(
    subset: str = "FD001", cfg: Config | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load and validate ``(train_df, test_df, rul_series)`` for a C-MAPSS subset."""
    config = cfg if cfg is not None else load_config()
    valid_subsets = tuple(str(s) for s in config.data["subsets"])
    if subset not in valid_subsets:
        raise ValueError(f"Unknown subset '{subset}'. Expected one of {valid_subsets}.")

    raw_dir = config.paths.raw
    train_df = _read_cmapss_txt(raw_dir / f"train_{subset}.txt", config)
    test_df = _read_cmapss_txt(raw_dir / f"test_{subset}.txt", config)
    validate_cmapss_frame(train_df, config, name=f"train_{subset}")
    validate_cmapss_frame(test_df, config, name=f"test_{subset}")
    rul_series = _read_rul_txt(raw_dir / f"RUL_{subset}.txt", test_df)
    return train_df, test_df, rul_series

