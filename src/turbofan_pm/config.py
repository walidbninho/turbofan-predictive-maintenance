"""Configuration loading: ``configs/default.yaml`` -> frozen dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class Paths:
    """Project directories (absolute, resolved against the project root)."""

    raw: Path
    processed: Path
    models: Path
    metrics: Path
    plots: Path
    animations: Path


@dataclass(frozen=True)
class SensorMeta:
    """Physical metadata for a single C-MAPSS sensor channel (Saxena et al., 2008)."""

    name: str
    symbol: str
    description: str
    unit: str
    subsystem: str


@dataclass(frozen=True)
class Config:
    """Typed view of the YAML configuration."""

    seed: int
    paths: Paths
    data: dict[str, Any] = field(default_factory=dict)
    columns: dict[str, list[str]] = field(default_factory=dict)
    sensor_metadata: dict[str, SensorMeta] = field(default_factory=dict)
    preprocessing: dict[str, Any] = field(default_factory=dict)
    features: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    reliability: dict[str, Any] = field(default_factory=dict)
    demo: dict[str, Any] = field(default_factory=dict)
    viz: dict[str, Any] = field(default_factory=dict)

    @property
    def random_state(self) -> int:
        """Global deterministic seed alias (`random_state=42`)."""
        return self.seed

    @property
    def all_columns(self) -> list[str]:
        """The 26 C-MAPSS column names in file order."""
        c = self.columns
        return [*c["id"], *c["op_settings"], *c["sensors"]]

    @property
    def rul_cap(self) -> int:
        """Piecewise-linear RUL cap (R_early)."""
        return int(self.preprocessing["rul_cap"])

    @property
    def r_early(self) -> int:
        """Alias for ``rul_cap`` (R_early = 125 cycles)."""
        return self.rul_cap

    @property
    def std_threshold(self) -> float:
        """Standard-deviation threshold for near-constant sensor pruning."""
        return float(self.preprocessing["std_threshold"])

    @property
    def windows(self) -> list[int]:
        """Causal rolling / EMA window lengths in cycles."""
        return [int(w) for w in self.features["windows"]]

    @property
    def slope_window(self) -> int:
        """Causal rolling linear-regression window length in cycles."""
        return int(self.features["slope_window"])

    @property
    def alert_threshold(self) -> int:
        """Predicted-RUL threshold (cycles) triggering a maintenance alert."""
        return int(self.demo["alert_threshold"])


def load_config(path: str | Path | None = None, root: str | Path | None = None) -> Config:
    """Load the YAML config and resolve relative paths against ``root`` (default project root)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    base = Path(root) if root is not None else PROJECT_ROOT
    with cfg_path.open(encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    paths = Paths(**{k: (base / v).resolve() for k, v in raw["paths"].items()})
    sensor_meta = {
        name: SensorMeta(
            name=name,
            symbol=str(meta["symbol"]),
            description=str(meta["description"]),
            unit=str(meta["unit"]),
            subsystem=str(meta["subsystem"]),
        )
        for name, meta in raw.get("sensor_metadata", {}).items()
    }
    return Config(
        seed=int(raw["seed"]),
        paths=paths,
        data=raw.get("data", {}),
        columns=raw.get("columns", {}),
        sensor_metadata=sensor_meta,
        preprocessing=raw.get("preprocessing", {}),
        features=raw.get("features", {}),
        model=raw.get("model", {}),
        reliability=raw.get("reliability", {}),
        demo=raw.get("demo", {}),
        viz=raw.get("viz", {}),
    )
