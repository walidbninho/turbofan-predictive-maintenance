"""Shared pytest fixtures, including a small synthetic C-MAPSS-like dataset (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_pm.config import Config, load_config

N_UNITS = 5
CONSTANT_SENSORS = ("s1", "s5", "s10", "s16", "s18", "s19")


@pytest.fixture(scope="session")
def cfg() -> Config:
    """Default project configuration."""
    return load_config()


def make_synthetic_cmapss(
    columns: list[str], n_units: int = N_UNITS, seed: int = 42
) -> pd.DataFrame:
    """Generate a C-MAPSS-like run-to-failure frame with 26 columns.

    Each unit has a random lifetime; informative sensors drift exponentially towards failure,
    some sensors are constant (as in FD001), all with Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    sensors = [c for c in columns if c.startswith("s")]
    frames = []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(130, 220))
        cycle = np.arange(1, life + 1)
        wear = np.exp((cycle - life) / 40.0)  # 0 -> 1 near failure
        data: dict[str, np.ndarray] = {
            "unit_id": np.full(life, unit),
            "cycle": cycle,
            "op_setting_1": rng.normal(0.0, 0.002, life),
            "op_setting_2": rng.normal(0.0, 0.0003, life),
            "op_setting_3": np.full(life, 100.0),
        }
        for i, s in enumerate(sensors):
            base = 100.0 + 10.0 * i
            if s in CONSTANT_SENSORS:
                data[s] = np.full(life, base)
            else:
                sign = 1.0 if i % 2 == 0 else -1.0
                data[s] = base + sign * 2.0 * wear + rng.normal(0.0, 0.1, life)
        frames.append(pd.DataFrame(data))
    df = pd.concat(frames, ignore_index=True)[columns]
    return df.astype({"unit_id": "int64", "cycle": "int64"})


@pytest.fixture()
def synthetic_train(cfg: Config) -> pd.DataFrame:
    """Synthetic C-MAPSS-like training frame (5 units, 26 columns)."""
    return make_synthetic_cmapss(cfg.all_columns)
