"""Shared aerospace publication styling and figure export helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Colorblind-safe aerospace publication palette (Okabe-Ito inspired)
PALETTE: dict[str, str] = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "slate": "#334155",
    "muted": "#94A3B8",
    "light_grey": "#CBD5E1",
    "grid": "#E2E8F0",
    "bg": "#FFFFFF",
    "panel_bg": "#F8FAFC",
}

SUBSYSTEM_COLORS: dict[str, str] = {
    "HPC": "#0072B2",
    "LPT": "#D55E00",
    "LPC": "#56B4E9",
    "Combustor": "#E69F00",
    "Rotor speed": "#009E73",
    "Bypass": "#CC79A7",
    "Turbine cooling": "#1B365D",
    "Bleed": "#7C3AED",
    "Fan/Inlet": "#64748B",
    "Overall": "#475569",
    "Control": "#94A3B8",
    "Operating setting": "#94A3B8",
    "Health Index": "#0F766E",
    "Physical Indicators": "#B45309",
}


def apply_style() -> None:
    """Configure Matplotlib rcParams for clean, readable aerospace figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["slate"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": PALETTE["light_grey"],
            "legend.framealpha": 0.92,
            "savefig.facecolor": PALETTE["bg"],
            "savefig.edgecolor": PALETTE["bg"],
        }
    )


def source_caption(subset: str = "FD001") -> str:
    """Return the standardized dataset citation caption."""
    return f"Source: NASA C-MAPSS {subset} | Saxena et al. (2008)"


def add_title_and_caption(
    fig: Figure,
    title: str,
    *,
    subtitle: str | None = None,
    subset: str = "FD001",
    title_y: float = 0.975,
    subtitle_y: float = 0.935,
    caption_y: float = 0.012,
) -> None:
    """Add consistent title, optional subtitle, and bottom-right source caption."""
    fig.text(
        0.5,
        title_y,
        title,
        ha="center",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    if subtitle:
        fig.text(
            0.5,
            subtitle_y,
            subtitle,
            ha="center",
            va="top",
            fontsize=9.8,
            color=PALETTE["slate"],
        )
    fig.text(
        0.99,
        caption_y,
        source_caption(subset),
        ha="right",
        va="bottom",
        fontsize=8.2,
        style="italic",
        color=PALETTE["slate"],
    )


def save_figure(
    fig: Figure,
    path: Path,
    *,
    dpi: int = 180,
    max_mb: float = 1.5,
) -> Path:
    """Save ``fig`` to ``path`` as PNG, close it, and enforce the size limit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, format="png")
    plt.close(fig)

    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Failed to write non-empty PNG figure: {path}")
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise ValueError(
            f"Figure {path.name} is {size_mb:.2f} MB, exceeding limit {max_mb:.2f} MB."
        )
    return path
