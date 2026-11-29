"""Shared visualization utilities, styles, and figure exporters for Economic Complexity notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Global directory for figure exports
FIGURES_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_academic_style() -> None:
    """Configure publication-ready aesthetic parameters for matplotlib and seaborn."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
        "figure.dpi": 150,
        "axes.edgecolor": "#2d3436",
        "axes.linewidth": 1.0,
        "grid.color": "#dfe6e9",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> Path:
    """Save matplotlib figure as both high-resolution PNG and vector PDF.

    Args:
        fig: Matplotlib Figure instance.
        filename: Base name of output file (e.g., 'fig1_validation_accuracy').
        dpi: Dots per inch for raster export (default: 300).

    Returns:
        Path to the saved PNG file.
    """
    base_name = Path(filename).stem
    png_path = FIGURES_DIR / f"{base_name}.png"
    pdf_path = FIGURES_DIR / f"{base_name}.pdf"

    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path


# Color palettes
COUNTRY_PALETTE = {
    "TUR": "#d63031",  # Vivid crimson
    "CHN": "#e17055",  # Terra cotta
    "KOR": "#0984e3",  # Dodger blue
    "DEU": "#2d3436",  # Charcoal dark
    "USA": "#6c5ce7",  # Purple indigo
    "BRA": "#00b894",  # Mint green
    "NOR": "#00cec9",  # Cyan teal
    "RUS": "#fdcb6e",  # Ochre yellow
    "SAU": "#b2bec3",  # Slate gray
    "BGD": "#e84393",  # Deep pink
    "HTI": "#a29bfe",  # Lavender
    "CHE": "#fd79a8",  # Rose
    "JPN": "#636e72",  # Gunmetal
}

SECTOR_COLORS = [
    "#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
    "#e6ab02", "#a6761d", "#666666", "#1b9e77", "#e41a1c"
]
