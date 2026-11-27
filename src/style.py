"""Shared plotting style."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from .config import FIGURES_DIR
from .utils import ensure_dirs

PALETTE = {
    "navy": "#1e3a8a",
    "blue": "#2563eb",
    "sky": "#60a5fa",
    "amber": "#f59e0b",
    "red": "#dc2626",
    "green": "#16a34a",
    "slate": "#64748b",
    "purple": "#7c3aed",
    "teal": "#0d9488",
}

RISK_COLORS = {"Low": "#16a34a", "Medium": "#f59e0b", "High": "#dc2626"}
SEGMENT_COLORS = {
    "High Performing": "#16a34a",
    "Average": "#2563eb",
    "At-Risk": "#dc2626",
}
STATUS_COLORS = {"Pass": "#16a34a", "Fail": "#dc2626"}


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linewidth": 0.8,
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "font.family": "DejaVu Sans",
            "legend.frameon": False,
        }
    )


def save_fig(fig, name: str, dpi: int = 150) -> None:
    ensure_dirs(FIGURES_DIR)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  figure  reports/figures/{name}")
