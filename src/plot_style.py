"""Shared publication chart styling for space-weather solar analytics."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

PALETTE = {
    "navy": "#0B132B",
    "slate": "#1E293B",
    "cyan": "#0EA5E9",
    "amber": "#F59E0B",
    "coral": "#EF4444",
    "emerald": "#10B981",
    "grid": "#E2E8F0",
    "muted": "#64748B",
    "bg_tint": "#F8FAFC",
}


def apply_pub_style() -> None:
    """Configure matplotlib rcParams for clean aerospace publication figures."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["navy"],
        "axes.labelsize": 10,
        "axes.labelcolor": PALETTE["slate"],
        "axes.edgecolor": PALETTE["slate"],
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": PALETTE["grid"],
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_fig(fig: plt.Figure, path: str | Path) -> Path:
    """Save figure at 300 DPI with tight bounding box and close it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
