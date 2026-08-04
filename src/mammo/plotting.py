"""A single visual language for every figure the project produces.

BI-RADS density is ordinal, so the four classes get a single-hue sequential ramp rather
than four unrelated colours - the reader should be able to see that D is "more" than A
without consulting a legend. Unordered attributes use the categorical slots in fixed
order. Both palettes were checked for colour-vision-deficiency separation and for
contrast against the page.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIG_DIR, METRICS_JSON, RESULTS_DIR, ROOT, TABLE_DIR

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e6e5e1"
AXIS = "#c3c2b7"

#: Ordinal ramp for density A -> D: one hue, monotone lightness.
DENSITY_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]
#: Categorical slots, in fixed order. Never cycled, never reassigned by rank.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]

POSITIVE = "#1baf7a"
NEGATIVE = "#e34948"
NEUTRAL = "#8a8984"
SEQUENTIAL_CMAP = "Blues"


def setup_style() -> None:
    """Recessive axes, light grid, quiet text: the data should carry the contrast."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlepad": 24,
            "axes.labelcolor": INK_SECONDARY,
            "axes.labelsize": 10,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 10,
            "figure.dpi": 130,
        }
    )


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """Bold title with an optional quiet subtitle underneath.

    The subtitle is where the finding goes: a title says what the chart is, a subtitle
    says what it shows.
    """
    ax.set_title(title, pad=24 if subtitle else 10)
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=9,
            color=INK_SECONDARY,
            va="bottom",
        )


def heatmap_grid(ax, n: int) -> None:
    """Hairline separators between cells of a confusion-style matrix."""
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def save_fig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  figure -> {_relative(path)}")
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    print(f"  table  -> {_relative(path)}")
    return path


def update_metrics(section: str, values: dict) -> None:
    """Merge a block of headline numbers into ``results/metrics.json``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    blob = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    blob[section] = _jsonify(values)
    METRICS_JSON.write_text(json.dumps(blob, indent=2, sort_keys=True) + "\n")
    print(f"  metrics-> {_relative(METRICS_JSON)} [{section}]")


def _jsonify(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    return obj


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
