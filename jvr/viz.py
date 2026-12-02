"""Figure style shared by every script: one palette, thin marks, recessive chrome.

Categorical slots are used in fixed order (never cycled), magnitude uses a
single blue ramp, signed quantities a blue-red diverging map with a gray
midpoint. No figure uses two y-axes.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"

BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("jvr_seq", BLUE_RAMP)
DIV = LinearSegmentedColormap.from_list("jvr_div", ["#104281", "#3987e5", "#9ec5f4", NEUTRAL,
                                                    "#f4a7a6", "#e66767", "#a8302f"])


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "legend.frameon": False, "legend.fontsize": 8.5, "text.color": INK,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "savefig.dpi": 160,
        "savefig.bbox": "tight", "image.cmap": "jvr_seq",
    })
    try:
        matplotlib.colormaps.register(SEQ)
        matplotlib.colormaps.register(DIV)
    except ValueError:
        pass


def save(fig, path) -> None:
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
