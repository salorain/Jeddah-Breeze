"""Tier 0 figures for the manuscript (Fig. 14 and Fig. S5) from the saved Tier 0 grids.

    python scripts/make_tier0_composite.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr import viz  # noqa: E402
from jvr.config import RESULTS_DIR  # noqa: E402


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    g = np.load(RESULTS_DIR / "tier0" / "tier0_grid.npz")
    a = np.load(RESULTS_DIR / "tier0" / "tier0_access.npz")
    sea = a["sea"]
    cell = float(g["cell"])
    ny, nx = g["lambda_p"].shape
    ext = [float(g["x0"]) / 1e3, (float(g["x0"]) + nx * cell) / 1e3,
           float(g["y0"]) / 1e3, (float(g["y0"]) + ny * cell) / 1e3]
    panels = [
        (g["lambda_f_day"], "(a) Day-weighted frontal area index $\\lambda_F$", "$\\lambda_F$ (UTCI-weighted onshore sectors)", 0.6),
        (a["path_lf"], "(b) Breeze accessibility", "mean $\\lambda_F$ along least-cost path", 0.25),
        (np.where(g["lambda_p"] > 0.02, g["h_mean"], np.nan), "(c) Mean building height", "m", 30),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 7.4), sharey=True)
    for ax, (arr, title, label, vmax) in zip(axes, panels):
        m = np.ma.masked_where(sea | ~np.isfinite(arr), arr)
        im = ax.imshow(m, origin="lower", extent=ext, cmap="jvr_seq", vmin=0, vmax=vmax, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~sea, np.ones_like(arr)), origin="lower", extent=ext,
                  cmap=ListedColormap([viz.NEUTRAL]), interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("UTM 37N easting (km)")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.09, aspect=25, orientation="horizontal")
        cb.set_label(label, fontsize=8.5)
    axes[0].set_ylabel("UTM 37N northing (km)")
    viz.save(fig, RESULTS_DIR / "figures" / "tier0_maps.png")

    # Fig. S5: plan area index on its own
    fig, ax = plt.subplots(figsize=(4.6, 7.6))
    m = np.ma.masked_where(sea, g["lambda_p"])
    im = ax.imshow(m, origin="lower", extent=ext, cmap="jvr_seq", vmin=0, vmax=0.7, interpolation="nearest")
    ax.imshow(np.ma.masked_where(~sea, np.ones_like(g["lambda_p"])), origin="lower", extent=ext,
              cmap=ListedColormap([viz.NEUTRAL]), interpolation="nearest")
    ax.set_xlabel("UTM 37N easting (km)")
    ax.set_ylabel("UTM 37N northing (km)")
    ax.set_title("Plan area index, 100 m grid")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6).set_label("$\\lambda_P$")
    viz.save(fig, RESULTS_DIR / "figures" / "tier0_lambda_p.png")


if __name__ == "__main__":
    main()
