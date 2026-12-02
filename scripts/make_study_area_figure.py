"""Study-area figure for the manuscript: terrain, built-up area, stations, transect and profile.

    python scripts/make_study_area_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr import viz  # noqa: E402
from jvr.config import OEJN, RESULTS_DIR, TRANSECT_POINTS  # noqa: E402
from jvr.data import rasters  # noqa: E402
from jvr.morph.heights import ground_from_dsm  # noqa: E402

BBOX = (38.85, 21.15, 40.45, 22.00)
AL_BALAD = (39.1875, 21.485)


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap

    dem = rasters.fetch_dem(BBOX)
    dsm, ext = rasters.read_window(dem, BBOX, res_deg=1 / 600, resampling="average")
    ground = ground_from_dsm(dsm, window_px=5, smooth_px=1.0)
    wc = rasters.fetch_worldcover((39.0, 21.2, 39.6, 21.95))
    wca, wext = rasters.read_window(wc, BBOX, res_deg=1 / 600, resampling="mode")
    built = wca == 50
    lon_g = np.linspace(ext[0], ext[2], ground.shape[1])[None, :]
    # WorldCover is only fetched east of 39 E; west of the shore the DEM is ~0 m sea surface
    sea = ((wca == 80) & (ground < 3)) | ((dsm < 1.0) & (lon_g < 39.2))

    terrain = LinearSegmentedColormap.from_list("terrain_neutral", ["#f4f1ea", "#d9d2c3", "#b9ad96", "#8f8370", "#5f5649"])
    fig = plt.figure(figsize=(9.2, 6.4))
    ax = fig.add_axes([0.07, 0.30, 0.86, 0.66])
    im = ax.imshow(np.ma.masked_where(sea, ground), extent=[ext[0], ext[2], ext[1], ext[3]], cmap=terrain,
                   vmin=0, vmax=1800, interpolation="bilinear")
    ax.imshow(np.ma.masked_where(~sea, np.ones_like(ground)), extent=[ext[0], ext[2], ext[1], ext[3]],
              cmap=ListedColormap(["#cfe0ee"]), interpolation="nearest")
    ax.imshow(np.ma.masked_where(~built, np.ones_like(ground)), extent=[wext[0], wext[2], wext[1], wext[3]],
              cmap=ListedColormap([viz.SERIES[1]]), alpha=0.75, interpolation="nearest")
    ax.contour(np.linspace(ext[0], ext[2], ground.shape[1]), np.linspace(ext[3], ext[1], ground.shape[0]), ground,
               levels=[200, 500, 1000, 1500], colors=[viz.INK2], linewidths=0.4)
    lats = np.array([p[0] for p in TRANSECT_POINTS.values()])
    lons = np.array([p[1] for p in TRANSECT_POINTS.values()])
    ax.plot(lons, lats, color=viz.INK, lw=0.8, zorder=4)
    ax.scatter(lons, lats, s=18, color=viz.SURFACE, edgecolor=viz.INK, lw=0.9, zorder=7)
    labels = {"offshore_30km": "offshore 30 km", "coast": "coast", "city_east": "city east",
              "inland_25km": "inland 25 km", "foothills": "foothills", "escarpment": "escarpment"}
    for name, (la, lo) in TRANSECT_POINTS.items():
        if name in labels:
            above = name == "coast"
            ax.annotate(labels[name], (lo, la), xytext=(-2 if above else 3, 6 if above else -11),
                        textcoords="offset points", fontsize=7.5, color=viz.INK, ha="right" if above else "left")
    ax.scatter([OEJN.lon], [OEJN.lat], marker="^", s=55, color=viz.SERIES[0], edgecolor=viz.SURFACE, lw=0.8, zorder=6)
    ax.annotate("OEJN (WMO 41024)", (OEJN.lon, OEJN.lat), xytext=(5, 4), textcoords="offset points", fontsize=8,
                color=viz.INK)
    ax.scatter([AL_BALAD[0]], [AL_BALAD[1]], marker="s", s=70, color=viz.SERIES[6], edgecolor=viz.SURFACE, lw=0.8,
               zorder=6)
    ax.annotate("Al-Balad", AL_BALAD, xytext=(-2, -14), textcoords="offset points", fontsize=8, color=viz.INK,
                ha="left")
    ax.annotate("Red Sea", (38.95, 21.75), fontsize=9, color=viz.INK2, style="italic")
    ax.annotate("Hijaz escarpment", (40.05, 21.78), fontsize=8.5, color=viz.INK, style="italic")
    ax.annotate("Makkah basin", (39.78, 21.30), fontsize=8, color=viz.INK2, style="italic")
    ax.set_xlim(BBOX[0], BBOX[2])
    ax.set_ylim(BBOX[1], BBOX[3])
    ax.set_aspect(1 / np.cos(np.radians(21.5)))
    ax.set_xlabel("longitude (° E)")
    ax.set_ylabel("latitude (° N)")
    ax.grid(False)
    ax.set_title("(a) Jeddah, the coastal plain and the Hijaz escarpment")
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.01)
    cb.set_label("ground elevation (m), Copernicus GLO-30")
    ax.text(0.01, 0.02, "orange: built-up (ESA WorldCover 2021)   contours: 200, 500, 1000, 1500 m",
            transform=ax.transAxes, fontsize=7.5, color=viz.INK2)

    ax2 = fig.add_axes([0.07, 0.07, 0.80, 0.16])
    lons_p, zp = rasters.transect(ground, ext, 21.5, 38.9, 40.45, 600)
    ax2.fill_between(lons_p, 0, np.clip(zp, 0, None), color="#cbbfa8", lw=0)
    ax2.plot(lons_p, np.clip(zp, 0, None), color=viz.INK2, lw=1.0)
    for name, (la, lo) in TRANSECT_POINTS.items():
        ax2.axvline(lo, color=viz.INK2, lw=0.7, ls=(0, (3, 2)), zorder=3)
    ax2.set_xlim(38.85, 40.45)
    ax2.set_ylim(0, 2000)
    ax2.set_ylabel("m")
    ax2.set_xlabel("longitude (° E) along 21.5° N")
    ax2.grid(False)
    ax2.set_title("(b) Ground profile along 21.5° N: coastal plain, isolated hills, escarpment beginning ~110 km inland",
                  fontsize=9.5)
    viz.save(fig, RESULTS_DIR / "figures" / "study_area.png")


if __name__ == "__main__":
    main()
