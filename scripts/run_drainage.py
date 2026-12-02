"""Gap G1 screening: nocturnal cold-air drainage from the coastal plain into Jeddah.

KLAM_21-type single-layer model on the real Copernicus terrain (ground
surface recovered from the DSM), with Jeddah's actual built-up fraction
(ESA WorldCover) and building drag (Overture footprints + Tier 0 heights).

Scenarios (all identical except the city):
  desert            the JVR counterfactual: bare desert everywhere
  city              Jeddah as built
  city_wall25/60    + a continuous 25 m or 60 m frontage wall along the shore
  city_corridors    city with the desert run's main drainage paths kept open
                    (Stuttgart-style cold-air corridors)
  city_cool         city with nocturnal heat release cut from 45 to 15 W/m2
                    (e.g. district cooling rejecting heat to the sea)

    python scripts/run_drainage.py                  # run all scenarios (~minutes)
    python scripts/run_drainage.py --figures-only   # redraw figures from saved fields
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr import viz  # noqa: E402
from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.data import rasters  # noqa: E402
from jvr.morph import heights as H  # noqa: E402
from jvr.sim import drainage as D  # noqa: E402

BBOX = (39.05, 21.25, 39.95, 21.90)
RES = 1 / 240  # ~ 430 m
OUT = RESULTS_DIR / "drainage"
FIG = RESULTS_DIR / "figures"
CITY_LAT = (21.40, 21.80)


def build_terrain() -> tuple[D.Terrain, dict]:
    dem = rasters.fetch_dem(BBOX)
    dsm, ext = rasters.read_window(dem, BBOX)
    ground = H.ground_from_dsm(dsm, window_px=11, smooth_px=2.0)
    ny = int(round((BBOX[3] - BBOX[1]) / RES))
    nx = int(round((BBOX[2] - BBOX[0]) / RES))
    fy, fx = ground.shape[0] // ny, ground.shape[1] // nx
    z = ground[:ny * fy, :nx * fx].reshape(ny, fy, nx, fx).mean(axis=(1, 3))[::-1]  # row 0 = south

    wc = rasters.fetch_worldcover(BBOX)
    wca, wext = rasters.read_window(wc, BBOX)
    gy, gx = wca.shape[0] // ny, wca.shape[1] // nx
    w = wca[:ny * gy, :nx * gx].reshape(ny, gy, nx, gx)
    built = (w == 50).mean(axis=(1, 3))[::-1]
    water = (w == 80).mean(axis=(1, 3))[::-1]
    sea = (water > 0.5) & (z < 2.0)

    b = pd.read_parquet(RESULTS_DIR / "tier0" / "buildings_with_heights.parquet")
    ii = ((b.lat - BBOX[1]) / RES).astype(int)
    jj = ((b.lon - BBOX[0]) / RES).astype(int)
    ok = (ii >= 0) & (ii < ny) & (jj >= 0) & (jj < nx)
    lat_c = BBOX[1] + (np.arange(ny) + 0.5) * RES
    dx = 6371e3 * np.radians(RES) * np.cos(np.radians(lat_c.mean()))
    dy = 6371e3 * np.radians(RES)
    cell = dx * dy
    lp = np.zeros((ny, nx))
    lf = np.zeros((ny, nx))
    hs = np.zeros((ny, nx))
    np.add.at(lp, (ii[ok], jj[ok]), b.area_m2[ok])
    np.add.at(lf, (ii[ok], jj[ok]), b.h[ok] * np.sqrt(b.area_m2[ok]))  # isotropic frontal width
    np.add.at(hs, (ii[ok], jj[ok]), b.h[ok] * b.area_m2[ok])
    hb = np.where(lp > 0, hs / np.maximum(lp, 1e-9), 0.0)
    T = D.Terrain(z=z, dx=dx, dy=dy, sea=sea, urban_frac=np.where(sea, 0, built),
                  lambda_f=lf / cell, lambda_p=lp / cell, h_bldg=hb)
    meta = {"nx": nx, "ny": ny, "dx_m": dx, "dy_m": dy, "max_elev_m": float(z.max()),
            "built_cells": int((built > 0.3).sum())}
    return T, meta


def with_city(T: D.Terrain, on: bool) -> D.Terrain:
    if on:
        return T
    z = np.zeros_like(T.z)
    return D.Terrain(z=T.z, dx=T.dx, dy=T.dy, sea=T.sea, urban_frac=z, lambda_f=z, lambda_p=z, h_bldg=z)


def coastal_wall(T: D.Terrain, height: float = 25.0) -> D.Terrain:
    """First land cell east of the sea in each city row becomes a continuous wall."""
    wall = np.zeros_like(T.sea)
    lat_c = BBOX[1] + (np.arange(T.z.shape[0]) + 0.5) * RES
    for r in np.flatnonzero((lat_c >= CITY_LAT[0]) & (lat_c <= CITY_LAT[1])):
        land = np.flatnonzero(~T.sea[r])
        if land.size:
            wall[r, land[0]] = True
    return D.Terrain(**{**T.__dict__, "wall": wall, "wall_h": np.full(T.z.shape, height)})


def corridors(T: D.Terrain, desert_flux: np.ndarray, share: float = 0.12) -> tuple[D.Terrain, np.ndarray]:
    """Keep the strongest natural drainage paths through the city open (Stuttgart rule)."""
    urban = T.urban_frac > 0.2
    thr = np.quantile(desert_flux[urban], 1 - share)
    path = urban & (desert_flux >= thr)
    f = np.where(path, 0.15, 1.0)  # corridors: open space, parks, low-rise only
    T2 = D.Terrain(**{**T.__dict__, "urban_frac": T.urban_frac * f, "lambda_f": T.lambda_f * f,
                      "lambda_p": T.lambda_p * f})
    return T2, path


def main() -> None:
    viz.setup()

    OUT.mkdir(parents=True, exist_ok=True)
    T, meta = build_terrain()
    ny, nx = T.z.shape
    lat_c = BBOX[1] + (np.arange(ny) + 0.5) * RES
    lon_c = BBOX[0] + (np.arange(nx) + 0.5) * RES
    rows = slice(int(np.searchsorted(lat_c, CITY_LAT[0])), int(np.searchsorted(lat_c, CITY_LAT[1])))
    rr = np.arange(rows.start, rows.stop)
    shore = np.array([np.flatnonzero(~T.sea[r])[0] if (~T.sea[r]).any() else 0 for r in rr])
    transects = {"east_edge_39.32E": (int(np.searchsorted(lon_c, 39.32)), rows),
                 "mid_city_39.24E": (int(np.searchsorted(lon_c, 39.24)), rows),
                 "to_sea": (np.maximum(shore - 1, 0), rr)}  # first sea cell west of the shore
    hours = 10.0  # 19:00 -> 05:00 AST

    results = {}
    fields = {}

    def run(name, terrain, cfg=None):
        m = D.ColdAirModel(terrain, cfg)
        m.run(hours, transects=transects)
        u, v = m.velocities()
        fields[name] = {"h": m.h.copy(), "speed": np.hypot(u, v), "deficit": m.deficit(),
                        "flux": np.hypot(m.hu, m.hv)}
        log = pd.DataFrame(m.flux_log)
        log.to_csv(OUT / f"{name}_fluxes.csv", index=False)
        results[name] = log.iloc[-1].to_dict()
        print(name, {k: round(v, 1) for k, v in results[name].items()}, flush=True)

    run("desert", with_city(T, False))
    run("city", T)
    run("city_wall25", coastal_wall(T, 25.0))
    run("city_wall60", coastal_wall(T, 60.0))
    Tc, path = corridors(T, fields["desert"]["flux"])
    run("city_corridors", Tc)
    run("city_cool", T, D.DrainageConfig(urban_w_m2=15.0))

    urban = (T.urban_frac > 0.3) & ~T.sea
    summary = []
    for name, f in fields.items():
        ref = fields["desert"]
        with np.errstate(invalid="ignore", divide="ignore"):
            jvr_night = np.nanmedian(np.where(urban, f["speed"] / np.maximum(ref["speed"], 1e-3), np.nan))
        summary.append({"scenario": name,
                        "flux_east_edge_m3s": results[name]["east_edge_39.32E"],
                        "flux_mid_city_m3s": results[name]["mid_city_39.24E"],
                        "flux_to_sea_m3s": results[name]["to_sea"],
                        "city_depth_m": float(np.nanmedian(np.where(urban, f["h"], np.nan))),
                        "city_deficit_K": float(np.nanmedian(np.where(urban, f["deficit"], np.nan))),
                        "city_speed_ms": float(np.nanmedian(np.where(urban, f["speed"], np.nan))),
                        # layer-averaged drainage-speed ratio; not a pedestrian-level JVR (reviewer R1.2)
                        "drainage_speed_ratio_median": float(jvr_night)})
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({**meta, "corridor_cells": int(path.sum())}, indent=1))
    print(s.round(3).to_string(index=False))
    np.savez_compressed(OUT / "fields.npz", z=T.z, sea=T.sea, urban=T.urban_frac, corridor=path,
                        **{f"{k}_{q}": v for k, f in fields.items() for q, v in f.items()})

    make_figures(fields, T.sea, T.urban_frac, s)

SCENARIO_LABELS = {"desert": "Desert\n(counterfactual)", "city": "As built", "city_wall25": "25 m\nfrontage wall",
                   "city_wall60": "60 m\nfrontage wall", "city_corridors": "Corridors\nopen", "city_cool": "Cool city"}


def make_figures(fields: dict, sea: np.ndarray, urban: np.ndarray, s: pd.DataFrame) -> None:
    """Fig. 13 (maps) and Fig. S4 (outflow bars) from the 05:00 AST fields."""
    import matplotlib.pyplot as plt

    ny, nx = sea.shape
    lat_c = BBOX[1] + (np.arange(ny) + 0.5) * RES
    lon_c = BBOX[0] + (np.arange(nx) + 0.5) * RES
    ext = [BBOX[0], BBOX[2], BBOX[1], BBOX[3]]
    # ratios are only meaningful where the counterfactual actually drains (> 0.3 m/s)
    land = ~sea & (fields["desert"]["speed"] > 0.3)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(land, fields["city"]["speed"] / np.maximum(fields["desert"]["speed"], 1e-3), np.nan)
        dwall = np.where(land, fields["city_wall60"]["h"] - fields["city"]["h"], np.nan)
        dcool = np.where(land, fields["city_cool"]["speed"] / np.maximum(fields["city"]["speed"], 1e-3), np.nan)
    panels = [
        (np.where(~sea, fields["desert"]["deficit"], np.nan), "(a) Desert counterfactual: heat deficit (K)", "jvr_seq", 0, 8),
        (ratio, "(b) Drainage-speed ratio, as-built / desert", "jvr_div", 0, 2),
        (dwall, "(c) 60 m frontage wall: change in layer depth (m)", "jvr_div", -20, 20),
        (dcool, "(d) Cool city: speed / as-built speed", "jvr_div", 0, 2),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True, sharey=True)
    for ax, (arr, title, cmap, lo, hi) in zip(axes.ravel(), panels):
        im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(lon_c, lat_c, np.ma.masked_where(sea, urban), levels=[0.3], colors=[viz.INK2], linewidths=0.6)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)
    for ax in axes[1]:
        ax.set_xlabel("longitude (° E)")
    for ax in axes[:, 0]:
        ax.set_ylabel("latitude (° N)")
    fig.suptitle("Nocturnal drainage at 05:00 AST over real terrain (dark line: 30% built-up fraction)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    viz.save(fig, FIG / "drainage_deficit_maps.png")

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    xs = np.arange(len(s))
    ax.bar(xs, s.flux_to_sea_m3s / 1e6, color=viz.SERIES[0], width=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([SCENARIO_LABELS.get(n, n) for n in s.scenario], fontsize=8.5)
    ax.set_ylabel("cold-air outflow to the sea,\n21.40–21.80° N (10⁶ m³ s⁻¹)")
    ax.set_title("How much night drainage gets through the city to the sea")
    for x, v in zip(xs, s.flux_to_sea_m3s / 1e6):
        ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
                    color=viz.INK2)
    viz.save(fig, FIG / "drainage_flux_scenarios.png")


def figures_only() -> None:
    """Redraw the figures from results/drainage/fields.npz and summary.csv without re-running."""
    viz.setup()
    d = np.load(OUT / "fields.npz")
    names = sorted({k.rsplit("_", 1)[0] for k in d.files if k.endswith(("_h", "_speed", "_deficit", "_flux"))})
    fields = {n: {q: d[f"{n}_{q}"] for q in ("h", "speed", "deficit", "flux")} for n in names}
    make_figures(fields, d["sea"], d["urban"], pd.read_csv(OUT / "summary.csv"))


if __name__ == "__main__":
    if "--figures-only" in sys.argv:
        figures_only()
    else:
        main()
