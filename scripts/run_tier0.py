"""Tier 0: city-wide morphometric screening of Jeddah on a 100 m grid (proposal WP4).

Inputs: Overture buildings (OSM + Microsoft ML footprints), Copernicus GLO-30
DSM (for heights), ESA WorldCover (sea mask), and the day/night sector
weights from analyse_climatology.py.

Outputs (results/tier0/): grids as .npz, the G6 height-error tables, the
Al-Balad morphometric anchor, and figures.

    python scripts/run_tier0.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr import viz  # noqa: E402
from jvr.config import JEDDAH_BBOX, OVERTURE_RELEASE, RESULTS_DIR, UTM_EPSG  # noqa: E402
from jvr.data import overture, rasters  # noqa: E402
from jvr.met.refheight import sector_centre  # noqa: E402
from jvr.morph import heights as H  # noqa: E402
from jvr.morph import morphometrics as M  # noqa: E402

OUT = RESULTS_DIR / "tier0"
FIG = RESULTS_DIR / "figures"
AL_BALAD = (39.180, 21.478, 39.195, 21.492)  # lon0, lat0, lon1, lat1 (historic core, approximate)


def main() -> None:
    import shapely
    from pyproj import Transformer

    viz.setup()
    import matplotlib
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    facts = {}

    # ------------------------------------------------------------ buildings
    b = overture.fetch_buildings(JEDDAH_BBOX, release=OVERTURE_RELEASE)
    geoms = shapely.from_wkb(b["geometry_utm"].to_numpy())
    area = shapely.area(geoms)
    keep = area >= 15.0  # drop sheds / artefacts
    b, geoms, area = b[keep].reset_index(drop=True), geoms[keep], area[keep]
    cen = shapely.centroid(geoms)
    to_ll = Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    lon, lat = to_ll.transform(shapely.get_x(cen), shapely.get_y(cen))
    facts["buildings"] = int(len(b))
    facts["building_sources"] = b.source_datasets.value_counts().to_dict()

    # ------------------------------------------------------------ heights (G6)
    dem = rasters.fetch_dem(JEDDAH_BBOX)
    dsm, ext = rasters.read_window(dem, JEDDAH_BBOX)
    nd = H.ndsm(dsm, window_px=11, smooth_px=2.0)
    h_nd = H.sample(nd, ext, lon, lat)
    imp = H.impute(b, area, h_nd)
    cv = H.cross_validate(b, area, h_nd)
    for k, t in cv.items():
        t.to_csv(OUT / f"g6_height_cv_{k.replace('+', '_')}.csv", index=False)
    facts["height_sources"] = imp.h_source.value_counts().to_dict()
    facts["tagged_buildings"] = int(np.isfinite(imp.h_obs).sum())
    facts["g6_rmse_class_only"] = float(cv["class"].query("height_class == 'all'").rmse_m.iloc[0])
    facts["g6_rmse_ndsm_class"] = float(cv["ndsm+class"].query("height_class == 'all'").rmse_m.iloc[0])
    lowmid = cv["ndsm+class"][cv["ndsm+class"].height_class.isin(["0-8 m", "8-15 m", "15-30 m"])]
    facts["g6_rmse_ndsm_class_below_30m"] = float(np.sqrt((lowmid.rmse_m ** 2 * lowmid.n).sum() / lowmid.n.sum()))
    facts["dsm_contains_towers"] = False  # see g6 tables: >60 m buildings have nDSM < 13 m
    h = imp.h.to_numpy()
    pd.DataFrame({"lon": lon, "lat": lat, "area_m2": area, "h": h, "h_source": imp.h_source,
                  "h_obs": imp.h_obs, "h_ndsm": imp.h_ndsm}).to_parquet(OUT / "buildings_with_heights.parquet")

    # ------------------------------------------------------------ grid morphometrics
    bounds = shapely.total_bounds(geoms)
    grid = M.Grid.covering(tuple(bounds), 100.0)
    wd = pd.read_csv(RESULTS_DIR / "climatology" / "weights_day.csv")
    wn = pd.read_csv(RESULTS_DIR / "climatology" / "weights_night.csv")
    day_th = {sector_centre(r.start, r.end): r.weight for r in wd.itertuples() if r.weight > 0}
    night_th = {sector_centre(r.start, r.end): r.weight for r in wn.itertuples() if r.weight > 0}
    thetas = sorted(set(day_th) | set(night_th))
    mm = M.grid_morphometrics(geoms, h, grid, thetas=thetas)
    lf_day = sum(w * mm.lambda_f[t] for t, w in day_th.items())
    lf_night = sum(w * mm.lambda_f[t] for t, w in night_th.items())
    z0, zd = mm.z0_zd(min(day_th, key=lambda t: -day_th[t]))
    np.savez_compressed(OUT / "tier0_grid.npz", x0=grid.x0, y0=grid.y0, cell=grid.cell,
                        lambda_p=mm.lambda_p, lambda_f_day=lf_day, lambda_f_night=lf_night,
                        h_mean=mm.h_mean, h_max=mm.h_max, n=mm.n_buildings, z0=z0, zd=zd)

    # sea mask on the grid from WorldCover (class 80 = water)
    wc = rasters.fetch_worldcover(JEDDAH_BBOX)
    wca, wext = rasters.read_window(wc, (JEDDAH_BBOX[0] - 0.1, JEDDAH_BBOX[1], JEDDAH_BBOX[2], JEDDAH_BBOX[3]),
                                    res_deg=1 / 1200, resampling="mode")
    X, Y = grid.centres()
    glon, glat = to_ll.transform(X, Y)
    sea = H.sample(wca, wext, glon.ravel(), glat.ravel()).reshape(X.shape) == 80
    # inland seawater bodies (lagoons) are fine as sources; dry dsm < 0 handles the rest
    land = ~sea
    coast_src = sea & (np.roll(land, 1, 1) | np.roll(land, -1, 1) | np.roll(land, 1, 0) | np.roll(land, -1, 0))
    cost = np.where(sea, 0.0, lf_day) + 0.02
    acc = M.accumulated_cost(cost, coast_src, cell=grid.cell)
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(~sea) * grid.cell
    path_lf = np.where(land & (dist > 0), acc / np.maximum(dist, grid.cell) - 0.02, np.nan)
    np.savez_compressed(OUT / "tier0_access.npz", sea=sea, acc=acc, dist=dist, path_lf=path_lf)

    # ------------------------------------------------------------ Al-Balad anchor
    in_ab = (glon >= AL_BALAD[0]) & (glon <= AL_BALAD[2]) & (glat >= AL_BALAD[1]) & (glat <= AL_BALAD[3])
    built = (mm.lambda_p > 0.05) & land
    anchor = {}
    for name, arr in (("lambda_p", mm.lambda_p), ("lambda_f_day", lf_day), ("lambda_f_night", lf_night),
                      ("h_mean", mm.h_mean)):
        ab = arr[in_ab & built]
        city = arr[built]
        anchor[name] = {"al_balad_median": float(np.median(ab)) if ab.size else None,
                        "city_median": float(np.median(city)),
                        "al_balad_percentile_in_city": float((city < np.median(ab)).mean() * 100) if ab.size else None}
    anchor["al_balad_cells"] = int((in_ab & built).sum())
    (OUT / "al_balad_anchor.json").write_text(json.dumps(anchor, indent=1))
    facts["al_balad_anchor"] = anchor

    # ------------------------------------------------------------ G6 Monte Carlo
    rng = np.random.default_rng(0)
    # per-building error by estimated height class; untagged towers do not exist in the
    # estimate (they fall to class medians), so the 30 m+ classes are left unperturbed
    rmse = H.class_rmse(h, cv["ndsm+class"])
    rmse = np.where(h >= 30, 0.0, np.nan_to_num(rmse, nan=0.0))
    draws = []
    best = max(day_th, key=day_th.get)
    for _ in range(20):
        hp = np.where(imp.h_source.to_numpy() == "osm", h, H.perturb(h, rmse, rng))
        w = M.projected_widths(geoms, best)
        fa = hp * w
        i, j, ok = grid.index(shapely.get_x(cen), shapely.get_y(cen))
        flat = np.where(ok, i * grid.nx + j, 0)
        draws.append(np.bincount(flat[ok], weights=fa[ok], minlength=grid.ny * grid.nx).reshape(grid.ny, grid.nx) / grid.cell ** 2)
    draws = np.array(draws)
    sd = draws.std(axis=0)
    mu = draws.mean(axis=0)
    rel = np.where(mu > 0.05, sd / mu, np.nan)
    facts["g6_lambda_f_rel_sd_median"] = float(np.nanmedian(rel))
    facts["g6_lambda_f_rel_sd_p90"] = float(np.nanpercentile(rel, 90))
    np.savez_compressed(OUT / "g6_lambda_f_uncertainty.npz", rel_sd=rel)

    # ------------------------------------------------------------ figures
    ext_km = [grid.x0 / 1e3, (grid.x0 + grid.nx * grid.cell) / 1e3, grid.y0 / 1e3, (grid.y0 + grid.ny * grid.cell) / 1e3]

    def mapfig(arr, title, label, path, vmax=None, cmap="jvr_seq", lines=None):
        fig, ax = plt.subplots(figsize=(4.6, 7.6))
        a = np.ma.masked_where(sea | ~np.isfinite(arr), arr)
        im = ax.imshow(a, origin="lower", extent=ext_km, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.imshow(np.ma.masked_where(~sea, np.ones_like(arr)), origin="lower", extent=ext_km,
                  cmap=matplotlib.colors.ListedColormap([viz.NEUTRAL]), interpolation="nearest")
        if lines is not None:
            lines(ax)
        ax.set_xlabel("UTM 37N easting (km)")
        ax.set_ylabel("UTM 37N northing (km)")
        ax.grid(False)
        ax.set_title(title)
        cb = fig.colorbar(im, ax=ax, shrink=0.6)
        cb.set_label(label)
        viz.save(fig, path)

    mapfig(mm.lambda_p, "Plan area index, 100 m grid", "$\\lambda_P$", FIG / "tier0_lambda_p.png", vmax=0.7)
    mapfig(lf_day, "Day-weighted frontal area index", "lambda_F (UTCI-weighted onshore sectors)",
           FIG / "tier0_lambda_f_day.png", vmax=0.6)
    mapfig(path_lf, "Breeze accessibility from the coast",
           "mean lambda_F along least-cost path\n(low = breeze arrives easily)", FIG / "tier0_access.png", vmax=0.25)
    mapfig(np.where(mm.lambda_p > 0.02, mm.h_mean, np.nan), "Mean building height", "m",
           FIG / "tier0_height.png", vmax=30)

    (OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(facts, indent=1, default=str))
    for k, t in cv.items():
        print(k)
        print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
