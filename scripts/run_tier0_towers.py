"""Tier 0 sensitivity to towers missing from the surface model (reviewer R1.5).

The Copernicus GLO-30 surface model does not contain Jeddah's towers, and only 16 tagged
buildings are 30 m or taller, so untagged towers receive class-median or surface-model
heights well below their real height. Random height noise cannot represent this omission.
This script tests plausible corrections in the areas where towers stand and reports how
they change the Tier 0 screen.

Scenarios (untagged footprints whose current estimate is below 30 m):
  T1  within 1 km of a tagged building >= 30 m, footprint >= 1,000 m2  -> 45 m
      (median of the tagged 30-60 m buildings)
  T2  same footprints                                                 -> 100 m
  T3  within 2 km of a tagged building >= 30 m, footprint >= 600 m2   -> 60 m
  T4  within 1 km of the shoreline, footprint >= 1,000 m2             -> 60 m (coastal tower belt)

No towers are assigned inside the Al-Balad box (historic core, a heritage zone with height
limits). Also recomputes the night-weighted lambda_F for Al-Balad with the revised (all-sector) night weights.

    python scripts/run_tier0_towers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import JEDDAH_BBOX, OVERTURE_RELEASE, RESULTS_DIR, UTM_EPSG  # noqa: E402
from jvr.data import overture, rasters  # noqa: E402
from jvr.met.refheight import sector_centre  # noqa: E402
from jvr.morph import heights as H  # noqa: E402
from jvr.morph import morphometrics as M  # noqa: E402

OUT = RESULTS_DIR / "tier0_towers"
AL_BALAD = (39.180, 21.478, 39.195, 21.492)


def main() -> None:
    import shapely
    from pyproj import Transformer
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr

    OUT.mkdir(parents=True, exist_ok=True)
    b = overture.fetch_buildings(JEDDAH_BBOX, release=OVERTURE_RELEASE)
    geoms = shapely.from_wkb(b["geometry_utm"].to_numpy())
    area = shapely.area(geoms)
    keep = area >= 15.0
    geoms, area = geoms[keep], area[keep]
    cen = shapely.centroid(geoms)
    cx, cy = shapely.get_x(cen), shapely.get_y(cen)
    hb = pd.read_parquet(RESULTS_DIR / "tier0" / "buildings_with_heights.parquet")
    assert len(hb) == len(geoms), "buildings_with_heights.parquet must come from the same release"
    h0 = hb.h.to_numpy()
    tagged = np.isfinite(hb.h_obs.to_numpy())

    bounds = shapely.total_bounds(geoms)
    grid = M.Grid.covering(tuple(bounds), 100.0)
    wd = pd.read_csv(RESULTS_DIR / "climatology" / "weights_day.csv")
    day_th = {sector_centre(r.start, r.end): r.weight for r in wd.itertuples() if r.weight > 0}
    wn_file = RESULTS_DIR / "revision" / "weights_night_all_sectors_median.csv"
    wn = pd.read_csv(wn_file) if wn_file.exists() else pd.read_csv(RESULTS_DIR / "climatology" / "weights_night.csv")
    night_th = {sector_centre(r.start, r.end): r.weight for r in wn.itertuples() if r.weight > 0}
    thetas = sorted(set(day_th) | set(night_th))

    to_ll = Transformer.from_crs(UTM_EPSG, 4326, always_xy=True)
    wc = rasters.fetch_worldcover(JEDDAH_BBOX)
    wca, wext = rasters.read_window(wc, (JEDDAH_BBOX[0] - 0.1, JEDDAH_BBOX[1], JEDDAH_BBOX[2], JEDDAH_BBOX[3]),
                                    res_deg=1 / 1200, resampling="mode")
    X, Y = grid.centres()
    glon, glat = to_ll.transform(X, Y)
    sea = H.sample(wca, wext, glon.ravel(), glat.ravel()).reshape(X.shape) == 80
    land = ~sea
    coast_src = sea & (np.roll(land, 1, 1) | np.roll(land, -1, 1) | np.roll(land, 1, 0) | np.roll(land, -1, 0))
    dist = ndimage.distance_transform_edt(~sea) * grid.cell
    in_ab = (glon >= AL_BALAD[0]) & (glon <= AL_BALAD[2]) & (glat >= AL_BALAD[1]) & (glat <= AL_BALAD[3])

    # distance of every footprint to the nearest tagged building >= 30 m and to the shore
    tall = tagged & (hb.h_obs.to_numpy() >= 30)
    d_tall, _ = cKDTree(np.c_[cx[tall], cy[tall]]).query(np.c_[cx, cy])
    gi, gj, gok = grid.index(cx, cy)
    d_shore = np.where(gok, dist[np.clip(gi, 0, grid.ny - 1), np.clip(gj, 0, grid.nx - 1)], np.inf)
    flon, flat = to_ll.transform(cx, cy)
    in_ab_fp = (flon >= AL_BALAD[0]) & (flon <= AL_BALAD[2]) & (flat >= AL_BALAD[1]) & (flat <= AL_BALAD[3])
    # the historic core is a heritage zone with height limits: no towers are assigned inside it
    cand = ~tagged & (h0 < 30) & ~in_ab_fp
    scenarios = {
        "T0_as_published": np.zeros(len(h0), bool),
        "T1_1km_1000m2_45m": cand & (d_tall <= 1000) & (area >= 1000),
        "T2_1km_1000m2_100m": cand & (d_tall <= 1000) & (area >= 1000),
        "T3_2km_600m2_60m": cand & (d_tall <= 2000) & (area >= 600),
        "T4_coast1km_1000m2_60m": cand & (d_shore <= 1000) & (area >= 1000),
    }
    new_h = {"T0_as_published": None, "T1_1km_1000m2_45m": 45.0, "T2_1km_1000m2_100m": 100.0,
             "T3_2km_600m2_60m": 60.0, "T4_coast1km_1000m2_60m": 60.0}

    base = {}
    rows = []
    for name, sel in scenarios.items():
        h = h0.copy()
        if new_h[name] is not None:
            h[sel] = new_h[name]
        mm = M.grid_morphometrics(geoms, h, grid, thetas=thetas)
        lf_day = sum(w * mm.lambda_f[t] for t, w in day_th.items())
        lf_night = sum(w * mm.lambda_f[t] for t, w in night_th.items())
        z0, zd = mm.z0_zd(max(day_th, key=day_th.get))
        cost = np.where(sea, 0.0, lf_day) + 0.02
        acc = M.accumulated_cost(cost, coast_src, cell=grid.cell)
        path_lf = np.where(land & (dist > 0), acc / np.maximum(dist, grid.cell) - 0.02, np.nan)
        built = (mm.lambda_p > 0.05) & land
        affected = np.zeros(grid.ny * grid.nx, bool)
        if sel.any():
            flat = gi[sel & gok] * grid.nx + gj[sel & gok]
            affected[np.unique(flat)] = True
        affected = affected.reshape(grid.ny, grid.nx)
        rec = {"scenario": name, "footprints_changed": int(sel.sum()), "cells_affected": int(affected.sum()),
               "built_cells": int(built.sum()),
               "median_lf_day_built": float(np.median(lf_day[built])),
               "p90_lf_day_built": float(np.percentile(lf_day[built], 90)),
               "median_z0_built": float(np.median(z0[built])), "p90_z0_built": float(np.percentile(z0[built], 90)),
               "median_access_land_within_3km": float(np.nanmedian(path_lf[land & (dist <= 3000) & built])),
               "median_access_built": float(np.nanmedian(path_lf[built]))}
        for k, arr in (("lambda_p", mm.lambda_p), ("lambda_f_day", lf_day), ("lambda_f_night", lf_night),
                       ("h_mean", mm.h_mean)):
            ab = arr[in_ab & built]
            rec[f"al_balad_{k}_median"] = float(np.median(ab))
            rec[f"al_balad_{k}_pctile"] = float((arr[built] < np.median(ab)).mean() * 100)
        if name == "T0_as_published":
            base = {"lf": lf_day, "acc": path_lf, "built": built}
        else:
            ok = base["built"] & np.isfinite(base["acc"]) & np.isfinite(path_lf)
            rec["spearman_access_vs_published"] = float(spearmanr(base["acc"][ok], path_lf[ok]).statistic)
            terc = np.nanpercentile(base["acc"][ok], [33.3, 66.7])
            c0 = np.digitize(base["acc"][ok], terc)
            c1 = np.digitize(path_lf[ok], np.nanpercentile(path_lf[ok], [33.3, 66.7]))
            rec["share_built_cells_changing_access_tercile"] = float((c0 != c1).mean())
            rec["median_lf_ratio_affected_cells"] = float(np.median(lf_day[affected & built] /
                                                                    np.maximum(base["lf"][affected & built], 1e-6)))
            with np.errstate(invalid="ignore", divide="ignore"):
                ch = 100 * (path_lf[ok] / base["acc"][ok] - 1)
            rec["share_built_cells_access_up_10pct"] = float(np.mean(ch[np.isfinite(ch)] > 10))
            rec["max_lf_day_affected"] = float(lf_day[affected].max()) if affected.any() else None
        rows.append(rec)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    (OUT / "facts.json").write_text(json.dumps({"tagged_tall_buildings": int(tall.sum()),
                                                "night_weights": str(wn_file if wn_file.exists() else "offshore")},
                                               indent=1))


if __name__ == "__main__":
    main()
