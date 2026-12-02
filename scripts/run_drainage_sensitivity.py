"""Revision sensitivity of the cold-air drainage screening (reviewer R2.5).

The submitted runs use assumed forcing: desert cooling 25 W m-2, urban heat release
45 W m-2, KLAM-type cold-air production 10 m3 m-2 h-1, and no building drag outside the
footprint box (about two-fifths of the built-up area). This script repeats the scenarios
for one-at-a-time changes of each assumption and adds two city-wide bounds on form:

  city_nodrag     the city's heat release without any building drag or porosity
                  (the most that any change of urban form could recover)
  city_dragonly   building drag and porosity with the desert heat budget
                  (the city's effect through form alone)

Parameter sets: base; desert cooling 15 / 35 W m-2; urban heat release 30 / 60 W m-2;
cold-air production 5 / 15 m3 m-2 h-1; building drag filled outside the footprint box.
The cool city always releases one third of the as-built heat (45 -> 15 W m-2 in the base).

    python scripts/run_drainage_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jvr.config import JEDDAH_BBOX, RESULTS_DIR  # noqa: E402
from jvr.sim import drainage as D  # noqa: E402
from run_drainage import BBOX, CITY_LAT, RES, build_terrain, coastal_wall, corridors, with_city  # noqa: E402

OUT = RESULTS_DIR / "drainage_sensitivity"


def fill_drag_outside_box(T: D.Terrain) -> tuple[D.Terrain, dict]:
    """Give built-up cells outside the footprint box the in-box morphology per unit built-up fraction."""
    ny, nx = T.z.shape
    lat_c = BBOX[1] + (np.arange(ny) + 0.5) * RES
    lon_c = BBOX[0] + (np.arange(nx) + 0.5) * RES
    LON, LAT = np.meshgrid(lon_c, lat_c)
    inbox = (LON >= JEDDAH_BBOX[0]) & (LON <= JEDDAH_BBOX[2]) & (LAT >= JEDDAH_BBOX[1]) & (LAT <= JEDDAH_BBOX[3])
    ref = inbox & (T.urban_frac > 0.3) & (T.lambda_f > 0)
    lf_per_f = float(np.median(T.lambda_f[ref] / T.urban_frac[ref]))
    lp_per_f = float(np.median(T.lambda_p[ref] / T.urban_frac[ref]))
    hb = float(np.median(T.h_bldg[ref]))
    miss = ~inbox & (T.urban_frac > 0.05) & ~T.sea & (T.lambda_f == 0)
    lf = np.where(miss, T.urban_frac * lf_per_f, T.lambda_f)
    lp = np.where(miss, np.minimum(T.urban_frac * lp_per_f, 0.9), T.lambda_p)
    h = np.where(miss, hb, T.h_bldg)
    built = (T.urban_frac > 0.05) & ~T.sea
    info = {"filled_cells": int(miss.sum()), "lambda_f_per_built_fraction": lf_per_f,
            "lambda_p_per_built_fraction": lp_per_f, "h_bldg_median_m": hb,
            "built_area_share_without_drag_before": float((T.urban_frac * (built & (T.lambda_f == 0))).sum()
                                                          / (T.urban_frac * built).sum()),
            "built_area_share_without_drag_after": float((T.urban_frac * (built & (lf == 0))).sum()
                                                         / (T.urban_frac * built).sum())}
    return replace(T, lambda_f=lf, lambda_p=lp, h_bldg=h), info


def no_drag(T: D.Terrain) -> D.Terrain:
    z = np.zeros_like(T.z)
    return replace(T, lambda_f=z, lambda_p=z, h_bldg=z)


def drag_only_config(cfg: D.DrainageConfig) -> D.DrainageConfig:
    """Built-up cells cool like desert: urban heat release equal to the desert cooling (sign flipped)."""
    return replace(cfg, urban_w_m2=cfg.cool_desert_w_m2)


def run_set(tag: str, T: D.Terrain, cfg: D.DrainageConfig, transects: dict, hours: float = 10.0) -> list[dict]:
    fields, res = {}, {}

    def run(name, terrain, c):
        m = D.ColdAirModel(terrain, c)
        m.run(hours, transects=transects)
        u, v = m.velocities()
        fields[name] = {"h": m.h.copy(), "speed": np.hypot(u, v), "deficit": m.deficit(),
                        "flux": np.hypot(m.hu, m.hv)}
        res[name] = m.flux_log[-1]

    run("desert", with_city(T, False), cfg)
    run("city", T, cfg)
    run("city_wall60", coastal_wall(T, 60.0), cfg)
    Tc, _ = corridors(T, fields["desert"]["flux"])
    run("city_corridors", Tc, cfg)
    run("city_cool", T, replace(cfg, urban_w_m2=cfg.urban_w_m2 / 3.0))
    run("city_nodrag", no_drag(T), cfg)
    run("city_dragonly", T, drag_only_config(cfg))
    urban = (T.urban_frac > 0.3) & ~T.sea
    rows = []
    for name, f in fields.items():
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.nanmedian(np.where(urban, f["speed"] / np.maximum(fields["desert"]["speed"], 1e-3), np.nan))
        rows.append({"set": tag, "scenario": name, "cool_desert_w_m2": -cfg.cool_desert_w_m2,
                     "urban_w_m2": cfg.urban_w_m2, "production_m_per_h": cfg.volume_production_m_per_h,
                     "flux_to_sea_m3s": res[name]["to_sea"], "flux_mid_city_m3s": res[name]["mid_city_39.24E"],
                     "city_depth_m": float(np.nanmedian(np.where(urban, f["h"], np.nan))),
                     "city_deficit_K": float(np.nanmedian(np.where(urban, f["deficit"], np.nan))),
                     "city_speed_ms": float(np.nanmedian(np.where(urban, f["speed"], np.nan))),
                     "drainage_speed_ratio_median": float(ratio)})
    out = pd.DataFrame(rows)
    city = out.loc[out.scenario == "city", "flux_to_sea_m3s"].iloc[0]
    desert = out.loc[out.scenario == "desert", "flux_to_sea_m3s"].iloc[0]
    out["change_vs_city_pct"] = 100 * (out.flux_to_sea_m3s / city - 1)
    out["change_vs_desert_pct"] = 100 * (out.flux_to_sea_m3s / desert - 1)
    print(out[["set", "scenario", "flux_to_sea_m3s", "change_vs_city_pct", "change_vs_desert_pct"]].round(2)
          .to_string(index=False), flush=True)
    return out.to_dict("records")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    T, meta = build_terrain()
    ny, nx = T.z.shape
    lat_c = BBOX[1] + (np.arange(ny) + 0.5) * RES
    lon_c = BBOX[0] + (np.arange(nx) + 0.5) * RES
    rows_ = slice(int(np.searchsorted(lat_c, CITY_LAT[0])), int(np.searchsorted(lat_c, CITY_LAT[1])))
    rr = np.arange(rows_.start, rows_.stop)
    shore = np.array([np.flatnonzero(~T.sea[r])[0] if (~T.sea[r]).any() else 0 for r in rr])
    transects = {"mid_city_39.24E": (int(np.searchsorted(lon_c, 39.24)), rows_),
                 "to_sea": (np.maximum(shore - 1, 0), rr)}
    base = D.DrainageConfig()
    T_fill, fill_info = fill_drag_outside_box(T)
    sets = {
        "base": (T, base),
        "desert_cooling_15": (T, replace(base, cool_desert_w_m2=-15.0)),
        "desert_cooling_35": (T, replace(base, cool_desert_w_m2=-35.0)),
        "urban_heat_30": (T, replace(base, urban_w_m2=30.0)),
        "urban_heat_60": (T, replace(base, urban_w_m2=60.0)),
        "production_5": (T, replace(base, volume_production_m_per_h=5.0)),
        "production_15": (T, replace(base, volume_production_m_per_h=15.0)),
        "drag_filled_outside_box": (T_fill, base),
    }
    rows = []
    for tag, (terrain, cfg) in sets.items():
        rows += run_set(tag, terrain, cfg, transects)
        pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({**meta, "drag_fill": fill_info}, indent=1))
    print(json.dumps(fill_info, indent=1))


if __name__ == "__main__":
    main()
