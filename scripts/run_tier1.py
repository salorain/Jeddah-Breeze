"""Tier 1: built-vs-reference LBM-LES runs for the urban-form archetypes.

For every approach angle a single reference run (bare desert, no buildings)
is shared by all layouts. JVR at 2 m = built / reference, point by point.
The inflow is the day-window standardised profile from the GFS climatology
(log law over the z0 = 0.03 m reference surface below the lowest level).

    python scripts/run_tier1.py                 # full catalogue
    python scripts/run_tier1.py --quick         # coarse smoke test

Revision tests (results go to a separate folder so the published 2 m fields stay intact):

    # targeted grid refinement (1 m) for layouts with narrow lanes and screen openings
    python scripts/run_tier1.py --dx 1 --angles 0 --set all --out-dir tier1_dx1 \
        --only coastal_wall aligned_slabs villas_solid_walls villas_porous_walls al_balad_analogue
    # third approach angle (60 deg off the site axis) for the oblique subset
    python scripts/run_tier1.py --angles 60 --set all --out-dir tier1_60deg --scale-oblique
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import DATA_DIR, DAY, ONSHORE_BAND, RESULTS_DIR, THRESHOLDS  # noqa: E402
from jvr.met import refheight as rh  # noqa: E402
from jvr.metric import jvr as J  # noqa: E402
from jvr.sim import layouts as L  # noqa: E402
from jvr.sim import lbm  # noqa: E402

OBLIQUE_SUBSET = ["coastal_wall", "permeable_towers", "aligned_slabs", "villas_solid_walls",
                  "villas_porous_walls", "grid", "al_balad_analogue"]


def day_inflow(nz: int, dx: float, u_lat: float, z_top: float) -> tuple[np.ndarray, dict]:
    """Day-window inflow from the published standardised table (onshore half-plane, offshore point).

    The table written by analyse_climatology.py is the regulator's artefact, so it is used first;
    it reproduces the GFS composite exactly. The raw GFS profiles and a plain log law are fallbacks.
    """
    table = RESULTS_DIR / "climatology" / "standardised_inflow_profiles.csv"
    band = f"{ONSHORE_BAND[0]:g}-{ONSHORE_BAND[1]:g}"
    if table.exists():
        t = pd.read_csv(table)
        t = t[(t.window == "day") & (t.sector == band)]
        if len(t):
            row = t.iloc[0]
            hs = rh.STANDARD_HEIGHTS
            ratios = np.array([row[f"r_{int(h)}m"] for h in hs])
            src = {"source": "published day-window inflow table (GFS 2023-24 composite, offshore_30km)",
                   "alpha": float(row["alpha"])}
            return lbm.inflow_from_table(nz, dx, u_lat, z_top, hs, ratios), src
    f = DATA_DIR / "processed" / "gfs_profiles_regrid.parquet"
    if f.exists():
        prof = pd.read_parquet(f)
        tab = rh.inflow_table(prof, DAY, "offshore_30km", z_ref=100.0, sectors=[ONSHORE_BAND], min_cases=5)
        row = tab.iloc[0]
        hs = rh.STANDARD_HEIGHTS
        ratios = np.array([row[f"r_{int(h)}m"] for h in hs])
        src = {"source": "GFS 2023-24 day-window composite, offshore_30km", "alpha": float(row["alpha"])}
    else:  # fallback: log law over the reference surface
        hs = rh.STANDARD_HEIGHTS
        ratios = np.log(hs / 0.03) / np.log(100 / 0.03)
        src = {"source": "log law z0=0.03 m (no GFS table found)"}
    prof = lbm.inflow_from_table(nz, dx, u_lat, z_top, hs, ratios)
    return prof, src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dx", type=float, default=2.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--angles", type=float, nargs="+", default=[0.0, 30.0])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--set", choices=["catalogue", "solutions", "all"], default="catalogue")
    ap.add_argument("--out-dir", default="tier1", help="folder under results/ (default: tier1)")
    ap.add_argument("--spin", type=float, default=None, help="spin-up in flow-through times (default 1.2)")
    ap.add_argument("--avg", type=float, default=None, help="averaging in flow-through times (default 1.5)")
    ap.add_argument("--scale-oblique", action="store_true",
                    help="divide spin-up and averaging by cos(angle) so oblique runs flush the domain as often")
    ap.add_argument("--wall-distance-mixing", choices=["on", "off"], default="on",
                    help="off reproduces the first (height-only) near-wall closure")
    a = ap.parse_args()

    dx = 4.0 if a.quick else a.dx
    nx, ny, nz = int(320 / dx), int(L.WIDTH / dx), int(96 / dx)
    spin, avg = (0.4, 0.4) if a.quick else (1.2, 1.5)
    spin = a.spin if a.spin is not None else spin
    avg = a.avg if a.avg is not None else avg
    wdm = a.wall_distance_mixing == "on"
    u_lat = 0.08
    profile, src = day_inflow(nz, dx, u_lat, (nz - 0.5) * dx)
    out_dir = RESULTS_DIR / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inflow.json").write_text(json.dumps({"dx": dx, "nx": nx, "ny": ny, "nz": nz,
                                                     "profile_lattice": profile.tolist(), **src,
                                                     "spin_flow_throughs": spin, "avg_flow_throughs": avg,
                                                     "scale_oblique": a.scale_oblique,
                                                     "wall_distance_mixing": wdm}, indent=1))
    perim, local = J.test_point_masks((nx, ny), dx, (L.SITE_X0, L.SITE_X0 + L.SITE_LEN))
    source = {"catalogue": L.catalogue, "solutions": L.solutions,
              "all": lambda: L.catalogue() + L.solutions()}[a.set]()
    cat = [lay for lay in source if not a.only or lay.name in a.only]
    summary_file = out_dir / ("summary_solutions.csv" if a.set == "solutions" else "summary.csv")
    rows = []
    for ang in a.angles:
        t0 = time.time()
        th = np.radians(ang)
        scale = 1.0 / max(np.cos(th), 0.25) if a.scale_oblique else 1.0
        sp, av = spin * scale, avg * scale
        ref_file = out_dir / f"reference_{int(ang)}.npz"
        if a.set != "catalogue" and ref_file.exists():  # the reference is layout-independent
            r = np.load(ref_file)
            vref, aref = r["v2"].astype(float), r["along2"].astype(float)
        else:
            empty = np.zeros((nx, ny, nz), bool)
            ref = lbm.run(empty, dx, profile=profile, u_ref=u_lat, crosswind_deg=ang,
                          flow_throughs_spinup=sp, flow_throughs_avg=av, wall_distance_mixing=wdm)
            vref = ref.level(2.0)
            aref = ref.level(2.0, "u") * np.cos(th) + ref.level(2.0, "v") * np.sin(th)
            np.savez_compressed(ref_file, v2=vref.astype(np.float32),
                                along2=aref.astype(np.float32), v10=ref.level(10.0).astype(np.float32))
        print(f"reference {ang:+.0f} deg: {time.time() - t0:.0f}s", flush=True)
        for lay in cat:
            if ang != 0.0 and a.set == "catalogue" and lay.name not in OBLIQUE_SUBSET:
                continue
            if ang != 0.0 and a.set == "all" and not a.only and lay.name not in OBLIQUE_SUBSET + [
                    x.name for x in L.solutions()]:
                continue
            t0 = time.time()
            solid = L.rasterize(lay, dx, nx, ny, nz)
            res = lbm.run(solid, dx, profile=profile, u_ref=u_lat, crosswind_deg=ang,
                          flow_throughs_spinup=sp, flow_throughs_avg=av, wall_distance_mixing=wdm)
            v2 = res.level(2.0)
            ratio = J.jvr_field(v2, vref)
            # net along-wind throughflow ratio: negative where the street sits in a recirculation
            along = res.level(2.0, "u") * np.cos(th) + res.level(2.0, "v") * np.sin(th)
            flux = J.jvr_field(along, aref)
            s = J.summarise(ratio, perim, local, sector=f"{ang:+.0f}")
            morph = L.voxel_morphometrics(solid, dx, ang)
            # Hong Kong-style VR for comparison: V_p over the inflow speed at the domain top
            vr_hk = np.nanmean(np.where(local, v2, np.nan)) / profile[-1]
            rows.append({"layout": lay.name, "family": lay.family, "angle": ang, "description": lay.description,
                         "jvr_site": s.jvr_site, "jvr_local": s.jvr_local,
                         "frac_below_floor": s.frac_below_floor, "frac_above_ceiling": s.frac_above_ceiling,
                         "n_points": s.n_points, "vr_hk_local": float(vr_hk),
                         "jvr_flux_local": float(np.nanmean(np.where(local, flux, np.nan))),
                         "frac_reversed": float(np.nanmean(np.where(local & np.isfinite(flux), flux < 0, np.nan))),
                         **morph,
                         "seconds": round(time.time() - t0, 1)})
            np.savez_compressed(out_dir / f"{lay.name}_{int(ang)}.npz", v2=v2.astype(np.float32),
                                ratio=ratio.astype(np.float32), flux=flux.astype(np.float32),
                                along2=along.astype(np.float32),
                                solid2=solid[:, :, 0],
                                height=(solid.sum(axis=2) * dx).astype(np.float32))
            pd.DataFrame(rows).to_csv(summary_file, index=False)
            print(f"{lay.name:24s} {ang:+.0f}  JVR_local={s.jvr_local:.3f} JVR_site={s.jvr_site:.3f} "
                  f"<floor {s.frac_below_floor:.0%}  ({time.time() - t0:.0f}s)", flush=True)
    print("thresholds", THRESHOLDS)


if __name__ == "__main__":
    main()
