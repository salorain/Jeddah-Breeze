"""Revision ensemble for the mesoscale experiment (reviewers R1.3, R2.4, R2.10).

How much do the change in V_infinity (500 m), the JVR and the Hong Kong-style comparison
depend on the prescribed forcing? Each member changes one group of settings. When the
change also affects the surrounding desert (desert fluxes, background wind, stratification),
the member has its own desert counterfactual, so city and desert always share everything
except the urban patch.

Groups:
  night_city    urban nocturnal heat flux +15, +30, +60 W m-2 (base +45)
  night_desert  desert nocturnal flux -20, -50 W m-2 (base -35)
  contrast      weak (desert -20, city +15) and strong (desert -50, city +60) night contrast
  z0            urban roughness length 0.5 and 2 m (base 1 m)
  day_flux      desert daytime peak 300 and 400 W m-2, city peak 50 W m-2 higher (base 350/400)
  day_excess    city daytime peak 350 (no excess) and 450 W m-2 (base 400)
  vg            along-shore background wind 0 and 6 m s-1 from the north (base 3)
  ug            cross-shore background wind +2 (onshore) and -2 m s-1 (offshore) (base 0)
  gamma         background stratification 3.0 and 6.0 K km-1 (base 4.5)

    python scripts/run_seabreeze_sensitivity.py --workers 2
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.sim import seabreeze2d as sb  # noqa: E402
from run_seabreeze import run_one  # noqa: E402

OUT = RESULTS_DIR / "seabreeze_sensitivity"
D, U = sb.DESERT, sb.URBAN_FULL


def members() -> dict[str, tuple[str, str, sb.Config]]:
    """name -> (group, role, config); role is 'desert' or 'city'. Base pair is 'base_*'."""
    m: dict[str, tuple[str, str, sb.Config]] = {
        "base_desert": ("base", "desert", sb.Config(city=None)),
        "base_city": ("base", "city", sb.Config(city=U)),
    }
    for h in (15.0, 30.0, 60.0):
        m[f"night_city_{h:+.0f}_city"] = ("night_city", "city", sb.Config(city=replace(U, h_night=h)))
    for h in (-20.0, -50.0):
        land = replace(D, h_night=h)
        m[f"night_desert_{h:+.0f}_desert"] = ("night_desert", "desert", sb.Config(city=None, land=land))
        m[f"night_desert_{h:+.0f}_city"] = ("night_desert", "city", sb.Config(city=U, land=land))
    for tag, hd, hc in (("weak", -20.0, 15.0), ("strong", -50.0, 60.0)):
        land = replace(D, h_night=hd)
        m[f"contrast_{tag}_desert"] = ("contrast", "desert", sb.Config(city=None, land=land))
        m[f"contrast_{tag}_city"] = ("contrast", "city", sb.Config(city=replace(U, h_night=hc), land=land))
    for z0 in (0.5, 2.0):
        m[f"z0_{z0:g}_city"] = ("z0", "city", sb.Config(city=replace(U, z0=z0)))
    for hd in (300.0, 400.0):
        land = replace(D, h_day_max=hd)
        m[f"day_flux_{hd:.0f}_desert"] = ("day_flux", "desert", sb.Config(city=None, land=land))
        m[f"day_flux_{hd:.0f}_city"] = ("day_flux", "city", sb.Config(city=replace(U, h_day_max=hd + 50.0), land=land))
    for hc in (350.0, 450.0):
        m[f"day_excess_{hc:.0f}_city"] = ("day_excess", "city", sb.Config(city=replace(U, h_day_max=hc)))
    for vg in (0.0, -6.0):
        m[f"vg_{vg:+.0f}_desert"] = ("vg", "desert", sb.Config(city=None, vg=vg))
        m[f"vg_{vg:+.0f}_city"] = ("vg", "city", sb.Config(city=U, vg=vg))
    for ug in (2.0, -2.0):
        m[f"ug_{ug:+.0f}_desert"] = ("ug", "desert", sb.Config(city=None, ug=ug))
        m[f"ug_{ug:+.0f}_city"] = ("ug", "city", sb.Config(city=U, ug=ug))
    for g in (0.003, 0.006):
        # weak stratification makes the convective city run unstable at dt = 10 s: halve the step for the pair
        dt = 5.0 if g < 0.004 else 10.0
        m[f"gamma_{g * 1000:.1f}_desert"] = ("gamma", "desert", sb.Config(city=None, gamma=g, dt=dt))
        m[f"gamma_{g * 1000:.1f}_city"] = ("gamma", "city", sb.Config(city=U, gamma=g, dt=dt))
    return m


def pair_of(name: str) -> str:
    """Desert counterfactual for a city member (its own when the desert changed, else the base)."""
    own = name[:-len("_city")] + "_desert"
    return own if own in members() else "base_desert"


def _job(args):
    name, cfg = args
    if (OUT / f"{name}.npz").exists():
        return name, 0.0, "cached"
    try:
        return name, run_one(name, cfg, OUT), "ok"
    except FloatingPointError as e:  # an unstable member is reported, not hidden
        return name, 0.0, f"failed: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip-groups", nargs="*", default=["contrast", "day_excess"],
                    help="groups bracketed by the single-factor members (default: contrast day_excess)")
    a = ap.parse_args()
    jobs = [(n, c) for n, (g, _, c) in members().items()
            if (not a.only or n in a.only) and g not in a.skip_groups]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, dt, status in ex.map(_job, jobs):
            print(f"{name:28s} {status} {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
