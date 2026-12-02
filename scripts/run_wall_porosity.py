"""Fine-grid Tier 1 test of villa boundary-wall designs (solutions doc, measure B1).

One residential street between two walled villa plots, resolved at 0.5 m so that
screen openings span two or more cells. Variants keep the villas identical and
change only the 4 m boundary wall:

  solid          4 m masonry (the common case)
  slats50        4 m screen, 50% free area, 1 m slats / 1 m openings
  base18_screen  1.8 m solid base + 2.2 m screen with 50% free area above
  low12          1.2 m solid wall only (privacy from planting/landscape instead)
  rail80         4 m railing with 80% free area (0.5 m bars, 2 m openings)
  none           no boundary wall

JVR is measured over the street and the front setbacks at 2 m, against a
bare-desert reference with the same inflow.

    python scripts/run_wall_porosity.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.metric import jvr as J  # noqa: E402
from jvr.sim import lbm  # noqa: E402
from jvr.sim.layouts import Box, Layout, rasterize  # noqa: E402

DX = 0.5
LX, LY, LZ = 112.0, 32.0, 32.0
FETCH, PLOT, STREET = 15.0, 30.0, 12.0
VILLA = (16.0, 18.0, 10.0)
WALL_H, WALL_T = 4.0, 0.5


def wall_boxes(x0, y0, x1, y1, kind):
    """Perimeter wall of a plot; screens are vertical slats along each side."""
    if kind == "none":
        return []
    sides = [("h", x0, y0, x1, y0 + WALL_T), ("h", x0, y1 - WALL_T, x1, y1),
             ("v", x0, y0, x0 + WALL_T, y1), ("v", x1 - WALL_T, y0, x1, y1)]
    out = []
    for orient, a, b, c, d in sides:
        if kind == "solid":
            out.append(Box(a, b, c, d, WALL_H))
            continue
        if kind == "low12":
            out.append(Box(a, b, c, d, 1.2))
            continue
        z_base = 1.8 if kind == "base18_screen" else 0.0
        if z_base > 0:
            out.append(Box(a, b, c, d, z_base))
        slat, pitch = (0.5, 2.5) if kind == "rail80" else (1.0, 2.0)  # 80% or 50% free area
        length = (c - a) if orient == "h" else (d - b)
        for s in np.arange(0.0, length, pitch):
            if orient == "h":
                out.append(Box(a + s, b, min(a + s + slat, c), d, WALL_H, z0=z_base))
            else:
                out.append(Box(a, b + s, c, min(b + s + slat, d), WALL_H, z0=z_base))
    return out


def layout(kind: str) -> Layout:
    boxes = []
    for k in range(2):
        x0 = FETCH + k * (PLOT + STREET)
        y0, y1 = 0.0, LY
        vx = x0 + (PLOT - VILLA[0]) / 2
        vy = (LY - VILLA[1]) / 2
        boxes.append(Box(vx, vy, vx + VILLA[0], vy + VILLA[1], VILLA[2]))
        boxes += wall_boxes(x0, y0, x0 + PLOT, y1, kind)
    return Layout(f"villa_wall_{kind}", boxes)


VARIANTS = ("solid", "slats50", "base18_screen", "low12", "rail80", "none")


def main() -> None:
    global VARIANTS
    if len(sys.argv) > 1:
        VARIANTS = tuple(sys.argv[1:])
    nx, ny, nz = int(LX / DX), int(LY / DX), int(LZ / DX)
    hs = np.array([2, 5, 10, 20, 50.0])
    prof = lbm.inflow_from_table(nz, DX, 0.08, LZ - DX / 2, hs, np.log(hs / 0.03) / np.log(50 / 0.03))
    kw = dict(profile=prof, u_ref=0.08, flow_throughs_spinup=1.0, flow_throughs_avg=1.2)
    out = RESULTS_DIR / "tier1"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ref_file = out / "villa_wall_reference.npz"
    if ref_file.exists():
        r0 = np.load(ref_file)
        vref, aref = r0["v2"].astype(float), r0["u2"].astype(float)
    else:
        ref = lbm.run(np.zeros((nx, ny, nz), bool), DX, **kw)
        vref = ref.level(2.0)
        aref = ref.level(2.0, "u")
        np.savez_compressed(ref_file, v2=vref.astype(np.float32), u2=aref.astype(np.float32))
    print(f"reference {time.time() - t0:.0f}s", flush=True)
    # assessment area: the street and the plots' front/back yards (everything open between the villas)
    x = (np.arange(nx) + 0.5) * DX
    area = np.zeros((nx, ny), bool)
    area[(x > FETCH + PLOT - 7) & (x < FETCH + PLOT + STREET + 7)] = True
    json_file = out / "villa_wall_porosity.json"
    rows = [r for r in (json.loads(json_file.read_text()) if json_file.exists() else []) if r["wall"] not in VARIANTS]
    for kind in VARIANTS:
        t0 = time.time()
        lay = layout(kind)
        solid = rasterize(lay, DX, nx, ny, nz)
        res = lbm.run(solid, DX, **kw)
        r = J.jvr_field(res.level(2.0), vref)
        fl = J.jvr_field(res.level(2.0, "u"), aref)
        m = area & np.isfinite(r)
        street = m & (x[:, None] > FETCH + PLOT) & (x[:, None] < FETCH + PLOT + STREET)
        rows.append({"wall": kind, "jvr_area": float(np.mean(r[m])), "jvr_street": float(np.mean(r[street])),
                     "flux_area": float(np.mean(fl[m])), "frac_reversed": float(np.mean(fl[m] < 0)),
                     "wall_free_area": {"solid": 0.0, "slats50": 0.5, "base18_screen": 0.5 * 2.2 / 4.0,
                                        "low12": 1.0, "rail80": 0.8, "none": 1.0}[kind],
                     "wall_height_m": {"low12": 1.2, "none": 0.0}.get(kind, WALL_H)})
        np.savez_compressed(out / f"villa_wall_{kind}.npz", ratio=r.astype(np.float32), solid2=solid[:, :, 4])
        print(f"{kind:14s} JVR area {rows[-1]['jvr_area']:.3f} street {rows[-1]['jvr_street']:.3f} "
              f"through-flow {rows[-1]['flux_area']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        json_file.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
