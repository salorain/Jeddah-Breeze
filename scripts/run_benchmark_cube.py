"""Benchmark of the Tier 1 solver: flow around a surface-mounted cube (reviewers R1.4, R2.1).

Reference: Martinuzzi and Tropea (1993), cube of height H in a fully developed channel flow
(channel height 2H, Re_H = 4 x 10^4), the standard bluff-body test case for LES. Measured
upstream separation of the horseshoe vortex X_F/H = 1.04 (from the cube's front face) and
reattachment of the mean recirculation behind the cube X_R/H = 1.61 (from its rear face),
both on the floor along the centre line.

The solver is used exactly as in Tier 1 (free-slip floor with log-law drag, near-wall
mixing length, inlet noise), with a 1/7 power-law inflow over a 2H-deep domain under the
free-slip lid. Two resolutions (H/dx = 10, as for a 20 m building at 2 m, and 20) and both
near-wall closures (wall distance, as published, and the first height-only closure) are run.
The departures from the experiment (free-slip lid instead of a no-slip upper wall,
laminar-plus-noise inflow instead of developed channel turbulence, a rough floor) are stated
with the results. The revision ran the published closure at both resolutions and the first
closure at H/dx = 10 (use --skip with no argument to add the fourth run).

    python scripts/run_benchmark_cube.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.sim import lbm  # noqa: E402

OUT = RESULTS_DIR / "benchmark_cube"
H = 20.0  # cube height (m), the scale of the Tier 1 buildings
EXP = {"X_F_over_H": 1.04, "X_R_over_H": 1.61}


def geometry(dx: float):
    nx, ny, nz = int(15 * H / dx), int(7 * H / dx), int(2 * H / dx)
    solid = np.zeros((nx, ny, nz), bool)
    i0, n = int(4 * H / dx), int(H / dx)
    j0 = (ny - n) // 2
    solid[i0:i0 + n, j0:j0 + n, :n] = True
    return solid, (i0, i0 + n, j0, j0 + n)


def floor_lengths(u0: np.ndarray, box, dx: float) -> dict:
    """X_F and X_R on the floor (first fluid layer) along the centre line, in units of H."""
    i0, i1, j0, j1 = box
    jc = [(j0 + j1) // 2 - 1, (j0 + j1) // 2]
    line = u0[:, jc].mean(axis=1)
    xc = (np.arange(len(line)) + 0.5) * dx
    # behind the cube: first sign change from reversed (<0) to forward (>0) flow
    down = np.arange(i1, len(line))
    rev = down[line[down] < 0]
    if rev.size == 0:
        xr = 0.0
    else:
        k = rev[-1] if np.all(np.diff(rev) == 1) else rev[np.flatnonzero(np.diff(rev) > 1)[0]]
        k = int(k)
        # linear interpolation of the zero crossing between k and k+1
        x0, x1 = xc[k], xc[k + 1]
        u_a, u_b = line[k], line[k + 1]
        xr = (x0 - u_a * (x1 - x0) / (u_b - u_a)) - i1 * dx
    # in front of the cube: most upstream reversed point connected to the face
    up = np.arange(i0 - 1, -1, -1)
    k = None
    for ii in up:
        if line[ii] < 0:
            k = ii
        else:
            break
    if k is None:
        xf = 0.0
    else:
        x0, x1 = xc[k - 1], xc[k]
        u_a, u_b = line[k - 1], line[k]
        xf = i0 * dx - (x0 - u_a * (x1 - x0) / (u_b - u_a))
    return {"X_F_over_H": float(xf / H), "X_R_over_H": float(xr / H)}


def figure() -> None:
    """Fig. S6: floor-level centre-line velocity for both closures and resolutions, with the measured lengths."""
    from jvr import viz
    viz.setup()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    styles = {"dx2_wall_distance": (viz.SERIES[0], "-", "published closure, H/Δ = 10"),
              "dx1_wall_distance": (viz.SERIES[0], "--", "published closure, H/Δ = 20"),
              "dx2_height_only": (viz.SERIES[1], "-", "first closure, H/Δ = 10"),
              "dx1_height_only": (viz.SERIES[1], "--", "first closure, H/Δ = 20")}
    for key, (c, ls, lab) in styles.items():
        f = OUT / f"{key}.npz"
        if not f.exists():
            continue
        dx = 2.0 if key.startswith("dx2") else 1.0
        _, box = geometry(dx)
        i0, i1, j0, j1 = box
        u0 = np.nan_to_num(np.load(f)["u0"])
        line = u0[:, [(j0 + j1) // 2 - 1, (j0 + j1) // 2]].mean(axis=1)
        x = ((np.arange(len(line)) + 0.5) * dx - i0 * dx) / H
        line = np.where((x > 0) & (x < 1), np.nan, line)
        ax.plot(x, line / 0.08, color=c, ls=ls, lw=1.2, label=lab)
    ax.axvspan(0, 1, color=viz.NEUTRAL, zorder=0)
    ax.axhline(0, color=viz.AXIS, lw=0.8)
    for xv in (-EXP["X_F_over_H"], 1 + EXP["X_R_over_H"]):
        ax.axvline(xv, color=viz.INK2, lw=0.9, ls=":")
    ax.annotate("measured X$_F$", (-EXP["X_F_over_H"], 0.02), xytext=(-3, 4), textcoords="offset points",
                ha="right", fontsize=8, color=viz.INK2)
    ax.annotate("measured X$_R$", (1 + EXP["X_R_over_H"], 0.02), xytext=(3, 4), textcoords="offset points",
                fontsize=8, color=viz.INK2)
    ax.set_xlim(-3, 8)
    ax.set_xlabel("x/H (cube from 0 to 1)")
    ax.set_ylabel("u / U(H), first fluid layer")
    ax.set_title("Surface-mounted cube: centre-line floor velocity against Martinuzzi and Tropea (1993)", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=7.5)
    viz.save(fig, RESULTS_DIR / "figures" / "benchmark_cube.png")


def main() -> None:
    if "--figure-only" in sys.argv:
        figure()
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dx", type=float, nargs="+", default=[2.0, 1.0])
    ap.add_argument("--closures", nargs="+", default=["wall_distance", "height_only"])
    ap.add_argument("--skip", nargs="*", default=["dx1_height_only"],
                    help="runs to leave out (the revision did not run the first closure at H/dx = 20)")
    ap.add_argument("--spin", type=float, default=2.0)
    ap.add_argument("--avg", type=float, default=3.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res_file = OUT / "results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    for dx in a.dx:
        solid, box = geometry(dx)
        nz = solid.shape[2]
        z = (np.arange(nz) + 0.5) * dx
        prof = 0.08 * (np.minimum(z, H) / H) ** (1 / 7)  # power law to the cube top, uniform above
        for clo in a.closures:
            key = f"dx{dx:g}_{clo}"
            if key in results or key in a.skip:
                continue
            t0 = time.time()
            r = lbm.run(solid, dx, profile=prof, u_ref=0.08, flow_throughs_spinup=a.spin,
                        flow_throughs_avg=a.avg, z0_floor_m=0.03, wall_distance_mixing=(clo == "wall_distance"))
            u0 = r.u[:, :, 0]
            rec = floor_lengths(np.nan_to_num(u0), box, dx)
            rec.update({"H_over_dx": H / dx, "closure": clo, "seconds": round(time.time() - t0)})
            results[key] = rec
            np.savez_compressed(OUT / f"{key}.npz", u0=u0.astype(np.float32),
                                u_mid=r.u[:, solid.shape[1] // 2, :].astype(np.float32),
                                w_mid=r.w[:, solid.shape[1] // 2, :].astype(np.float32))
            res_file.write_text(json.dumps({"experiment": EXP, **results}, indent=1))
            print(key, rec, flush=True)
    figure()


if __name__ == "__main__":
    main()
