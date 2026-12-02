"""Tier 1 analysis: like-for-like scores, through-flow, day-window weighting, Tier 0 check.

    python scripts/analyse_tier1.py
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
from jvr.met.refheight import sector_centre  # noqa: E402
from jvr.metric import jvr as J  # noqa: E402
from jvr.sim import layouts as L  # noqa: E402

T1 = RESULTS_DIR / "tier1"
T1_60 = RESULTS_DIR / "tier1_60deg"  # third approach angle (revision, reviewer R2.8)
T1_V1 = T1 / "v1_heightonly_mixing"  # first near-wall closure, kept as a sensitivity test (R2.1)
FIG = RESULTS_DIR / "figures"
REFERENCE_AXIS_DEG = 300.0  # site x-axis points along the dominant day sector (300-315)

FAMILIES = {
    "frontage": ["coastal_wall", "permeable_towers", "aligned_slabs", "coastal_wall_lifted",
                 "permeable_towers_lifted"],
    "podium": ["podium_tower", "podium_lift_up"],
    "villas": ["villas_solid_walls", "villas_porous_walls", "villas_none_walls"],
    "grid": ["grid", "grid_corridor", "grid_stepped_up", "grid_stepped_down"],
    "historic": ["al_balad_analogue", "neo_balad_aligned"],
}

# display names used in the manuscript figures (Table 5 uses the long forms)
NAMES = {"coastal_wall": "Coastal wall", "permeable_towers": "Towers with gaps", "aligned_slabs": "Aligned slabs",
         "coastal_wall_lifted": "Wall on pilotis", "permeable_towers_lifted": "Towers on pilotis",
         "podium_tower": "Podium with tower", "podium_lift_up": "Lifted podium",
         "villas_solid_walls": "Villas, solid walls", "villas_porous_walls": "Villas, porous walls",
         "villas_none_walls": "Villas, no walls", "grid": "Block grid", "grid_corridor": "Grid with corridor",
         "grid_stepped_up": "Grid, rising inland", "grid_stepped_down": "Grid, tall frontage",
         "al_balad_analogue": "Al-Balad analogue", "neo_balad_aligned": "Neo-Balad"}
# scatter-label offsets (points, horizontal alignment) where default labels would collide
LABEL_OFFSET = {"villas_solid_walls": ((5, -9), "left"), "villas_porous_walls": ((5, 4), "left"),
                "podium_lift_up": ((-4, 4), "right"), "villas_none_walls": ((5, -8), "left"),
                "aligned_slabs": ((4, 5), "left"), "podium_tower": ((5, -8), "left"),
                "al_balad_analogue": ((-4, 5), "right"), "neo_balad_aligned": ((-4, 5), "right")}


def load(name: str, ang: int):
    f = T1 / f"{name}_{ang}.npz"
    return np.load(f) if f.exists() else None


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt

    s = pd.read_csv(T1 / "summary.csv")
    if (T1 / "summary_solutions.csv").exists():
        s = pd.concat([s, pd.read_csv(T1 / "summary_solutions.csv")], ignore_index=True)
    info = json.loads((T1 / "inflow.json").read_text())
    nx, ny, dx = info["nx"], info["ny"], info["dx"]
    perim, local = J.test_point_masks((nx, ny), dx, (L.SITE_X0, L.SITE_X0 + L.SITE_LEN))

    # ---------------------------------------------------------------- like-for-like
    rows = []
    for fam, names in FAMILIES.items():
        present = [n for n in names if load(n, 0) is not None]
        if not present:
            continue
        common = local.copy()
        for n in present:
            common &= np.isfinite(load(n, 0)["ratio"])
        for n in present:
            d = load(n, 0)
            r, fl = d["ratio"], d["flux"]
            rows.append({"family": fam, "layout": n, "n_common_points": int(common.sum()),
                         "jvr_common": float(np.nanmean(r[common])),
                         "flux_common": float(np.nanmean(fl[common])),
                         "frac_reversed_common": float(np.mean(fl[common] < 0))})
    lf = pd.DataFrame(rows)
    s0 = s[s.angle == 0].merge(lf, on="layout", how="left", suffixes=("", "_c"))
    s0.to_csv(T1 / "tier1_table.csv", index=False)

    # ---------------------------------------------------------------- day-window score (continuous, no pass/fail)
    if (T1_60 / "summary.csv").exists():
        s = pd.concat([s, pd.read_csv(T1_60 / "summary.csv")], ignore_index=True).drop_duplicates(
            ["layout", "angle"], keep="last")
    wd = pd.read_csv(RESULTS_DIR / "climatology" / "weights_day.csv")
    wd = wd[wd.weight > 0].copy()
    wd["delta"] = ((wd.apply(lambda r: sector_centre(r.start, r.end), axis=1) - REFERENCE_AXIS_DEG + 180) % 360) - 180
    a_ = wd.delta.abs()
    win_rows = []
    for n in s.layout.unique():
        g = s[s.layout == n].set_index("angle")
        if 30.0 not in g.index:
            continue
        has60 = 60.0 in g.index
        sim = np.where(a_ <= 15, 0, np.where(a_ <= 45, 30, np.where((a_ <= 75) & has60, 60, np.nan)))
        sec = pd.DataFrame({"sector": wd.sector, "jvr_local": [g.loc[a, "jvr_local"] if a == a else np.nan
                                                               for a in sim]})
        sec_f = pd.DataFrame({"sector": wd.sector, "jvr_local": [g.loc[a, "jvr_flux_local"] if a == a else np.nan
                                                                 for a in sim]})
        res = J.assess(sec, wd, None, None)
        res_f = J.assess(sec_f, wd, None, None)
        win_rows.append({"layout": n, "angles": "0,30,60" if has60 else "0,30", "jvr_day": res["day"]["jvr"],
                         "flux_day": res_f["day"]["jvr"], "weight_covered": res["day"]["weight_covered"]})
    win = pd.DataFrame(win_rows)
    win.to_csv(T1 / "day_window_scores.csv", index=False)

    # ---------------------------------------------------------------- Tier 0 vs Tier 1
    from scipy.stats import spearmanr
    ok = s0.dropna(subset=["lambda_f", "jvr_local"])
    rho_speed = spearmanr(ok.lambda_f, ok.jvr_local).statistic if len(ok) > 3 else np.nan
    rho_flux = spearmanr(ok.lambda_f, ok.jvr_flux_local).statistic if len(ok) > 3 else np.nan
    rho_lp = spearmanr(ok.lambda_p_ground, ok.jvr_local).statistic if len(ok) > 3 else np.nan
    facts = {"n_layouts": int(len(s0)), "jvr_local_range": [float(s0.jvr_local.min()), float(s0.jvr_local.max())],
             "spearman_lambda_f_vs_jvr": float(rho_speed), "spearman_lambda_f_vs_flux": float(rho_flux),
             "spearman_lambda_p_ground_vs_jvr": float(rho_lp)}
    (T1 / "facts.json").write_text(json.dumps(facts, indent=1))
    print(s0[["layout", "jvr_local", "jvr_flux_local", "frac_reversed", "jvr_common", "flux_common",
              "lambda_f", "lambda_p_ground"]].round(3).to_string(index=False))
    print(win.round(3).to_string(index=False))
    print(json.dumps(facts, indent=1))

    # ---------------------------------------------------------------- figures
    order = [n for fam in FAMILIES.values() for n in fam if n in set(s0.layout)]
    d = s0.set_index("layout").loc[order]
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(order) + 1.4))
    y = np.arange(len(order))[::-1]
    ax.axvline(0, color=viz.AXIS, lw=0.8)
    for yy, (_, r) in zip(y, d.iterrows()):
        ax.plot([r.jvr_flux_local, r.jvr_local], [yy, yy], color=viz.GRID, lw=2, zorder=1)
    # first (height-only) near-wall closure as open symbols: the spread is the closure sensitivity
    v1 = pd.concat([pd.read_csv(f) for f in sorted(T1_V1.glob("summary*.csv"))]) if T1_V1.exists() else None
    if v1 is not None:
        v1 = v1[v1.angle == 0].drop_duplicates("layout", keep="last").set_index("layout").reindex(order)
        for yy, (n, r) in zip(y, d.iterrows()):
            if np.isfinite(v1.loc[n, "jvr_local"]):
                ax.plot([v1.loc[n, "jvr_local"], r.jvr_local], [yy, yy], color=viz.SERIES[0], lw=0.8, zorder=2)
                ax.plot([v1.loc[n, "jvr_flux_local"], r.jvr_flux_local], [yy, yy], color=viz.SERIES[1], lw=0.8,
                        zorder=2)
        ax.scatter(v1.jvr_local, y, facecolors="none", edgecolors=viz.SERIES[0], s=30, zorder=3,
                   label="JVR, first closure")
        ax.scatter(v1.jvr_flux_local, y, facecolors="none", edgecolors=viz.SERIES[1], s=30, zorder=3,
                   label="through-flow, first closure")
    ax.scatter(d.jvr_local, y, color=viz.SERIES[0], s=36, zorder=4, label="JVR (speed ratio)")
    ax.scatter(d.jvr_flux_local, y, color=viz.SERIES[1], s=36, zorder=4, label="through-flow ratio (along-wind)")
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(n, n) for n in order])
    ax.set_xlabel("ratio to the bare-desert reference at 2 m (local test-point mean, approach along the site axis)")
    ax.set_title("Tier 1: what each urban form does to pedestrian-level ventilation")
    ax.legend(loc="lower left", fontsize=7.5, ncol=1)
    ax.grid(axis="y", visible=False)
    viz.save(fig, FIG / "tier1_scores.png")

    show = [n for n in ("coastal_wall", "permeable_towers", "coastal_wall_lifted", "villas_solid_walls",
                        "villas_none_walls", "al_balad_analogue", "neo_balad_aligned", "grid_corridor")
            if load(n, 0) is not None]
    cols = 4
    rws = int(np.ceil(len(show) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(3.0 * cols, 1.45 * rws + 0.7), sharex=True, sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    ext = [0, nx * dx, 0, ny * dx]
    for ax, n in zip(axes, show):
        dd = load(n, 0)
        im = ax.imshow(dd["ratio"].T, origin="lower", extent=ext, cmap="jvr_div", vmin=0, vmax=2,
                       interpolation="nearest")
        ax.imshow(np.ma.masked_where(~dd["solid2"].T, np.ones_like(dd["ratio"].T)), origin="lower", extent=ext,
                  cmap=__import__("matplotlib").colors.ListedColormap([viz.INK2]), interpolation="nearest")
        ax.set_xlim(40, 300)
        ax.set_title(NAMES.get(n, n), fontsize=8.5)
        ax.grid(False)
    for ax in axes[len(show):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.7).set_label("JVR at 2 m (wind from the left)")
    viz.save(fig, FIG / "tier1_jvr_maps.png")

    wall_file = T1 / "villa_wall_porosity.json"
    if wall_file.exists():
        wl = pd.DataFrame(json.loads(wall_file.read_text()))
        order_w = [w for w in ("solid", "slats50", "base18_screen", "rail80", "low12", "none") if w in set(wl.wall)]
        labels = {"solid": "4 m solid", "slats50": "4 m screen, 50% open", "base18_screen": "1.8 m solid + screen",
                  "rail80": "4 m railing, 80% open", "low12": "1.2 m solid", "none": "no wall"}
        wl = wl.set_index("wall").loc[order_w]
        fig, ax = plt.subplots(figsize=(6.8, 2.9))
        y = np.arange(len(wl))[::-1]
        ax.barh(y + 0.18, wl.jvr_street, height=0.34, color=viz.SERIES[0], label="JVR in the street")
        ax.barh(y - 0.18, wl.flux_area, height=0.34, color=viz.SERIES[1], label="through-flow, street + yards")
        ax.set_yticks(y)
        ax.set_yticklabels([labels[w] for w in wl.index])
        ax.set_xlabel("ratio to bare-desert reference at 2 m (0.5 m grid)")
        ax.set_title("Villa boundary walls: what lets the street breathe")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", visible=False)
        viz.save(fig, FIG / "tier1_villa_walls.png")

    if len(ok) > 3:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.scatter(ok.lambda_f, ok.jvr_local, color=viz.SERIES[0], s=30)
        for _, r in ok.iterrows():
            off, ha = LABEL_OFFSET.get(r.layout, ((4, 2), "left"))
            ax.annotate(NAMES.get(r.layout, r.layout), (r.lambda_f, r.jvr_local), xytext=off, ha=ha,
                        textcoords="offset points", fontsize=6.5, color=viz.INK2)
        ax.set_xlabel("frontal area index $\\lambda_F$ of the simulated layout")
        ax.set_ylabel("JVR (Tier 1)")
        ax.set_title(f"Does frontal area predict the JVR? Spearman $\\rho$ = {rho_speed:.2f}")
        viz.save(fig, FIG / "tier1_vs_tier0.png")


if __name__ == "__main__":
    main()
