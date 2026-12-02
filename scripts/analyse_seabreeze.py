"""Turn the four mesoscale runs into the proposal-section-02 evidence table and figures.

    python scripts/analyse_seabreeze.py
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

RUNS = ["desert", "city_full", "city_drag_only", "city_heat_only"]
LABEL = {"desert": "bare desert (counterfactual)", "city_full": "city: roughness + heat",
         "city_drag_only": "city: roughness only", "city_heat_only": "city: heat only"}
OUT = RESULTS_DIR / "seabreeze"
FIG = RESULTS_DIR / "figures"


def speed(r, h):
    return np.hypot(r[f"u{h}"], r[f"v{h}"])


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt

    R = {k: np.load(OUT / f"{k}.npz") for k in RUNS}
    probes = R["desert"]["probes_km"]
    t = R["desert"]["t_h"] % 24
    windows = {"day": (t >= 12) & (t < 20), "night": t < 7}
    rows = []
    for w, m in windows.items():
        base2 = speed(R["desert"], 2)[m].mean(0)
        for k in RUNS:
            s2 = speed(R[k], 2)[m].mean(0)
            s500 = speed(R[k], 500)[m].mean(0)
            d500 = speed(R["desert"], 500)[m].mean(0)
            for i, p in enumerate(probes):
                rows.append({"window": w, "run": k, "x_km": float(p), "speed2": s2[i], "speed500": s500[i],
                             "vr_hongkong": s2[i] / s500[i], "jvr": s2[i] / base2[i],
                             "v500_change_vs_desert": s500[i] / d500[i] - 1,
                             "theta_sfc": float(R[k]["theta_sfc"][m].mean(0)[i])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)

    city = df[(df.x_km >= 2) & (df.x_km <= 18)]
    facts = {}
    for w in windows:
        d = df[(df.window == w) & (df.run == "desert")]
        facts[f"{w}_desert_vr_hk_range"] = [float(d[d.x_km > 0].vr_hongkong.min()), float(d[d.x_km > 0].vr_hongkong.max())]
        for k in RUNS[1:]:
            c = city[(city.window == w) & (city.run == k)]
            facts[f"{w}_{k}_v500_change_city_mean"] = float(c.v500_change_vs_desert.mean())
            facts[f"{w}_{k}_jvr_city_mean"] = float(c.jvr.mean())
            dd = city[(city.window == w) & (city.run == "desert")].set_index("x_km")
            cc = c.set_index("x_km")
            # what a Hong Kong-style before/after comparison would report as the city's effect
            facts[f"{w}_{k}_hk_vr_ratio_city_mean"] = float((cc.vr_hongkong / dd.vr_hongkong).mean())
        cd = df[(df.window == w) & (df.run == "desert")].set_index("x_km")
        ch = df[(df.window == w) & (df.run == "city_heat_only")].set_index("x_km")
        facts[f"{w}_heat_only_surface_speed_change_city"] = float((ch.speed2 / cd.speed2 - 1).loc[2:18].mean())
        cf = df[(df.window == w) & (df.run == "city_full")].set_index("x_km")
        facts[f"{w}_uhi_theta_sfc_city_K"] = float((cf.theta_sfc - cd.theta_sfc).loc[2:18].mean())
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))

    # Figure 1: Hong Kong VR vs JVR along the transect (day window)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    d = df[df.window == "day"]
    for c, k in zip(viz.SERIES, RUNS[:2]):
        g = d[d.run == k]
        axes[0].plot(g.x_km, g.vr_hongkong, color=c, marker="o", ms=4, label=LABEL[k])
        axes[1].plot(g.x_km, g.jvr, color=c, marker="o", ms=4, label=LABEL[k])
    for ax in axes:
        ax.axvspan(0, 20, color=viz.NEUTRAL, zorder=0)
        ax.axvline(0, color=viz.AXIS, lw=0.8)
        ax.set_xlabel("distance inland (km); shaded = city")
    axes[0].set_ylabel("V(2 m) / V(500 m)")
    axes[0].set_title("Hong Kong VR, day window")
    axes[1].set_ylabel("V(2 m) / V_desert(2 m)")
    axes[1].set_title("JVR (counterfactual ratio), day window")
    axes[0].legend(loc="lower left")
    axes[0].annotate("varies 1.3 -> 0.7 with no\nbuildings at all (fetch, and\n500 m sits inside the breeze)",
                     xy=(25, float(d[(d.run == "desert") & (d.x_km == 25)].vr_hongkong.iloc[0])),
                     xytext=(18, 1.45), fontsize=8, color=viz.INK2,
                     arrowprops=dict(arrowstyle="-", color=viz.MUTED, lw=0.8))
    fig.tight_layout()
    viz.save(fig, FIG / "seabreeze_vr_vs_jvr.png")

    # Figure 2: how V_inf (500 m) moves when only the city changes
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, w in zip(axes, ("day", "night")):
        g = df[df.window == w]
        for c, k in zip(viz.SERIES, RUNS):
            gg = g[g.run == k]
            ax.plot(gg.x_km, gg.speed500, color=c, marker="o", ms=3, label=LABEL[k])
        ax.axvspan(0, 20, color=viz.NEUTRAL, zorder=0)
        ax.set_xlabel("distance inland (km); shaded = city")
        ax.set_title(f"500 m wind speed, {w} window")
    axes[0].set_ylabel("V$_\\infty$ at 500 m (m s$^{-1}$)")
    axes[1].legend(loc="lower left", fontsize=7.5)
    fig.tight_layout()
    viz.save(fig, FIG / "seabreeze_vinf_feedback.png")

    # Figure 3: cross-sections at 15:00 AST, desert vs city
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    for ax, k in zip(axes, ("desert", "city_full")):
        r = R[k]
        if "snap15_u" not in r:
            continue
        x, zj, u, th = r["snap15_x_km"], r["snap15_zj"], r["snap15_u"], r["snap15_th"]
        lim = 8
        im = ax.pcolormesh(x, zj, u.T, cmap="jvr_div", vmin=-lim, vmax=lim, shading="auto")
        ax.contour(x, zj, th.T, levels=[1, 2, 3, 4, 5], colors=[viz.INK2], linewidths=0.5)
        ax.axhline(500, color=viz.SERIES[7], lw=0.8)
        ax.set_xlim(-60, 80)
        ax.set_ylim(0, 2500)
        ax.set_ylabel("height (m)")
        ax.grid(False)
        ax.set_title(f"{LABEL[k]}, 15:00 AST")
        if k == "city_full":
            ax.plot([0, 20], [30, 30], color=viz.SERIES[1], lw=4, solid_capstyle="butt")
    axes[1].set_xlabel("distance from the coast (km), sea < 0 < land")
    fig.colorbar(im, ax=axes, shrink=0.8).set_label("cross-shore wind u (m/s), + onshore\nlines: potential temperature anomaly (K)")
    viz.save(fig, FIG / "seabreeze_cross_sections.png")


if __name__ == "__main__":
    main()
