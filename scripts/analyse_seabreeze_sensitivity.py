"""Analysis of the revision ensemble of the mesoscale model (reviewers R1.1, R1.3, R2.4, R2.10).

For every city member and its desert counterfactual (city means over the five probes
2-18 km inland, day 12:00-19:59 and night 00:00-06:59 AST):

* change in the wind at 100, 150, 500 and 1000 m (V_infinity is the 500 m value);
* JVR from three near-surface diagnostics: the neutral log law from the lowest layer to 2 m
  (as submitted), the same with Monin-Obukhov stability functions driven by the prescribed
  surface heat flux, and the lowest model layer itself (25 m, no extrapolation);
* the Hong Kong-style before/after ratio VR/VR_desert with three reference choices:
  each run's own local 500 m wind (as submitted), each run's own 500 m wind at the upwind
  boundary probe (30 km offshore by day, 40 km inland at night), and one common reference
  for both runs (which reduces the ratio to the JVR);
* the depth of the onshore layer at 15:00 AST over the first 30 km inland.

    python scripts/analyse_seabreeze_sensitivity.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jvr import viz  # noqa: E402
from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.sim import seabreeze2d as sb  # noqa: E402
from run_seabreeze_sensitivity import OUT, members, pair_of  # noqa: E402

FIG = RESULTS_DIR / "figures"
KAPPA, G = 0.4, 9.81
CITY = (2.0, 18.0)


def psi_m(zeta: np.ndarray) -> np.ndarray:
    """Integrated stability function: Paulson (unstable), Beljaars & Holtslag 1991 (stable)."""
    zeta = np.asarray(zeta, float)
    out = np.zeros_like(zeta)
    u = zeta < 0
    x = (1 - 16 * zeta[u]) ** 0.25
    out[u] = 2 * np.log((1 + x) / 2) + np.log((1 + x * x) / 2) - 2 * np.arctan(x) + np.pi / 2
    s = ~u
    a, b, c, d = 1.0, 2.0 / 3.0, 5.0, 0.35
    zs = zeta[s]
    out[s] = -(a * zs + b * (zs - c / d) * np.exp(-d * zs) + b * c / d)
    return out


def mo_speed(u1: np.ndarray, z1: float, z: float, z0: np.ndarray, wth: np.ndarray, theta: float = 303.0,
             n_iter: int = 40) -> np.ndarray:
    """Speed at z from the speed u1 at z1 with Monin-Obukhov similarity (surface flux wth, K m s-1)."""
    u1 = np.maximum(np.asarray(u1, float), 0.05)
    z0 = np.broadcast_to(z0, u1.shape).astype(float)
    wth = np.broadcast_to(wth, u1.shape).astype(float)
    ust = KAPPA * u1 / np.log(z1 / z0)
    for _ in range(n_iter):
        L = -ust ** 3 * theta / (KAPPA * G * np.where(np.abs(wth) < 1e-6, 1e-6, wth))
        zeta1 = np.clip(z1 / L, -5.0, 10.0)
        zeta0 = np.clip(z0 / L, -5.0, 10.0)
        new = KAPPA * u1 / np.maximum(np.log(z1 / z0) - psi_m(zeta1) + psi_m(zeta0), 0.1)
        ust = 0.5 * ust + 0.5 * new
    L = -ust ** 3 * theta / (KAPPA * G * np.where(np.abs(wth) < 1e-6, 1e-6, wth))
    prof = np.log(z / z0) - psi_m(np.clip(z / L, -5, 10)) + psi_m(np.clip(z0 / L, -5, 10))
    return np.maximum(ust / KAPPA * prof, 0.0)


def surface_flux(cfg: sb.Config, t_h: np.ndarray, is_city: np.ndarray, is_sea: np.ndarray) -> np.ndarray:
    """Prescribed land sensible heat flux (W m-2) at each record time and probe; NaN over the sea."""
    h = t_h % 24.0
    out = np.full((len(t_h), len(is_city)), np.nan)
    for j in range(len(is_city)):
        if is_sea[j]:
            continue
        s = cfg.city if (is_city[j] and cfg.city is not None) else cfg.land
        day = (h >= cfg.sunrise_h) & (h <= cfg.sunset_h)
        out[:, j] = np.where(day, s.h_day_max * np.sin(np.pi * (h - cfg.sunrise_h) / (cfg.sunset_h - cfg.sunrise_h)),
                             s.h_night)
    return out


def load(name: str) -> dict | None:
    f = OUT / f"{name}.npz"
    return dict(np.load(f)) if f.exists() else None


def speeds(r: dict, cfg: sb.Config) -> dict:
    sp = {h: np.hypot(r[f"u{h}"], r[f"v{h}"]) for h in (2, 10, 25, 100, 150, 500, 1000)}
    H = surface_flux(cfg, r["t_h"], r["is_city_probe"], r["is_sea_probe"])
    z0 = r["z0_probe"][None, :]
    land = ~r["is_sea_probe"]
    mo = np.full_like(sp[25], np.nan)
    mo[:, land] = mo_speed(sp[25][:, land], 25.0, 2.0, z0[:, land], H[:, land] / sb.RHO_CP)
    sp["2mo"] = mo
    return sp


def depth_onshore(r: dict) -> float:
    """Mean depth (m) of the onshore layer at 15:00 AST over 0-30 km inland."""
    if "snap15_u" not in r:
        return float("nan")
    x, zj, u = r["snap15_x_km"], r["snap15_zj"], r["snap15_u"]
    d = []
    for i in np.flatnonzero((x > 0) & (x <= 30)):
        neg = np.flatnonzero(u[i] < 0)
        d.append(zj[neg[0]] if neg.size and u[i, 0] > 0 else np.nan)
    return float(np.nanmean(d))


def summarise(city_name: str) -> list[dict]:
    mem = members()
    group, _, ccfg = mem[city_name]
    dname = pair_of(city_name)
    _, _, dcfg = mem[dname]
    rc, rd = load(city_name), load(dname)
    if rc is None or rd is None:
        return []
    sc, sd = speeds(rc, ccfg), speeds(rd, dcfg)
    probes = rc["probes_km"]
    city = (probes >= CITY[0]) & (probes <= CITY[1])
    up = {"day": int(np.argmin(np.abs(probes + 30))), "night": int(np.argmin(np.abs(probes - 40)))}
    t = rc["t_h"] % 24
    rows = []
    for w, m in (("day", (t >= 12) & (t < 20)), ("night", t < 7)):
        mc = {k: v[m].mean(0) for k, v in sc.items()}
        md = {k: v[m].mean(0) for k, v in sd.items()}
        rec = {"member": city_name, "group": group, "desert_member": dname, "window": w}
        for h in (100, 150, 500, 1000):
            rec[f"change_v{h}_pct"] = 100 * float(np.mean(mc[h][city] / md[h][city] - 1))
        for lab, k in (("2m_neutral", 2), ("2m_mo", "2mo"), ("10m_neutral", 10), ("25m_layer", 25)):
            jvr = mc[k][city] / md[k][city]
            rec[f"jvr_{lab}"] = float(np.mean(jvr))
            vr_local = (mc[k][city] / mc[500][city]) / (md[k][city] / md[500][city])
            rec[f"vrratio_local500_{lab}"] = float(np.mean(vr_local))
        k = 2
        j = up[w]
        rec["change_v500_upwind_probe_pct"] = 100 * float(mc[500][j] / md[500][j] - 1)
        rec["vrratio_upwind500_2m_neutral"] = float(np.mean((mc[k][city] / mc[500][j]) / (md[k][city] / md[500][j])))
        rec["vrratio_common_2m_neutral"] = float(np.mean(mc[k][city] / md[k][city]))
        rec["uhi_lowest_layer_K"] = float(np.mean(rc["theta_sfc"][m].mean(0)[city] - rd["theta_sfc"][m].mean(0)[city]))
        rec["desert_vr_2m_500m_range"] = [float((md[2] / md[500])[probes > 0].min()),
                                          float((md[2] / md[500])[probes > 0].max())]
        if w == "day":
            rec["onshore_depth_desert_m"] = depth_onshore(rd)
            rec["onshore_depth_city_m"] = depth_onshore(rc)
        rows.append(rec)
    return rows


SETTING = {
    "base_city": "base (desert -35/350, city +45/400, z0 1 m, vg -3, ug 0, 4.5 K/km)",
    "night_city_+15_city": "urban night flux +15", "night_city_+30_city": "urban night flux +30",
    "night_city_+60_city": "urban night flux +60",
    "night_desert_-20_city": "desert night flux -20", "night_desert_-50_city": "desert night flux -50",
    "contrast_weak_city": "desert -20, urban +15", "contrast_strong_city": "desert -50, urban +60",
    "z0_0.5_city": "urban z0 0.5 m", "z0_2_city": "urban z0 2 m",
    "day_flux_300_city": "day peak 300/350", "day_flux_400_city": "day peak 400/450",
    "day_excess_350_city": "urban day peak 350", "day_excess_450_city": "urban day peak 450",
    "vg_+0_city": "along-shore wind 0", "vg_-6_city": "along-shore wind 6 m/s from N",
    "ug_+2_city": "cross-shore wind +2 (onshore)", "ug_-2_city": "cross-shore wind -2 (offshore)",
    "gamma_3.0_city": "stratification 3.0 K/km", "gamma_6.0_city": "stratification 6.0 K/km",
}


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt

    rows = []
    for name, (_, role, _) in members().items():
        if role == "city":
            rows += summarise(name)
    df = pd.DataFrame(rows)
    df["setting"] = df.member.map(SETTING)
    out_csv = OUT / "summary.csv"
    df.drop(columns=["desert_vr_2m_500m_range"]).to_csv(out_csv, index=False)

    base = df[df.member == "base_city"].set_index("window")
    facts = {"n_members": int(df.member.nunique())}
    for w in ("day", "night"):
        b = base.loc[w]
        facts[f"base_{w}"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                              for k, v in b.items() if k not in ("member", "group", "desert_member", "window")}
        g = df[df.window == w]
        for col in ("change_v500_pct", "change_v100_pct", "change_v150_pct", "jvr_2m_neutral", "jvr_2m_mo",
                    "jvr_25m_layer", "vrratio_local500_2m_neutral", "vrratio_local500_25m_layer"):
            facts[f"range_{w}_{col}"] = [float(g[col].min()), float(g[col].max())]
            facts[f"argmin_{w}_{col}"] = g.loc[g[col].idxmin(), "member"]
            facts[f"argmax_{w}_{col}"] = g.loc[g[col].idxmax(), "member"]
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=str))
    cols = ["member", "window", "change_v500_pct", "change_v150_pct", "jvr_2m_neutral", "jvr_2m_mo", "jvr_25m_layer",
            "vrratio_local500_2m_neutral", "vrratio_upwind500_2m_neutral", "onshore_depth_desert_m"]
    print(df[cols].round(3).to_string(index=False))

    # figure: the level-independent results across the ensemble (Fig. S5)
    order = [m for m in SETTING if m in set(df.member)]
    lab = {m: re.sub(r"-(?=\d)", "−", SETTING[m]).replace("K/km", "K km⁻¹").replace("m/s", "m s⁻¹") for m in order}
    lab["base_city"] = "base (desert −35/350, city +45/400 W m⁻², z₀ 1 m)"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.32 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))[::-1]
    g = df[df.window == "day"].set_index("member").loc[order]
    ax = axes[0]
    ax.axvline(0, color=viz.AXIS, lw=0.8)
    ax.scatter(g.change_v500_pct, y, color=viz.SERIES[0], s=26, zorder=3, label="change in V$_\\infty$ (500 m)")
    ax.scatter(g.change_v150_pct, y, color=viz.SERIES[2], s=26, marker="D", zorder=3, label="change in wind at 150 m")
    ax.set_title("Day window: city mean 2–18 km")
    ax.set_xlabel("change relative to the member’s desert run (%)")
    ax.legend(loc="lower left", fontsize=7.5)
    g = df[df.window == "night"].set_index("member").loc[order]
    factor = 100 * (g.vrratio_local500_25m_layer / g.jvr_25m_layer - 1)
    ax = axes[1]
    ax.axvline(0, color=viz.AXIS, lw=0.8)
    ax.scatter(g.change_v500_pct, y, color=viz.SERIES[0], s=26, zorder=3, label="change in V$_\\infty$ (500 m)")
    ax.scatter(factor, y, color=viz.SERIES[1], s=26, marker="s", zorder=3,
               label="overstatement by the VR comparison,\n(VR/VR$_{desert}$)/JVR − 1")
    ax.set_title("Night window: city mean 2–18 km")
    ax.set_xlabel("change or overstatement (%)")
    ax.legend(loc="lower right", fontsize=7.5)
    for a in axes:
        a.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab[m] for m in order], fontsize=7.5)
    fig.tight_layout()
    viz.save(fig, FIG / "seabreeze_sensitivity.png")


if __name__ == "__main__":
    main()
