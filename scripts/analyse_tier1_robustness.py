"""Robustness of the Tier 1 results (reviewers R1.4, R2.1, R2.6, R2.7, R2.8).

1. Near-wall closure: JVR, through-flow ratio R_u and reversed-flow fraction of all sixteen
   archetypes under the published (wall-distance) and the first (height-only) closure.
2. Grid: the same quantities at 1 m for five archetypes with narrow lanes, screen openings
   or the frontage contrast (results/tier1_dx1), against 2 m.
3. Direction coverage: day-window scores from three approach angles (0, 30 and 60 deg),
   with bounds for the day weight that no simulated angle represents.
4. Aggregation: weighted mean of sector ratios (Eq. 3) against the ratio of weighted mean
   speeds and the point-wise ratio of weighted speeds.

Outputs: results/revision/tier1_*.csv and tier1_robustness.json

    python scripts/analyse_tier1_robustness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.met.refheight import sector_centre  # noqa: E402
from jvr.metric import jvr as J  # noqa: E402
from jvr.sim import layouts as L  # noqa: E402

T1 = RESULTS_DIR / "tier1"
V1 = T1 / "v1_heightonly_mixing"
DX1 = RESULTS_DIR / "tier1_dx1"
A60 = RESULTS_DIR / "tier1_60deg"
OUT = RESULTS_DIR / "revision"
AXIS = 300.0


def summary(folder: Path) -> pd.DataFrame:
    parts = [pd.read_csv(f) for f in sorted(folder.glob("summary*.csv"))]
    if not parts:
        return pd.DataFrame()
    s = pd.concat(parts, ignore_index=True)
    return s.drop_duplicates(subset=["layout", "angle"], keep="last")


def ranks(a: pd.Series, b: pd.Series) -> dict:
    ok = a.notna() & b.notna()
    return {"spearman": float(spearmanr(a[ok], b[ok]).statistic), "kendall": float(kendalltau(a[ok], b[ok]).statistic),
            "n": int(ok.sum())}


def closure_table() -> tuple[pd.DataFrame, dict]:
    v2, v1 = summary(T1), summary(V1)
    m = v2.merge(v1, on=["layout", "angle"], suffixes=("_v2", "_v1"))
    m = m[["layout", "family_v2", "angle", "jvr_local_v2", "jvr_local_v1", "jvr_flux_local_v2", "jvr_flux_local_v1",
           "frac_reversed_v2", "frac_reversed_v1"]].rename(columns={"family_v2": "family"})
    m["d_jvr"] = m.jvr_local_v2 - m.jvr_local_v1
    m["d_ru"] = m.jvr_flux_local_v2 - m.jvr_flux_local_v1
    a0 = m[m.angle == 0]
    facts = {"n_layouts_0deg": int(len(a0)),
             "jvr_change_range": [float(a0.d_jvr.min()), float(a0.d_jvr.max())],
             "jvr_change_median": float(a0.d_jvr.median()),
             "ru_change_range": [float(a0.d_ru.min()), float(a0.d_ru.max())],
             "ru_change_median": float(a0.d_ru.median()),
             "rank_jvr": ranks(a0.jvr_local_v2, a0.jvr_local_v1),
             "rank_ru": ranks(a0.jvr_flux_local_v2, a0.jvr_flux_local_v1),
             "sign_of_ru_same_all": bool(((a0.jvr_flux_local_v2 > 0) == (a0.jvr_flux_local_v1 > 0)).all()),
             "layouts_ru_sign_differs": a0.loc[(a0.jvr_flux_local_v2 > 0) != (a0.jvr_flux_local_v1 > 0), "layout"].tolist()}
    return m, facts


def grid_table() -> tuple[pd.DataFrame, dict]:
    g1 = summary(DX1)
    if g1.empty:
        return pd.DataFrame(), {"available": False}
    v2 = summary(T1)
    m = g1.merge(v2, on=["layout", "angle"], suffixes=("_dx1", "_dx2"))
    m = m[["layout", "angle", "jvr_local_dx1", "jvr_local_dx2", "jvr_flux_local_dx1", "jvr_flux_local_dx2",
           "frac_reversed_dx1", "frac_reversed_dx2", "n_points_dx1", "n_points_dx2"]]
    r2 = lambda s: s.round(2)  # noqa: E731  ranks of the values as reported (two decimals; ties share a rank)
    facts = {"available": True, "layouts": m.layout.tolist(),
             "rank_jvr": ranks(m.jvr_local_dx1, m.jvr_local_dx2) if len(m) > 2 else None,
             "rank_ru": ranks(m.jvr_flux_local_dx1, m.jvr_flux_local_dx2) if len(m) > 2 else None,
             "rank_jvr_reported": ranks(r2(m.jvr_local_dx1), r2(m.jvr_local_dx2)) if len(m) > 2 else None,
             "rank_ru_reported": ranks(r2(m.jvr_flux_local_dx1), r2(m.jvr_flux_local_dx2)) if len(m) > 2 else None,
             "ru_sign_same_all": bool(((m.jvr_flux_local_dx1 > 0) == (m.jvr_flux_local_dx2 > 0)).all()),
             "villa_walls": villa_wall_points()}
    return m, facts


def villa_wall_points() -> dict:
    """Porous against solid villa walls, point by point, at each grid spacing (reviewer comment R2.6)."""
    out = {}
    for key, folder, dx in (("dx2", T1, 2.0), ("dx1", DX1, 1.0)):
        fp, fs = folder / "villas_porous_walls_0.npz", folder / "villas_solid_walls_0.npz"
        if not (fp.exists() and fs.exists()):
            continue
        rp, rs = np.load(fp)["ratio"].astype(float), np.load(fs)["ratio"].astype(float)
        _, local = J.test_point_masks(rp.shape, dx, (L.SITE_X0, L.SITE_X0 + L.SITE_LEN))
        ok = local & np.isfinite(rp) & np.isfinite(rs)
        d = rp[ok] - rs[ok]
        out[key] = {"n_points": int(ok.sum()), "jvr_porous": float(rp[ok].mean()), "jvr_solid": float(rs[ok].mean()),
                    "mean_abs_diff": float(np.abs(d).mean()), "max_abs_diff": float(np.abs(d).max()),
                    "share_abs_diff_gt_0.05": float(np.mean(np.abs(d) > 0.05))}
    return out


def sector_frame() -> pd.DataFrame:
    wd = pd.read_csv(RESULTS_DIR / "climatology" / "weights_day.csv")
    wd = wd[wd.weight > 0].copy()
    wd["delta"] = ((wd.apply(lambda r: sector_centre(r.start, r.end), axis=1) - AXIS + 180) % 360) - 180
    a = wd.delta.abs()
    wd["angle2"] = np.where(a <= 15, 0, np.where(a <= 45, 30, np.nan))
    wd["angle3"] = np.where(a <= 15, 0, np.where(a <= 45, 30, np.where(a <= 75, 60, np.nan)))
    return wd


def day_scores() -> tuple[pd.DataFrame, dict]:
    s = pd.concat([summary(T1), summary(A60)], ignore_index=True).drop_duplicates(["layout", "angle"], keep="last")
    wd = sector_frame()
    cov2 = float(wd.loc[wd.angle2.notna(), "weight"].sum())
    cov3 = float(wd.loc[wd.angle3.notna(), "weight"].sum())
    rows = []
    for n in sorted(s.layout.unique()):
        g = s[s.layout == n].set_index("angle")
        if 30.0 not in g.index:
            continue
        rec = {"layout": n}
        for col, lab in (("jvr_local", "jvr"), ("jvr_flux_local", "ru")):
            v = {a: g.loc[a, col] for a in g.index}
            w2 = wd[wd.angle2.notna()]
            rec[f"{lab}_day_2angles"] = float((w2.weight * w2.angle2.map(v)).sum() / w2.weight.sum())
            if 60.0 in g.index:
                w3 = wd[wd.angle3.notna()]
                covered = float((w3.weight * w3.angle3.map(v)).sum())
                rec[f"{lab}_day_3angles"] = covered / w3.weight.sum()
                rest = 1.0 - w3.weight.sum()
                vals = [v[0.0], v[30.0], v[60.0]]
                rec[f"{lab}_day_low"] = covered + rest * min(vals)
                rec[f"{lab}_day_high"] = covered + rest * max(vals)
                rec[f"{lab}_day_rest_as_60"] = covered + rest * v[60.0]
                rec[f"{lab}_60"] = v[60.0]
        rec["frac_reversed_60"] = float(g.loc[60.0, "frac_reversed"]) if 60.0 in g.index else np.nan
        rows.append(rec)
    d = pd.DataFrame(rows)
    facts = {"coverage_2_angles": cov2, "coverage_3_angles": cov3}
    if "jvr_day_3angles" in d:
        facts["rank_2vs3_jvr"] = ranks(d.jvr_day_2angles, d.jvr_day_3angles)
        facts["rank_2vs3_ru"] = ranks(d.ru_day_2angles, d.ru_day_3angles)
        facts["rank_low_vs_high_jvr"] = ranks(d.jvr_day_low, d.jvr_day_high)
        facts["rank_low_vs_high_ru"] = ranks(d.ru_day_low, d.ru_day_high)
        facts["max_bound_width_jvr"] = float((d.jvr_day_high - d.jvr_day_low).max())
        facts["max_bound_width_ru"] = float((d.ru_day_high - d.ru_day_low).max())
    return d, facts


def aggregation() -> tuple[pd.DataFrame, dict]:
    """Eq. 3 (weighted mean of point-mean ratios) against two speed-weighted alternatives."""
    info = json.loads((T1 / "inflow.json").read_text())
    nx, ny, dx = info["nx"], info["ny"], info["dx"]
    _, local = J.test_point_masks((nx, ny), dx, (L.SITE_X0, L.SITE_X0 + L.SITE_LEN))
    wd = sector_frame()
    use60 = (A60 / "reference_60.npz").exists()
    col = "angle3" if use60 else "angle2"
    wa = wd[wd[col].notna()].groupby(col).weight.sum().to_dict()  # weight per simulated angle
    folders = {0.0: T1, 30.0: T1, 60.0: A60}
    rows = []
    for n in ["coastal_wall", "permeable_towers", "aligned_slabs", "coastal_wall_lifted", "permeable_towers_lifted",
              "villas_solid_walls", "villas_porous_walls", "grid", "al_balad_analogue", "neo_balad_aligned"]:
        vb, vr = {}, {}
        ok = local.copy()
        for a in wa:
            fb, fr = folders[a] / f"{n}_{int(a)}.npz", folders[a] / f"reference_{int(a)}.npz"
            if not (fb.exists() and fr.exists()):
                break
            vb[a] = np.load(fb)["v2"].astype(float)
            vr[a] = np.load(fr)["v2"].astype(float)
            ok &= np.isfinite(vb[a]) & np.isfinite(vr[a])
        if len(vb) != len(wa):
            continue
        W = sum(wa.values())
        eq3 = sum(wa[a] * np.mean(vb[a][ok] / vr[a][ok]) for a in wa) / W
        ratio_of_means = sum(wa[a] * vb[a][ok].mean() for a in wa) / sum(wa[a] * vr[a][ok].mean() for a in wa)
        pointwise = np.mean(sum(wa[a] * vb[a][ok] for a in wa) / sum(wa[a] * vr[a][ok] for a in wa))
        per_sector_rom = sum(wa[a] * vb[a][ok].mean() / vr[a][ok].mean() for a in wa) / W
        rows.append({"layout": n, "angles": "+".join(f"{int(a)}" for a in wa), "n_points": int(ok.sum()),
                     "eq3_mean_of_ratios": float(eq3), "ratio_of_weighted_means": float(ratio_of_means),
                     "pointwise_ratio_of_weighted_speeds": float(pointwise),
                     "weighted_sector_ratio_of_point_means": float(per_sector_rom)})
    d = pd.DataFrame(rows)
    facts = {}
    if len(d):
        for c in ("ratio_of_weighted_means", "pointwise_ratio_of_weighted_speeds", "weighted_sector_ratio_of_point_means"):
            diff = d[c] - d.eq3_mean_of_ratios
            facts[c] = {"max_abs_diff": float(diff.abs().max()), "median_diff": float(diff.median()),
                        "rank_vs_eq3": ranks(d[c], d.eq3_mean_of_ratios)}
        # with sector-specific inflow strengths (the published table), a speed-weighted ratio would
        # weight sectors by their wind as well as their heat stress
        t = pd.read_csv(RESULTS_DIR / "climatology" / "standardised_inflow_profiles.csv")
        facts["day_sector_u_ref_range_ms"] = [float(t[t.window == "day"].u_ref_mean.min()),
                                              float(t[t.window == "day"].u_ref_mean.max())]
    return d, facts


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    facts = {}
    c, f = closure_table()
    c.to_csv(OUT / "tier1_closure_sensitivity.csv", index=False)
    facts["closure"] = f
    g, f = grid_table()
    if len(g):
        g.to_csv(OUT / "tier1_grid_sensitivity.csv", index=False)
    facts["grid"] = f
    d, f = day_scores()
    d.to_csv(OUT / "tier1_day_window_scores_3angles.csv", index=False)
    facts["day_window"] = f
    a, f = aggregation()
    a.to_csv(OUT / "tier1_aggregation.csv", index=False)
    facts["aggregation"] = f
    (OUT / "tier1_robustness.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))
    print(c.round(3).to_string(index=False))
    if len(g):
        print(g.round(3).to_string(index=False))
    print(d.round(3).to_string(index=False))
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
