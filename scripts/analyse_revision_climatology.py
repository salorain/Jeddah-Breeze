"""Revision analyses of the observational record (reviewers R1.2, R1.5, R2.3, R2.9, R2.10).

1. Night weights over all non-calm directions (primary), calms reported separately, the
   offshore half-plane kept as a diagnostic subset; at the window median (29.0 C) and at
   the quartile thresholds (27.1 and 31.0 C).
2. Robustness of the OEJN summer-night trends: Mann-Kendall tests (original and
   autocorrelation-corrected), Sen's slope with 90% interval, Pettitt and SNHT change-point
   tests on the station series and on the station-minus-ERA5 difference (1983-2025),
   sub-period trends, a synoptic-hours-only series, and calm-threshold checks.
3. Representativeness of the two GFS summers (2023-2024) used for the reference height:
   ERA5 1983-2025 at the upwind (offshore) point and OEJN observations, summer by summer.

Outputs: results/revision/*.csv|json

    python scripts/analyse_revision_climatology.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jvr.config import (DATA_DIR, DAY, NIGHT, NIGHT_OFFSHORE, OEJN, OFFSHORE_BAND, ONSHORE_BAND,  # noqa: E402
                        RESULTS_DIR, TRANSECT_POINTS)
from jvr.data import era5  # noqa: E402
from jvr.met import refheight as rh  # noqa: E402
from jvr.met import thermal, weighting  # noqa: E402
from analyse_climatology import load_oejn  # noqa: E402

OUT = RESULTS_DIR / "revision"


def _json(o):
    return o.item() if hasattr(o, "item") else str(o)


# ----------------------------------------------------------------------------- 1. night weights

def utci_frame(ob: pd.DataFrame) -> pd.DataFrame:
    """Same OEJN x ERA5 frame (2002-2021) as analyse_climatology.py."""
    f = DATA_DIR / "processed" / "oejn_era5_utci.parquet"
    if f.exists():
        return pd.read_parquet(f)
    era = pd.read_parquet(DATA_DIR / "processed" / "era5_coast.parquet")
    lat, lon = TRANSECT_POINTS["coast"]
    rad = era[["shortwave_radiation", "direct_radiation"]].rename(columns={"shortwave_radiation": "ghi",
                                                                           "direct_radiation": "dirh"})
    df = ob.join(rad, how="inner").dropna(subset=["ta", "td", "ghi"])
    df = df[df.ws.notna()]
    alt, _ = thermal.solar_position(df.index - pd.Timedelta(minutes=30), lat, lon)
    rhum = thermal.rh_from_dewpoint(df.ta, df.td)
    tmrt_sun = df.ta.to_numpy() + thermal.delta_mrt(alt, df.ghi.to_numpy(), df.dirh.to_numpy())
    tmrt_shade = df.ta.to_numpy() + thermal.delta_mrt(alt, df.ghi.to_numpy(), df.dirh.to_numpy(), shaded=True)
    df["utci_sun"] = thermal.utci(df.ta, tmrt_sun, df.ws, rhum)
    df["utci_shade"] = thermal.utci(df.ta, tmrt_shade, df.ws, rhum)
    df["rh"] = rhum
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def tv(a: pd.DataFrame, b: pd.DataFrame) -> float:
    m = a[["sector", "weight"]].merge(b[["sector", "weight"]], on="sector", suffixes=("_a", "_b"))
    return float(0.5 * np.abs(m.weight_a - m.weight_b).sum())


def night_weights(df: pd.DataFrame, ob: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    whk = weighting.frequency_weights(ob)
    wday = weighting.direction_weights(df, DAY, "utci_sun", DAY.threshold_c)
    rows, facts = [], {}
    centres = None
    for q in (0.25, 0.5, 0.75):
        t = weighting.provisional_night_threshold(df.ta, NIGHT, q)
        w_all = weighting.direction_weights(df, NIGHT, "ta", t, restrict_to_window_sectors=False)
        w_off = weighting.direction_weights(df, NIGHT_OFFSHORE, "ta", t)
        if centres is None:
            centres = np.array([rh.sector_centre(a, b) for a, b in zip(w_all.start, w_all.end)])
        # half-plane membership by each hour's direction (as in the manuscript), not by sector centre
        calm = w_all.attrs["calm_exceedance"]
        noncalm = w_all.raw_weight.sum()
        offshore = w_off.raw_weight.sum()
        tot = calm + noncalm
        rec = {"quantile": q, "t_night_C": round(t, 2),
               "share_exceedance_onshore": float((noncalm - offshore) / tot),
               "share_exceedance_offshore": float(offshore / tot),
               "share_exceedance_calm": float(calm / tot),
               "C_offshore_of_noncalm_weight": float(offshore / noncalm),
               "tv_hk_vs_night_all": tv(whk, w_all), "tv_hk_vs_night_offshore": tv(whk, w_off),
               "tv_day_vs_night_all": tv(wday, w_all)}
        for s, wt in zip(w_all.sector, w_all.weight):
            rec[f"all_{s}"] = float(wt)
        for s, wt in zip(w_off.sector, w_off.weight):
            rec[f"offshore_{s}"] = float(wt)
        rows.append(rec)
        if q == 0.5:
            w_all.to_csv(OUT / "weights_night_all_sectors_median.csv", index=False)
            w_off.to_csv(OUT / "weights_night_offshore_subset_median.csv", index=False)
            top = w_all.sort_values("weight", ascending=False).head(4)
            facts["night_all_top_sectors"] = dict(zip(top.sector, top.weight.round(3)))
    tab = pd.DataFrame(rows)
    facts["night_weight_table"] = tab[[c for c in tab.columns if not c.startswith(("all_", "offshore_"))]].to_dict("records")
    return tab, facts


# ----------------------------------------------------------------------------- 2. trend robustness

def sen_slope_ci(y: np.ndarray, x: np.ndarray, alpha: float = 0.10) -> tuple[float, float, float]:
    """Sen's slope with the rank-based (Gilbert 1987) confidence interval."""
    from scipy.stats import norm
    i, j = np.triu_indices(len(x), 1)
    ok = np.isfinite(y[i]) & np.isfinite(y[j])
    s = np.sort((y[j] - y[i])[ok] / (x[j] - x[i])[ok])
    n = np.isfinite(y).sum()
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    c = norm.ppf(1 - alpha / 2) * np.sqrt(var_s)
    m1, m2 = int((len(s) - c) / 2), int((len(s) + c) / 2)
    return float(np.median(s)), float(s[max(m1, 0)]), float(s[min(m2, len(s) - 1)])


def mk_tests(y: pd.Series) -> dict:
    import pymannkendall as mk
    yy = y.dropna()
    x = yy.index.values.astype(float)
    slope, lo, hi = sen_slope_ci(yy.values, x)
    out = {"n_years": int(len(yy)), "sen_per_decade": 10 * slope, "sen_ci90": [10 * lo, 10 * hi],
           "ols_per_decade": float(np.polyfit(x, yy.values, 1)[0] * 10)}
    for name, fn in (("mk", mk.original_test), ("mk_hamed_rao", mk.hamed_rao_modification_test),
                     ("mk_yue_wang", mk.yue_wang_modification_test),
                     ("mk_tfpw", mk.trend_free_pre_whitening_modification_test)):
        r = fn(yy.values)
        out[name] = {"p": float(r.p), "z": float(r.z), "trend": r.trend}
    r1 = np.corrcoef(yy.values[:-1] - np.polyval(np.polyfit(x, yy.values, 1), x[:-1]),
                     yy.values[1:] - np.polyval(np.polyfit(x, yy.values, 1), x[1:]))[0, 1]
    out["lag1_autocorr_detrended"] = float(r1)
    return out


def pettitt(y: pd.Series) -> dict:
    yy = y.dropna()
    v = yy.values
    n = len(v)
    sgn = np.sign(v[:, None] - v[None, :])
    U = np.array([sgn[:k + 1, k + 1:].sum() for k in range(n - 1)])
    k = int(np.argmax(np.abs(U)))
    K = float(np.abs(U[k]))
    p = float(min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))))
    return {"change_after_year": int(yy.index[k]), "K": K, "p": p,
            "mean_before": float(v[:k + 1].mean()), "mean_after": float(v[k + 1:].mean())}


def snht(y: pd.Series, n_mc: int = 5000, seed: int = 0) -> dict:
    """Alexandersson's standard normal homogeneity test, Monte Carlo 95% critical value."""
    yy = y.dropna()
    z = (yy.values - yy.values.mean()) / yy.values.std(ddof=1)
    n = len(z)

    def T(zz):
        k = np.arange(1, n)
        c = np.cumsum(zz)[:-1]
        z1 = c / k
        z2 = (zz.sum() - c) / (n - k)
        return k * z1 ** 2 + (n - k) * z2 ** 2

    t = T(z)
    rng = np.random.default_rng(seed)
    sims = np.array([T((s - s.mean()) / s.std(ddof=1)).max() for s in rng.standard_normal((n_mc, n))])
    return {"T0": float(t.max()), "change_after_year": int(yy.index[int(np.argmax(t))]),
            "crit95": float(np.quantile(sims, 0.95)), "p": float((sims >= t.max()).mean())}


def trend_robustness(ob: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    ast = weighting.to_ast(ob.index)
    nm = weighting.window_mask(ob.index, NIGHT)
    dm = weighting.window_mask(ob.index, DAY)
    yn = ast[nm].year
    obn = ob[nm]
    nightly_min = obn.groupby([yn, ast[nm].dayofyear]).ta.min()
    syn = np.isin(ast[nm].hour, (0, 3, 6))  # 21, 00, 03 UTC: synoptic hours present in every era
    light = (obn.ws <= 1.0) | obn.calm  # calm or below a typical cup-anemometer threshold
    yearly = pd.DataFrame({
        "night_ta": obn.groupby(yn).ta.mean(),
        "night_tmin": nightly_min.groupby(level=0).mean(),
        "night_ta_synoptic_hours": obn[syn].groupby(yn[syn]).ta.mean(),
        "night_ta_noncalm_hours": obn[~obn.calm].groupby(yn[~obn.calm.to_numpy()]).ta.mean(),
        "night_ta_calm_hours": obn[obn.calm].groupby(yn[obn.calm.to_numpy()]).ta.mean(),
        "share_nights_tmin_gt30": nightly_min.gt(30).groupby(level=0).mean(),
        "night_ws": obn.groupby(yn).ws.mean(),
        "night_ws_noncalm": obn[~obn.calm].groupby(yn[~obn.calm.to_numpy()]).ws.mean(),
        "night_calm": obn.groupby(yn).calm.mean(),
        "night_calm_or_le1ms": light.groupby(yn).mean(),
        "night_ws_le_1_5ms": ((obn.ws <= 1.5) | obn.calm).groupby(yn).mean(),
        "day_ws": ob[dm].groupby(ast[dm].year).ws.mean(),
        "n_night": obn.groupby(yn).ta.count(),
        "n_night_hours_reported": obn.groupby(yn).ta.apply(lambda s: s.notna().sum()),
    })
    yearly = yearly[yearly.n_night > 0.6 * yearly.n_night.max()]
    # ERA5 at the OEJN cell, 1983-2025
    ta_e = era5.point_series("temperature_2m", OEJN.lat, OEJN.lon, range(1983, 2026))
    em = weighting.window_mask(ta_e.index, NIGHT)
    yearly["night_ta_era5"] = ta_e[em].groupby(weighting.to_ast(ta_e.index[em]).year).mean()
    yearly["night_ta_minus_era5"] = yearly.night_ta - yearly.night_ta_era5
    # same hours only (station hours that have a valid temperature)
    both = pd.DataFrame({"ta": ob.ta, "ta_e": ta_e}).dropna()
    bm = weighting.window_mask(both.index, NIGHT)
    g = both[bm].groupby(weighting.to_ast(both.index[bm]).year)
    yearly["night_ta_minus_era5_matched"] = g.ta.mean() - g.ta_e.mean()

    out = {}
    for col in ("night_ta", "night_tmin", "night_ta_synoptic_hours", "night_ta_noncalm_hours",
                "share_nights_tmin_gt30", "night_ws", "night_ws_noncalm", "night_calm", "night_calm_or_le1ms",
                "night_ws_le_1_5ms", "day_ws", "night_ta_era5", "night_ta_minus_era5_matched"):
        out[col] = mk_tests(yearly[col])
    out["pettitt_night_ta"] = pettitt(yearly.night_ta)
    out["pettitt_night_ta_minus_era5"] = pettitt(yearly.night_ta_minus_era5_matched)
    out["snht_night_ta_minus_era5"] = snht(yearly.night_ta_minus_era5_matched)
    out["pettitt_night_calm"] = pettitt(yearly.night_calm)
    out["pettitt_night_ws"] = pettitt(yearly.night_ws)
    sub = {}
    for a, b in ((1983, 2001), (2002, 2025), (1983, 2012), (2013, 2025), (2002, 2021)):
        s = yearly.loc[a:b]
        sub[f"{a}-{b}"] = {c: mk_tests(s[c]) | {"mean": float(s[c].mean())}
                           for c in ("night_ta", "night_ta_era5", "night_ta_minus_era5_matched", "night_ws",
                                     "night_calm")}
    out["sub_periods"] = sub
    # trend of the station series after removing a step at the difference-series change point
    cp = out["pettitt_night_ta_minus_era5"]["change_after_year"]
    step = (yearly.night_ta_minus_era5_matched.loc[cp + 1:].mean()
            - yearly.night_ta_minus_era5_matched.loc[:cp].mean())
    adj = yearly.night_ta.copy()
    adj.loc[cp + 1:] -= step
    out["night_ta_step_adjusted"] = {"step_K": float(step), "after_year": cp, **mk_tests(adj)}
    return out, yearly


# ----------------------------------------------------------------------------- 3. representativeness

def era5_summer_stats(point: str, years) -> pd.DataFrame:
    lat, lon = TRANSECT_POINTS[point]
    f = era5.point_frame(lat, lon, years, ("wind_u_component_10m", "wind_v_component_10m",
                                           "wind_u_component_100m", "wind_v_component_100m"))
    ast = weighting.to_ast(f.index)
    day = (ast.hour == 15) & np.isin(ast.month, DAY.months)
    night = (ast.hour == 3) & np.isin(ast.month, NIGHT.months)
    rows = []
    for y in sorted(set(ast.year)):
        for lab, m in (("day_15AST", day), ("night_03AST", night)):
            s = f[m & (ast.year == y)]
            if len(s) < 100:
                continue
            on100 = weighting.in_sector(s.wd100.to_numpy(), *ONSHORE_BAND).mean()
            rows.append({"point": point, "year": y, "window": lab, "n": len(s),
                         "ws10_mean": s.ws10.mean(), "ws100_mean": s.ws100.mean(),
                         "cv10": s.ws10.std(ddof=1) / s.ws10.mean(), "cv100": s.ws100.std(ddof=1) / s.ws100.mean(),
                         "onshore_share_100m": on100})
    return pd.DataFrame(rows)


def oejn_summer_stats(ob: pd.DataFrame) -> pd.DataFrame:
    ast = weighting.to_ast(ob.index)
    dm = weighting.window_mask(ob.index, DAY)
    d = ob[dm]
    y = ast[dm].year
    on = pd.Series(weighting.in_sector(d.wd.to_numpy(), *ONSHORE_BAND) & ~d.calm.to_numpy(), index=d.index)
    daily = d.ws.groupby([y, ast[dm].normalize()]).mean()
    return pd.DataFrame({"day_ws_mean": d.ws.groupby(y).mean(), "day_onshore_share": on.groupby(y).mean(),
                         "day_interday_cv": daily.groupby(level=0).std() / daily.groupby(level=0).mean()})


def representativeness(ob: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    e = pd.concat([era5_summer_stats(p, range(1983, 2026)) for p in ("offshore_30km", "coast", "inland_25km")])
    o = oejn_summer_stats(ob)
    facts = {}
    for (p, w), g in e.groupby(["point", "window"]):
        g = g.set_index("year")
        rec = {}
        for c in ("ws100_mean", "cv100", "cv10", "onshore_share_100m"):
            clim = g[c]
            v = g.loc[[2023, 2024], c].mean() if {2023, 2024} <= set(g.index) else np.nan
            rec[c] = {"2023_24": float(v), "clim_mean": float(clim.mean()), "clim_p10": float(clim.quantile(0.1)),
                      "clim_p90": float(clim.quantile(0.9)),
                      "pctile_2023": float((clim < g.loc[2023, c]).mean() * 100) if 2023 in g.index else None,
                      "pctile_2024": float((clim < g.loc[2024, c]).mean() * 100) if 2024 in g.index else None}
        # vertical structure of day-to-day variability: CV(100 m)/CV(10 m), summer by summer
        ratio = g["cv100"] / g["cv10"]
        rec["cv100_over_cv10"] = {"2023_24": float(ratio.loc[[2023, 2024]].mean()), "clim_mean": float(ratio.mean()),
                                  "clim_p10": float(ratio.quantile(0.1)), "clim_p90": float(ratio.quantile(0.9)),
                                  "pctile_2023": float((ratio < ratio.loc[2023]).mean() * 100),
                                  "pctile_2024": float((ratio < ratio.loc[2024]).mean() * 100)}
        facts[f"{p}_{w}"] = rec
    oo = {}
    for c in o.columns:
        clim = o[c].dropna()
        oo[c] = {"2023_24": float(o.loc[[2023, 2024], c].mean()), "clim_mean": float(clim.mean()),
                 "clim_p10": float(clim.quantile(0.1)), "clim_p90": float(clim.quantile(0.9)),
                 "pctile_2023": float((clim < o.loc[2023, c]).mean() * 100),
                 "pctile_2024": float((clim < o.loc[2024, c]).mean() * 100)}
    facts["oejn_day_window"] = oo
    return facts, e, o


# ----------------------------------------------------------------------------- 4. GFS 2021-2025

def gfs_reference_heights() -> tuple[pd.DataFrame, dict] | None:
    f = DATA_DIR / "processed" / "gfs_profiles.parquet"
    if not f.exists():
        return None
    prof = pd.read_parquet(f)
    rg_file = DATA_DIR / "processed" / "gfs_profiles_regrid_2021_2025.parquet"
    if rg_file.exists():
        g = pd.read_parquet(rg_file)
    else:
        g = rh.regrid(prof)
        g.to_parquet(rg_file)
    g["year"] = pd.DatetimeIndex(g.time).year
    # the published sample (2023-2024) is kept as gfs_profiles_regrid.parquet for analyse_climatology.py
    g[g.year.isin([2023, 2024])].drop(columns="year").to_parquet(DATA_DIR / "processed" / "gfs_profiles_regrid.parquet")
    rows = []
    samples = {"2023-2024 (published)": [2023, 2024], "2021-2025": [2021, 2022, 2023, 2024, 2025]}
    samples |= {str(y): [y] for y in (2021, 2022, 2023, 2024, 2025)}
    cases = [(DAY, "offshore_30km", None), (DAY, "coast", None), (DAY, "al_balad", None), (DAY, "city_east", None),
             (NIGHT, "inland_25km", None), (NIGHT, "coast", None)]
    # sector-conditional day profiles at the upwind point (100 m direction)
    for sec in ((270.0, 285.0), (300.0, 315.0), (315.0, 345.0), (240.0, 270.0)):
        cases.append((DAY, "offshore_30km", sec))
    for lab, yrs in samples.items():
        gg = g[g.year.isin(yrs)].drop(columns="year")
        for win, pt, sec in cases:
            if sec is not None and lab not in ("2023-2024 (published)", "2021-2025"):
                continue
            mat = rh.daily_window_speeds(gg, win, pt, sector=sec)
            if len(mat) < 20:
                continue
            r = rh.reference_height(mat, zmin=20, zmax=2000, n_boot=500)
            zt, ci = rh.plateau_top(mat, rel_tol=0.05, zmin=20, zmax=2000, n_boot=300)
            rows.append({"sample": lab, "window": win.name, "point": pt,
                         "sector_100m": "all" if sec is None else f"{sec[0]:g}-{sec[1]:g}",
                         "n_days": r.n_days, "z_min_cv": r.z_ref, "cv_min": r.cv_min, "bimodal": r.bimodal,
                         "plateau_top_m": zt, "plateau_ci90": f"{ci[0]:g}-{ci[1]:g}",
                         "cv_100m": float(r.cv.loc[100.0]), "cv_500m": float(r.cv.loc[500.0])})
    tab = pd.DataFrame(rows)
    pub = tab[(tab["sample"] == "2023-2024 (published)") & (tab.point == "offshore_30km") &
              (tab.window == "day") & (tab.sector_100m == "all")]
    facts = {"published_sample_reproduced_plateau_top_m": float(pub.plateau_top_m.iloc[0]) if len(pub) else None}
    return tab, facts


def trend_figure(yearly: pd.DataFrame, tr: dict) -> None:
    """Fig. 3 of the revised manuscript: OEJN vs ERA5 (1983-2025) and their difference with the change point."""
    from jvr import viz
    viz.setup()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.9), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    ax.plot(yearly.index, yearly.night_ta, color=viz.SERIES[1], marker="o", ms=3, label="OEJN observed")
    ax.plot(yearly.index, yearly.night_ta_era5, color=viz.SERIES[0], marker="o", ms=3, label="ERA5 at the OEJN cell")
    ax.set_ylabel("night-window mean Ta (°C)\n00:00-06:59 AST, May-Sep")
    s_obs, s_era = tr["night_ta"]["sen_per_decade"], tr["night_ta_era5"]["sen_per_decade"]
    ax.set_title(f"Summer nights at OEJN: +{s_obs:.2f} °C per decade (Sen); ERA5 +{s_era:.2f} °C per decade",
                 fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    d = yearly.night_ta_minus_era5_matched
    ax.plot(d.index, d, color=viz.INK2, marker="o", ms=3, label="OEJN minus ERA5 (same hours)")
    cp = tr["pettitt_night_ta_minus_era5"]
    yb, ya = cp["change_after_year"], cp["change_after_year"] + 1
    ax.hlines(cp["mean_before"], d.index.min(), yb + 0.5, color=viz.SERIES[2], lw=1.6)
    ax.hlines(cp["mean_after"], ya - 0.5, d.index.max(), color=viz.SERIES[2], lw=1.6,
              label=f"means before/after the Pettitt change point ({yb}/{ya})")
    ax.axvline(yb + 0.5, color=viz.SERIES[2], lw=0.8, ls="--")
    ax.axhline(0, color=viz.AXIS, lw=0.8)
    ax.set_ylabel("difference (K)")
    ax.set_xlabel("year")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    viz.save(fig, RESULTS_DIR / "figures" / "clim_oejn_night_trend.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    facts: dict = {}
    ob = load_oejn()
    df = utci_frame(ob)
    tab, f1 = night_weights(df, ob)
    tab.to_csv(OUT / "night_weights_by_threshold.csv", index=False)
    facts["night_weighting"] = f1
    tr, yearly = trend_robustness(ob)
    yearly.to_csv(OUT / "oejn_yearly_summer_extended.csv")
    (OUT / "trend_robustness.json").write_text(json.dumps(tr, indent=1, default=_json))
    trend_figure(yearly, tr)
    f3, e, o = representativeness(ob)
    e.to_csv(OUT / "era5_summer_wind_stats_1983_2025.csv", index=False)
    o.to_csv(OUT / "oejn_day_window_summer_stats.csv")
    facts["representativeness_2023_24"] = f3
    res = gfs_reference_heights()
    if res is not None:
        t4, f4 = res
        t4.to_csv(OUT / "gfs_reference_height_2021_2025.csv", index=False)
        facts["gfs_2021_2025"] = f4
    (OUT / "climatology_facts.json").write_text(json.dumps(facts, indent=1, default=_json))
    print(json.dumps(facts, indent=1, default=_json)[:6000])


if __name__ == "__main__":
    main()
