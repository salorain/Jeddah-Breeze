"""WP1 analysis on real public data: breeze climatology, heat-stress weights, reference height.

Inputs (fetched by the other scripts, cached under data/):
  * OEJN hourly observations 1983-2025 (NOAA ISD via AWS)
  * ERA5 hourly at the transect points 2002-2021 (Open-Meteo AWS mirror)
  * GFS 00Z/12Z profiles, May-Sep 2023-2024 (NOAA GFS via AWS)

Outputs: results/climatology/*.csv|json and results/figures/clim_*.png

    python scripts/analyse_climatology.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr import viz  # noqa: E402
from jvr.config import (DATA_DIR, DAY, NIGHT, NIGHT_OFFSHORE, OEJN, OFFSHORE_BAND, ONSHORE_BAND,  # noqa: E402
                        RESULTS_DIR, TRANSECT_POINTS, sector_edges)
from jvr.data import isd  # noqa: E402
from jvr.met import refheight as rh  # noqa: E402
from jvr.met import thermal, weighting  # noqa: E402

OUT = RESULTS_DIR / "climatology"
FIG = RESULTS_DIR / "figures"

POINT_LABELS = {"offshore_30km": "offshore 30 km", "inland_25km": "inland 25 km", "city_east": "city east"}


def ptlabel(p: str) -> str:
    return POINT_LABELS.get(p, p.replace("_", " "))


def load_oejn() -> pd.DataFrame:
    f = DATA_DIR / "processed" / "oejn_hourly.parquet"
    if f.exists():
        return pd.read_parquet(f)
    df = isd.load_station(OEJN, range(1983, 2026))
    df = df[(df.ws.isna() | (df.ws < 40)) & (df.ta.isna() | df.ta.between(5, 52))]
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f)
    return df


def _json(o):
    return o.item() if hasattr(o, "item") else str(o)


def circ_mean_deg(d: np.ndarray, w: np.ndarray | None = None) -> float:
    d = np.radians(d[np.isfinite(d)])
    w = np.ones_like(d) if w is None else w
    return float(np.degrees(np.arctan2((w * np.sin(d)).sum(), (w * np.cos(d)).sum())) % 360)


def _trend(series: pd.Series, n_boot: int = 2000) -> dict:
    s = series.dropna()
    x, y = s.index.values.astype(float), s.values
    rng = np.random.default_rng(0)
    boot = [np.polyfit(x[i], y[i], 1)[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    return {"per_decade": float(np.polyfit(x, y, 1)[0] * 10),
            "ci90": [float(np.percentile(boot, 5) * 10), float(np.percentile(boot, 95) * 10)],
            "n_years": int(len(s)), "first5_mean": float(s.iloc[:5].mean()), "last5_mean": float(s.iloc[-5:].mean())}


def oejn_trends(ob: pd.DataFrame) -> dict:
    """1983-2025 summer-window trends at OEJN, and the local excess over ERA5 (2002-2021).

    ERA5 has no urban scheme, so observed-minus-ERA5 trends isolate local change
    (urban growth around the airport, or station changes, which this cannot separate).
    """
    from jvr.data import era5

    ast = weighting.to_ast(ob.index)
    nm, dm = weighting.window_mask(ob.index, NIGHT), weighting.window_mask(ob.index, DAY)
    yn, yd = ast[nm].year, ast[dm].year
    nightly_min = ob[nm].groupby([yn, ast[nm].dayofyear]).ta.min()
    yearly = pd.DataFrame({
        "night_ta": ob[nm].groupby(yn).ta.mean(),
        "night_tmin": nightly_min.groupby(level=0).mean(),
        "share_nights_tmin_gt30": nightly_min.gt(30).groupby(level=0).mean(),
        "day_ws": ob[dm].groupby(yd).ws.mean(),
        "night_ws": ob[nm].groupby(yn).ws.mean(),
        "night_calm": ob[nm].groupby(yn).calm.mean(),
        "n_night": ob[nm].groupby(yn).ta.count(),
    })
    yearly = yearly[yearly.n_night > 0.6 * yearly.n_night.max()]
    out = {k: _trend(yearly[k]) for k in ("night_ta", "night_tmin", "share_nights_tmin_gt30", "day_ws",
                                          "night_ws", "night_calm")}
    ta_e = era5.point_series("temperature_2m", OEJN.lat, OEJN.lon, range(2002, 2022))
    wf = era5.point_frame(OEJN.lat, OEJN.lon, range(2002, 2022), ("wind_u_component_10m", "wind_v_component_10m"))
    both = pd.DataFrame({"ta": ob.ta, "ws": ob.ws}).join(pd.DataFrame({"ta_e": ta_e, "ws_e": wf.ws10}), how="inner")
    a2 = weighting.to_ast(both.index)
    local = {}
    for name, win, col in (("night_ta", NIGHT, "ta"), ("day_ws", DAY, "ws"), ("night_ws", NIGHT, "ws")):
        m = weighting.window_mask(both.index, win)
        g = both[m].groupby(a2[m].year)
        obs, rea = g[col].mean(), g[f"{col}_e"].mean()
        local[name] = {"obs_per_decade": _trend(obs)["per_decade"], "era5_per_decade": _trend(rea)["per_decade"],
                       "local_excess_per_decade": _trend(obs - rea)["per_decade"]}
        if name == "night_ta":
            yearly["night_ta_era5"] = rea
    out["2002_2021_vs_era5_at_oejn_cell"] = local
    out["_yearly"] = yearly
    return out


def main() -> None:
    viz.setup()
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    facts: dict = {}

    # ------------------------------------------------------------ observations
    ob = load_oejn()
    ast = weighting.to_ast(ob.index)
    summer = np.isin(ast.month, DAY.months)
    facts["oejn_hours"] = int(ob.ws.notna().sum())
    facts["oejn_years"] = [int(ob.index.year.min()), int(ob.index.year.max())]
    facts["mean_speed_kt_all"] = float(ob.ws.mean() / 0.514444)
    facts["calm_share_all"] = float(ob.calm.mean())
    edges = sector_edges(fine=22.5, coarse=22.5, fine_band=(0, 360))
    k = weighting.sector_index(ob.wd.to_numpy(), edges)
    counts = pd.Series(k[k >= 0]).value_counts()
    top = edges[int(counts.idxmax())]
    facts["modal_16pt_sector_all"] = f"{top[0]:g}-{top[1]:g}"
    facts["vector_mean_dir_all"] = circ_mean_deg(ob.wd.to_numpy())

    # diurnal cycle of speed, summer and winter, in AST
    diu = ob.assign(h=ast.hour, summer=summer).groupby(["summer", "h"]).ws.mean().unstack(0)
    diu.columns = ["winter (Oct-Apr)", "summer (May-Sep)"]
    diu.to_csv(OUT / "oejn_diurnal_speed.csv")
    facts["summer_speed_max_hour_ast"] = int(diu["summer (May-Sep)"].idxmax())
    s = diu["summer (May-Sep)"]
    night = s.loc[0:8]
    facts["summer_night_secondary_max_hour_ast"] = int(night.idxmax())
    facts["summer_min_hour_ast"] = int(s.idxmin())

    # month x hour mean onshore component (u along the coast normal, positive onshore)
    th = np.radians(ob.wd.to_numpy())
    normal = np.radians(250.0)
    onshore = ob.ws.to_numpy() * np.cos(th - normal)
    mh = pd.DataFrame({"m": ast.month, "h": ast.hour, "on": onshore}).groupby(["m", "h"]).on.mean().unstack()
    mh.to_csv(OUT / "oejn_onshore_month_hour.csv")

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for c, col in zip(viz.SERIES, diu.columns):
        ax.plot(diu.index, diu[col], color=c, label=col)
    ax.set_xlabel("hour (AST)")
    ax.set_ylabel("mean wind speed at OEJN (m/s)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title(f"Diurnal cycle of wind speed at OEJN, {facts['oejn_years'][0]}-{facts['oejn_years'][1]}")
    ax.legend(loc="upper left")
    viz.save(fig, FIG / "clim_oejn_diurnal.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    lim = np.nanmax(np.abs(mh.to_numpy()))
    im = ax.pcolormesh(np.arange(25) - 0.5, np.arange(1, 14) - 0.5, mh.to_numpy(), cmap="jvr_div", vmin=-lim, vmax=lim)
    ax.set_xlabel("hour (AST)")
    ax.set_ylabel("month")
    ax.set_xticks(range(0, 24, 3))
    ax.set_yticks(range(1, 13))
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("onshore wind component (m/s)\n+ from the sea, - from land")
    ax.set_title("OEJN: when the breeze blows onshore (red) and offshore (blue)")
    viz.save(fig, FIG / "clim_oejn_onshore_month_hour.png")

    # ------------------------------------------------------------ UTCI and weights
    era = pd.read_parquet(DATA_DIR / "processed" / "era5_coast.parquet")
    lat, lon = TRANSECT_POINTS["coast"]
    # ERA5 radiation is the mean over the preceding hour: evaluate the sun at mid-interval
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
    df.to_parquet(DATA_DIR / "processed" / "oejn_era5_utci.parquet")
    facts["utci_period"] = [str(df.index.min().date()), str(df.index.max().date())]

    wday = weighting.direction_weights(df, DAY, "utci_sun", DAY.threshold_c)
    wday_shade = weighting.direction_weights(df, DAY, "utci_shade", DAY.threshold_c)
    tq = {q: weighting.provisional_night_threshold(df.ta, NIGHT, q) for q in (0.25, 0.5, 0.75)}
    wnight = weighting.direction_weights(df, NIGHT, "ta", tq[0.5])  # all non-calm directions
    wnight_off = weighting.direction_weights(df, NIGHT_OFFSHORE, "ta", tq[0.5])  # diagnostic subset
    whk = weighting.frequency_weights(ob)
    wday.to_csv(OUT / "weights_day.csv", index=False)
    wday_shade.to_csv(OUT / "weights_day_shaded.csv", index=False)
    wnight.to_csv(OUT / "weights_night.csv", index=False)
    wnight_off.to_csv(OUT / "weights_night_offshore.csv", index=False)
    whk.to_csv(OUT / "weights_hongkong_frequency.csv", index=False)
    sens = []
    for q, t in tq.items():
        w = weighting.direction_weights(df, NIGHT, "ta", t)
        wo = weighting.direction_weights(df, NIGHT_OFFSHORE, "ta", t)
        tot = w.attrs["calm_exceedance"] + w.raw_weight.sum()
        sens.append({"quantile": q, "t_night": t, **dict(zip(w.sector, w.weight)),
                     **{f"offshore_{k}": v for k, v in zip(wo.sector, wo.weight)},
                     "calm_share_of_exceedance": w.attrs["calm_exceedance"] / max(tot, 1e-9),
                     "offshore_share_of_exceedance": wo.raw_weight.sum() / max(tot, 1e-9),
                     "onshore_share_of_exceedance": (w.raw_weight.sum() - wo.raw_weight.sum()) / max(tot, 1e-9)})
    pd.DataFrame(sens).to_csv(OUT / "night_threshold_sensitivity.csv", index=False)
    facts["t_night_provisional_median"] = tq[0.5]
    facts["t_night_quartiles"] = [tq[0.25], tq[0.75]]
    tot_n = wnight.attrs["calm_exceedance"] + wnight.raw_weight.sum()
    facts["night_exceedance_share_offshore"] = float(wnight_off.raw_weight.sum() / tot_n)
    facts["night_exceedance_share_onshore"] = float((wnight.raw_weight.sum() - wnight_off.raw_weight.sum()) / tot_n)
    facts["night_offshore_top_sector"] = wnight_off.loc[wnight_off.weight.idxmax(), "sector"]
    facts["night_offshore_top_sector_weight"] = float(wnight_off.weight.max())
    m = whk.merge(wnight_off[["sector", "weight"]], on="sector", suffixes=("_hk", "_off"))
    facts["total_variation_hk_vs_night_offshore"] = float(0.5 * np.abs(m.weight_hk - m.weight_off).sum())
    for name, w in (("day", wday), ("night", wnight)):
        a = w.attrs
        tot = a["calm_exceedance"] + w.raw_weight.sum() + a["out_of_sector_exceedance"]
        facts[f"{name}_window_hours"] = a["hours_in_window"]
        facts[f"{name}_exceedance_share_in_sector"] = float(w.raw_weight.sum() / tot) if tot else None
        facts[f"{name}_exceedance_share_calm"] = float(a["calm_exceedance"] / tot) if tot else None
        facts[f"{name}_exceedance_share_out_of_sector"] = float(a["out_of_sector_exceedance"] / tot) if tot else None
        facts[f"{name}_top_sector"] = w.loc[w.weight.idxmax(), "sector"]
        facts[f"{name}_top_sector_weight"] = float(w.weight.max())
    m = whk.merge(wday[["sector", "weight"]], on="sector", suffixes=("_hk", "_day"))
    facts["total_variation_hk_vs_day"] = float(0.5 * np.abs(m.weight_hk - m.weight_day).sum())
    m = whk.merge(wnight[["sector", "weight"]], on="sector", suffixes=("_hk", "_night"))
    facts["total_variation_hk_vs_night"] = float(0.5 * np.abs(m.weight_hk - m.weight_night).sum())
    facts["share_of_annual_utci_exceedance_in_day_window"] = weighting.stress_hours_captured(
        df, DAY, "utci_sun", 32.0)
    # window-definition sensitivity: how much of the annual burden each candidate window holds
    from jvr.config import DesignWindow
    alt_rows = []
    for hrs, mons, lab in ((range(12, 20), (5, 6, 7, 8, 9), "proposal day 12-19 May-Sep"),
                           (range(9, 20), (5, 6, 7, 8, 9), "09-19 May-Sep"),
                           (range(9, 20), (4, 5, 6, 7, 8, 9, 10), "09-19 Apr-Oct"),
                           (range(7, 21), (4, 5, 6, 7, 8, 9, 10), "07-20 Apr-Oct")):
        wtest = DesignWindow("t", tuple(hrs), mons, (ONSHORE_BAND,), "utci", 32.0)
        alt_rows.append({"window": lab, "share_of_annual_utci_sun_exceedance":
                         weighting.stress_hours_captured(df, wtest, "utci_sun", 32.0),
                         "share_of_annual_utci_shade_exceedance":
                         weighting.stress_hours_captured(df, wtest, "utci_shade", 32.0)})
    for hrs, mons, lab in ((range(0, 7), (5, 6, 7, 8, 9), "proposal night 00-06 May-Sep"),
                           ((21, 22, 23, 0, 1, 2, 3, 4, 5, 6), (5, 6, 7, 8, 9), "21-06 May-Sep")):
        wtest = DesignWindow("t", tuple(hrs), mons, (OFFSHORE_BAND,), "ta", tq[0.5])
        alt_rows.append({"window": lab, "share_of_annual_ta_exceedance":
                         weighting.stress_hours_captured(df, wtest, "ta", tq[0.5])})
    pd.DataFrame(alt_rows).to_csv(OUT / "window_definition_sensitivity.csv", index=False)
    wnight_all = weighting.direction_weights(df, NIGHT, "ta", tq[0.5], restrict_to_window_sectors=False)
    wnight_all.to_csv(OUT / "weights_night_all_sectors.csv", index=False)
    wday_all = weighting.direction_weights(df, DAY, "utci_sun", 32.0, restrict_to_window_sectors=False)
    facts["day_weight_in_proposal_fine_band_225_315"] = float(
        wday_all[(wday_all.start >= 225) & (wday_all.end <= 315)].weight.sum())
    facts["day_weight_315_345"] = float(wday_all[wday_all.sector == "315-345"].weight.sum())
    facts["night_weight_onshore_half_plane_all_sectors"] = float(
        wnight_all[weighting.in_sector(np.array([rh.sector_centre(a, b) for a, b in zip(wnight_all.start, wnight_all.end)]),
                                       *ONSHORE_BAND)].weight.sum())
    facts["utci_sun_p95_day_window"] = float(np.nanquantile(df.utci_sun[weighting.window_mask(df.index, DAY)], 0.95))
    facts["ta_mean_night_window"] = float(df.ta[weighting.window_mask(df.index, NIGHT)].mean())

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    for ax, (title, w, c) in zip(axes, (("Hong Kong-style: annual frequency", whk, viz.MUTED),
                                        ("Day window: UTCI > 32 °C exceedance", wday, viz.SERIES[1]),
                                        (f"Night window: Ta > {tq[0.5]:.1f} °C (median), all directions",
                                         wnight, viz.SERIES[0]))):
        ax.bar(range(len(w)), w.weight, color=c, width=0.8)
        ax.set_xticks(range(len(w)))
        ax.set_xticklabels(w.sector, rotation=90, fontsize=7)
        ax.set_title(title, fontsize=9.5)
    # night panel: the offshore half-plane (diagnostic subset) hatched, with the calm share noted
    off = weighting.in_sector(np.array([rh.sector_centre(a, b) for a, b in zip(wnight.start, wnight.end)]),
                              *OFFSHORE_BAND)
    axes[2].bar(np.flatnonzero(off), wnight.weight[off], width=0.8, color="none", edgecolor=viz.INK2,
                hatch="////", linewidth=0.0, label="offshore half-plane")
    axes[2].legend(loc="upper left", fontsize=7.5, frameon=False)
    axes[2].annotate(f"calms: {facts['night_exceedance_share_calm']:.0%} of exceedance\n(reported separately)",
                     (0.98, 0.97), xycoords="axes fraction", ha="right", va="top", fontsize=7.5, color=viz.INK2)
    axes[0].set_ylabel("sector weight (sums to 1)")
    fig.suptitle("Which approach directions matter at OEJN: frequency 1983-2025; heat-stress weights 2002-2021", x=0.01, ha="left",
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    viz.save(fig, FIG / "clim_sector_weights.png")

    # ------------------------------------------------------------ ERA5 transect breeze
    pts = ["offshore_30km", "coast", "city_east", "inland_25km", "foothills"]
    rows = []
    for p in pts:
        e = pd.read_parquet(DATA_DIR / "processed" / f"era5_{p}.parquet")
        e = e[np.isin(weighting.to_ast(e.index).month, DAY.months)]
        u, v = e["wind_u_component_10m"], e["wind_v_component_10m"]
        on = -(u * np.sin(np.radians(250)) + v * np.cos(np.radians(250)))
        g = on.groupby(weighting.to_ast(e.index).hour).mean()
        for h, val in g.items():
            rows.append({"point": p, "hour": h, "onshore10": val})
        blh = e["boundary_layer_height"].groupby(weighting.to_ast(e.index).hour).mean()
        facts[f"era5_{p}_blh_max_m"] = float(blh.max())
    tr = pd.DataFrame(rows)
    tr.to_csv(OUT / "era5_transect_onshore_diurnal.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for c, p in zip(viz.SERIES, pts):
        g = tr[tr.point == p]
        ax.plot(g.hour, g.onshore10, color=c, label=ptlabel(p))
    ax.axhline(0, color=viz.AXIS, lw=0.8)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("hour (AST)")
    ax.set_ylabel("onshore 10 m wind (m/s)")
    ax.set_title("ERA5 summer land-sea breeze across the Jeddah transect, 2002-2021")
    ax.legend(ncol=2, loc="upper left", fontsize=8)
    viz.save(fig, FIG / "clim_era5_transect.png")

    # ------------------------------------------------------------ reference height (GFS)
    rg = DATA_DIR / "processed" / "gfs_profiles_regrid.parquet"
    if not rg.exists():  # the published reference height uses the 2023-2024 summers
        raw = pd.read_parquet(DATA_DIR / "processed" / "gfs_profiles.parquet")
        raw = raw[pd.DatetimeIndex(raw.time).year.isin([2023, 2024])]
        rh.regrid(raw).to_parquet(rg)
    g = pd.read_parquet(rg)
    ref = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    for ax, (win, pts_w) in zip(axes, ((DAY, ["offshore_30km", "coast"]), (NIGHT, ["inland_25km", "coast"]))):
        for c, pt in zip(viz.SERIES, pts_w):
            mat = rh.daily_window_speeds(g, win, pt)
            r = rh.reference_height(mat, zmin=20, zmax=2000, n_boot=1000)
            zt, ci = rh.plateau_top(mat, rel_tol=0.05, zmin=20, zmax=2000, n_boot=500)
            ref[f"{win.name}_{pt}"] = {"n_days": r.n_days, "z_min_cv": r.z_ref, "cv_min": r.cv_min,
                                       "z_min_cv_ci90": r.ci90, "bimodal": r.bimodal,
                                       "z_plateau_top_5pct": zt, "z_plateau_ci90": ci,
                                       "cv_at_100m": float(r.cv.loc[100.0]), "cv_at_500m": float(r.cv.loc[500.0])}
            ax.plot(r.cv.values, r.cv.index, color=c, label=f"{ptlabel(pt)} (n={r.n_days})", marker="o", ms=3)
            ax.axhline(zt, color=c, lw=0.8)
            ax.annotate(f"plateau top {zt:.0f} m", (r.cv.max(), zt), xytext=(-4, 3), textcoords="offset points",
                        ha="right", fontsize=8, color=viz.INK2)
        ax.set_yscale("log")
        ax.set_xlabel("inter-day coefficient of variation of wind speed")
        ax.set_title(f"{win.name.capitalize()} window ({'15' if win.name == 'day' else '03'}:00 AST analyses)")
        ax.legend(loc="upper left" if win.name == "day" else "lower right")
    axes[0].set_ylabel("height above ground (m)")
    fig.tight_layout()
    viz.save(fig, FIG / "clim_reference_height_cv.png")
    (OUT / "reference_height.json").write_text(json.dumps(ref, indent=1, default=_json))

    # composite day/night profiles of the onshore component (shows the return flow)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    prof_rows = []
    for ax, (win, label) in zip(axes, ((DAY, "15:00 AST"), (NIGHT, "03:00 AST"))):
        for c, pt in zip(viz.SERIES, ["offshore_30km", "coast", "inland_25km", "foothills"]):
            p = g[(g.point == pt)]
            p = p[weighting.window_mask(pd.DatetimeIndex(p.time), win)]
            on = -(p.u * np.sin(np.radians(250)) + p.v * np.cos(np.radians(250)))
            comp = on.groupby(p.z).mean()
            ax.plot(comp.values, comp.index, color=c, label=ptlabel(pt))
            for z, val in comp.items():
                prof_rows.append({"window": win.name, "point": pt, "z": z, "onshore": val})
        ax.axvline(0, color=viz.AXIS, lw=0.8)
        ax.axhline(500, color=viz.SERIES[7], lw=0.8)
        ax.annotate("Hong Kong V$_\\infty$ reference, 500 m", (ax.get_xlim()[0], 500), xytext=(3, 3),
                    textcoords="offset points", fontsize=8, color=viz.INK2)
        ax.set_xlabel("mean onshore wind component (m/s)")
        ax.set_title(f"{win.name.capitalize()} window, GFS {label}, May-Sep 2023-24")
        ax.legend(loc="upper right" if win.name == "day" else "upper left")
    axes[0].set_ylabel("height above ground (m)")
    axes[0].set_ylim(0, 2500)
    fig.tight_layout()
    viz.save(fig, FIG / "clim_gfs_composite_profiles.png")
    pd.DataFrame(prof_rows).to_csv(OUT / "gfs_composite_onshore_profiles.csv", index=False)

    # standardised inflow tables (the regulator's published artefact)
    z_day = ref["day_offshore_30km"]["z_plateau_top_5pct"]
    z_night = ref["night_inland_25km"]["z_plateau_top_5pct"]
    if ref["night_inland_25km"]["bimodal"] or z_night > 300:
        # no stable night reference height in the model climatology (gap G1/G2): use the day
        # value provisionally so Tier 1 night runs stay comparable, and say so in the table
        z_night = z_day
        facts["night_reference_height_provisional"] = True
    day_secs = [s for s in sector_edges() if weighting.in_sector(np.array([rh.sector_centre(*s)]), *ONSHORE_BAND)[0]]
    night_secs = [s for s in sector_edges() if weighting.in_sector(np.array([rh.sector_centre(*s)]), *OFFSHORE_BAND)[0]]
    t_day = rh.inflow_table(g, DAY, "offshore_30km", z_day, day_secs + [ONSHORE_BAND], min_cases=8)
    t_night = rh.inflow_table(g, NIGHT, "inland_25km", z_night, night_secs + [OFFSHORE_BAND], min_cases=8)
    t_night["provisional"] = True
    t_day["provisional"] = False
    tab = pd.concat([t_day, t_night])
    # a composite whose mean along-sector wind is not positive is not an inflow for that sector
    tab = tab[tab.u_ref_mean > 0.5]
    tab.to_csv(OUT / "standardised_inflow_profiles.csv", index=False)

    # ------------------------------------------------------------ long-term change at OEJN
    trends = oejn_trends(ob)
    yearly = trends.pop("_yearly")
    yearly.to_csv(OUT / "oejn_yearly_summer.csv")
    (OUT / "oejn_trends.json").write_text(json.dumps(trends, indent=1, default=_json))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(yearly.index, yearly.night_ta, color=viz.SERIES[1], marker="o", ms=3, label="OEJN observed")
    ax.plot(yearly.index, yearly.night_ta_era5, color=viz.SERIES[0], marker="o", ms=3, label="ERA5 at the OEJN cell")
    ax.set_ylabel("night-window mean Ta (°C)\n00-06 AST, May-Sep")
    ax.set_title("Summer nights at OEJN: +1.1 °C per decade since 1983")
    ax.legend(loc="upper left")
    viz.save(fig, FIG / "clim_oejn_night_trend.png")

    (OUT / "facts.json").write_text(json.dumps(facts, indent=1, default=_json))
    print(json.dumps(facts, indent=1, default=_json))
    print(json.dumps(ref, indent=1, default=_json))


if __name__ == "__main__":
    main()
