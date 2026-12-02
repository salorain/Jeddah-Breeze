"""Reference height and standardised inflow profiles (proposal WP1).

Operational definition (proposal section 03):

    The height at which the climatology shows minimum inter-day coefficient
    of variation in wind speed within each design window, sampled at the
    upwind boundary of the microscale domain.

``cv_profile`` computes CV(z) across days, ``reference_height`` finds its
minimum with a day-bootstrap for uncertainty and a bimodality flag, and
``inflow_table`` turns composite profiles into the regulator's published
table of normalised inflow by window and sector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import DesignWindow
from .weighting import in_sector, to_ast, window_mask

STANDARD_HEIGHTS = np.array([2, 5, 10, 20, 30, 40, 50, 80, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000], float)
CV_HEIGHTS = np.array([10, 20, 30, 40, 50, 65, 80, 100, 125, 150, 200, 250, 300, 400, 500, 600, 750, 1000,
                       1250, 1500, 2000, 2500], float)


def regrid(prof: pd.DataFrame, heights: np.ndarray = CV_HEIGHTS) -> pd.DataFrame:
    """Interpolate every (time, point) profile of u, v to fixed heights (linear in log z).

    Model pressure levels sit at different heights above ground every day,
    so profiles must share a grid before inter-day statistics make sense.
    Heights outside a profile's range are NaN (no extrapolation).
    """
    out = []
    lz = np.log(heights)
    for (t, pt), g in prof.groupby(["time", "point"], sort=False):
        g = g.sort_values("z")
        x = np.log(g["z"].to_numpy(float))
        u = np.interp(lz, x, g["u"].to_numpy(float), left=np.nan, right=np.nan)
        v = np.interp(lz, x, g["v"].to_numpy(float), left=np.nan, right=np.nan)
        out.append(pd.DataFrame({"time": t, "point": pt, "z": heights, "u": u, "v": v}))
    df = pd.concat(out, ignore_index=True)
    df["ws"] = np.hypot(df.u, df.v)
    df["wd"] = (np.degrees(np.arctan2(-df.u, -df.v)) + 360.0) % 360.0
    return df


def daily_window_speeds(prof: pd.DataFrame, window: DesignWindow, point: str,
                        sector: tuple[float, float] | None = None, sector_z: float = 100.0) -> pd.DataFrame:
    """Matrix (day x height) of window-mean wind speed at ``point``.

    ``prof`` is a long table with columns time (naive UTC), point, z, u, v
    (raw model levels are regridded to ``CV_HEIGHTS`` first). If ``sector``
    is given, only times whose wind at ``sector_z`` blows from that sector
    are kept (sector-conditional profiles).
    """
    p = prof[prof.point == point]
    if not np.isin(p["z"].unique(), CV_HEIGHTS).all():
        p = regrid(p)
    p = p[window_mask(pd.DatetimeIndex(p.time), window)]
    if sector is not None:
        ref = p[np.isclose(p.z, sector_z)].set_index("time")["wd"]
        keep = ref.index[in_sector(ref.to_numpy(), *sector)]
        p = p[p.time.isin(keep)]
    p = p.assign(day=to_ast(pd.DatetimeIndex(p.time)).normalize())
    return p.pivot_table(index="day", columns="z", values="ws", aggfunc="mean").sort_index(axis=1)


def cv_profile(mat: pd.DataFrame) -> pd.Series:
    mu = mat.mean()
    sd = mat.std(ddof=1)
    return (sd / mu).rename("cv")


@dataclass
class RefHeightResult:
    z_ref: float
    cv_min: float
    ci90: tuple[float, float]
    bootstrap: np.ndarray
    bimodal: bool
    cv: pd.Series
    n_days: int


def reference_height(mat: pd.DataFrame, zmin: float = 20.0, zmax: float = 1500.0,
                     n_boot: int = 2000, seed: int = 0) -> RefHeightResult:
    """Minimum-CV height with a day-resampling bootstrap.

    ``bimodal`` is True when the bootstrap argmin splits into two clusters
    separated by an empty height level, each holding at least 20% of draws -
    the proposal's "bimodal or seasonally shifting" outcome.
    """
    cols = [z for z in mat.columns if zmin <= z <= zmax]
    m = mat[cols].dropna(how="any")
    x = m.to_numpy()
    cv = cv_profile(m)
    z = np.asarray(cols, float)
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        s = x[rng.integers(0, n, n)]
        c = s.std(axis=0, ddof=1) / s.mean(axis=0)
        boot[b] = z[np.nanargmin(c)]
    k = int(np.nanargmin(cv.to_numpy()))
    vals, counts = np.unique(boot, return_counts=True)
    frac = dict(zip(vals, counts / n_boot))
    occupied = [zz for zz in z if frac.get(zz, 0) >= 0.05]
    bimodal = False
    if len(occupied) >= 2:
        idx = [list(z).index(o) for o in occupied]
        gaps = np.diff(idx) > 1
        if gaps.any():
            split = np.argmax(gaps) + 1
            lo = sum(frac[o] for o in occupied[:split])
            hi = sum(frac[o] for o in occupied[split:])
            bimodal = lo >= 0.2 and hi >= 0.2
    return RefHeightResult(z_ref=float(z[k]), cv_min=float(cv.iloc[k]),
                           ci90=(float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95))),
                           bootstrap=boot, bimodal=bimodal, cv=cv, n_days=n)


def plateau_top(mat: pd.DataFrame, rel_tol: float = 0.05, zmin: float = 20.0, zmax: float = 1500.0,
                n_boot: int = 1000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Highest height whose CV is within ``rel_tol`` of the minimum CV.

    In the GFS climatology the strict minimum sits at the lowest model level
    (CV rises monotonically with height), which would put the reference
    inside the roughness sublayer of any real site. The top of the
    minimum-CV plateau is the highest equally-stable height, and is the
    refinement this repository proposes for WP1. Returns (z, 90% CI).
    """
    cols = [z for z in mat.columns if zmin <= z <= zmax]
    m = mat[cols].dropna(how="any").to_numpy()
    z = np.asarray(cols, float)

    def top(x):
        c = x.std(axis=0, ddof=1) / x.mean(axis=0)
        ok = np.flatnonzero(c <= np.nanmin(c) * (1 + rel_tol))
        # contiguous run starting at the minimum
        k0 = int(np.nanargmin(c))
        k = k0
        while k + 1 < len(c) and (k + 1) in ok:
            k += 1
        return z[k]

    rng = np.random.default_rng(seed)
    boot = np.array([top(m[rng.integers(0, len(m), len(m))]) for _ in range(n_boot)])
    return float(top(m)), (float(np.quantile(boot, 0.05)), float(np.quantile(boot, 0.95)))


def sector_centre(start: float, end: float) -> float:
    """Centre direction of the clockwise sector [start, end), wrap-safe."""
    return (start + 0.5 * ((end - start) % 360.0)) % 360.0


def log_wind(z, ustar, z0, d=0.0, kappa=0.40):
    return ustar / kappa * np.log(np.clip((np.asarray(z, float) - d) / z0, 1.0 + 1e-9, None))


def fit_power_law(z: np.ndarray, u: np.ndarray, z_ref: float) -> float:
    """Least-squares exponent alpha in u/u_ref = (z/z_ref)^alpha."""
    z = np.asarray(z, float)
    u = np.asarray(u, float)
    ok = (z > 0) & (u > 0)
    u_ref = np.interp(np.log(z_ref), np.log(z[ok]), u[ok])
    xx = np.log(z[ok] / z_ref)
    yy = np.log(u[ok] / u_ref)
    return float((xx * yy).sum() / (xx * xx).sum()) if (xx * xx).sum() > 0 else float("nan")


def inflow_table(prof: pd.DataFrame, window: DesignWindow, point: str, z_ref: float,
                 sectors: list[tuple[float, float]], z0_ref: float = 0.03,
                 heights: np.ndarray = STANDARD_HEIGHTS, min_cases: int = 10) -> pd.DataFrame:
    """Standardised inflow profiles U(z)/U(z_ref) by sector for one window.

    Profiles are composites of the *along-sector* component. Below the lowest
    model level the counterfactual surface (bare desert, z0 = 0.03 m) is
    imposed with a log law matched at that level, so every Tier 1 application
    starts from the same reference surface.
    """
    rows = []
    p = prof[prof.point == point]
    if not np.isin(p["z"].unique(), CV_HEIGHTS).all():
        p = regrid(p)
    p = p[window_mask(pd.DatetimeIndex(p.time), window)]
    for a, b in sectors:
        ref = p[np.isclose(p.z, 100.0)].set_index("time")["wd"]
        keep = ref.index[in_sector(ref.to_numpy(), a, b)]
        g = p[p.time.isin(keep)]
        n = g.time.nunique()
        if n < min_cases:
            continue
        theta = np.radians(sector_centre(a, b))
        # unit vector pointing downwind for a wind *from* theta
        ex, ey = -np.sin(theta), -np.cos(theta)
        g = g.assign(ua=g.u * ex + g.v * ey)
        comp = g.groupby("z")["ua"].mean()
        z = comp.index.to_numpy(float)
        u = comp.to_numpy()
        lz = np.log(heights)
        prof_u = np.interp(lz, np.log(z), u, left=np.nan, right=np.nan)
        zlow = z.min()
        ulow = u[np.argmin(z)]
        ustar = 0.40 * ulow / np.log(zlow / z0_ref)
        below = heights < zlow
        prof_u[below] = log_wind(heights[below], ustar, z0_ref)
        u_ref = np.interp(np.log(z_ref), lz, prof_u)
        rec = {"window": window.name, "sector": f"{a:g}-{b:g}", "n_cases": n, "z_ref": z_ref,
               "u_ref_mean": u_ref, "alpha": fit_power_law(z[z <= 300], u[z <= 300], z_ref)}
        rec.update({f"r_{int(h)}m": v / u_ref for h, v in zip(heights, prof_u)})
        rows.append(rec)
    return pd.DataFrame(rows)
