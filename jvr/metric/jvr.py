"""The Jeddah Velocity Ratio itself.

    JVR(theta, w) = V_p^built(2 m; theta, w) / V_p^ref(2 m; theta, w)

Both terms at the same point, same inflow, same solver; the reference
replaces the urban fabric with the bare-desert surface. Reported per design
window as a heat-stress-weighted mean over sectors. Day and night are never
combined into one number.

Test points follow the Hong Kong AVA convention: *site* points along the
site perimeter (SVR analogue) and *local* points over the whole assessment
area (LVR analogue).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import THRESHOLDS, Thresholds


def jvr_field(v_built: np.ndarray, v_ref: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Pointwise ratio; NaN inside buildings or where the reference is ~0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = v_built / np.where(np.abs(v_ref) > eps, v_ref, np.nan)
    return r


def test_point_masks(shape: tuple[int, int], dx: float, site_x: tuple[float, float],
                     margin_m: float = 20.0, spacing_m: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (nx, ny) for perimeter ('site') and area-wide ('local') test points.

    Local points: a regular ``spacing_m`` lattice over the site plus
    ``margin_m`` downstream. Perimeter points: lattice points within one
    spacing of the site's upwind and downwind edges (lateral edges are
    periodic and therefore not edges).
    """
    nx, ny = shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    X, Y = np.meshgrid(x, y, indexing="ij")
    on_lattice = (np.mod(X, spacing_m) < dx) & (np.mod(Y, spacing_m) < dx)
    x0, x1 = site_x
    local = on_lattice & (X >= x0 - margin_m) & (X <= x1 + margin_m)
    perim = local & ((np.abs(X - (x0 - margin_m / 2)) < spacing_m) | (np.abs(X - (x1 + margin_m / 2)) < spacing_m))
    return perim, local


@dataclass
class SectorResult:
    sector: str
    jvr_site: float
    jvr_local: float
    frac_below_floor: float
    frac_above_ceiling: float
    n_points: int


def summarise(ratio: np.ndarray, perim: np.ndarray, local: np.ndarray, sector: str,
              thr: Thresholds = THRESHOLDS) -> SectorResult:
    rl = ratio[local & np.isfinite(ratio)]
    rs = ratio[perim & np.isfinite(ratio)]
    return SectorResult(sector=sector,
                        jvr_site=float(np.mean(rs)) if rs.size else np.nan,
                        jvr_local=float(np.mean(rl)) if rl.size else np.nan,
                        frac_below_floor=float(np.mean(rl < thr.floor)) if rl.size else np.nan,
                        frac_above_ceiling=float(np.mean(rl > thr.ceiling)) if rl.size else np.nan,
                        n_points=int(rl.size))


def window_score(per_sector: pd.DataFrame, weights: pd.DataFrame, col: str = "jvr_local") -> float:
    """Weighted mean of a sector metric with the window's normalised weights.

    Sectors without a simulation are dropped and the remaining weights
    renormalised; the dropped weight share is returned in ``.attrs`` by
    :func:`assess`, so missing coverage is visible.
    """
    m = per_sector.merge(weights[["sector", "weight"]], on="sector", how="inner")
    m = m[np.isfinite(m[col])]
    if m["weight"].sum() <= 0:
        return float("nan")
    return float((m[col] * m["weight"]).sum() / m["weight"].sum())


def assess(day_sectors: pd.DataFrame, day_w: pd.DataFrame, night_sectors: pd.DataFrame | None,
           night_w: pd.DataFrame | None, thr: Thresholds | None = None) -> dict:
    """Window scores with their weight coverage C_w; the two windows are never averaged.

    The JVR is reported as a continuous indicator. No threshold has a comfort, health or field
    basis yet (reviewer R2.7), so pass/fail flags are added only when thresholds are passed
    explicitly, e.g. ``thr=THRESHOLDS`` to reproduce the illustrative test of the first submission.
    """
    out = {}
    for name, sec, w in (("day", day_sectors, day_w), ("night", night_sectors, night_w)):
        if sec is None or w is None:
            out[name] = None
            continue
        simulated = sec.loc[np.isfinite(sec["jvr_local"]), "sector"]
        covered = w[w.sector.isin(simulated)]["weight"].sum()
        score = window_score(sec, w)
        out[name] = {"jvr": score, "weight_covered": float(covered)}
        if thr is not None:
            out[name].update({"pass_floor": bool(score >= thr.floor), "pass_ceiling": bool(score <= thr.ceiling)})
    if thr is not None:
        windows = [v for v in out.values() if v is not None]
        out["pass"] = bool(windows) and all(v["pass_floor"] and v["pass_ceiling"] for v in windows)
    return out


def hong_kong_vr(v_built_2m: np.ndarray, v_inf: float) -> np.ndarray:
    """Hong Kong AVA velocity ratio VR = V_p / V_inf, for comparison."""
    return v_built_2m / v_inf
