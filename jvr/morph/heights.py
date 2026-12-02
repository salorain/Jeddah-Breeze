"""Building heights from open data, and their error budget (gap G6).

Overture/OSM footprints in Jeddah are nearly complete but almost none carry a
height. Three open estimators are combined, and each is scored against the
OSM buildings that do carry ``height`` or ``building:levels``:

1. ``ndsm``  - Copernicus GLO-30 is a *surface* model (TanDEM-X, 2011-2015),
   the same radar lineage as DLR's WSF3D. Subtracting a morphological ground
   estimate leaves a coarse normalised DSM that sees mid- and high-rise blocks.
2. ``class`` - median tagged height by footprint-area class (data-driven default).
3. ``gba``   - GlobalBuildingAtlas LoD1 heights when that dataset is reachable.

The validation table is what G6 asks for: bias and RMSE per height class,
and a per-class linear correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR_HEIGHT_M = 3.3
AREA_CLASSES = (0, 150, 300, 600, 1500, 5000, np.inf)
HEIGHT_CLASSES = (0, 8, 15, 30, 60, np.inf)


def ground_from_dsm(dsm: np.ndarray, window_px: int = 11, smooth_px: float = 2.0) -> np.ndarray:
    """Ground surface by grey opening (removes features narrower than the window)."""
    from scipy import ndimage

    g = ndimage.grey_opening(dsm, size=(window_px, window_px))
    return ndimage.gaussian_filter(g, smooth_px)


def ndsm(dsm: np.ndarray, window_px: int = 11, smooth_px: float = 2.0) -> np.ndarray:
    return np.clip(dsm - ground_from_dsm(dsm, window_px, smooth_px), 0, None)


def sample(arr: np.ndarray, extent, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lon0, lat0, lon1, lat1 = extent
    ny, nx = arr.shape
    c = np.floor((np.asarray(lon) - lon0) / (lon1 - lon0) * nx).astype(int)
    r = np.floor((lat1 - np.asarray(lat)) / (lat1 - lat0) * ny).astype(int)
    ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
    out = np.full(len(c), np.nan)
    out[ok] = arr[r[ok], c[ok]]
    return out


def observed_height(df: pd.DataFrame) -> pd.Series:
    """Height from OSM tags: explicit height first, else floors x 3.3 m."""
    h = pd.to_numeric(df.get("height"), errors="coerce")
    f = pd.to_numeric(df.get("num_floors"), errors="coerce")
    out = h.where(h.notna() & (h > 0), f * FLOOR_HEIGHT_M)
    return out.where(out.between(2.0, 450.0))


def area_class(area: np.ndarray) -> np.ndarray:
    return np.digitize(area, AREA_CLASSES[1:-1])


def class_medians(area: np.ndarray, h_obs: np.ndarray, fallback: float = 7.0) -> np.ndarray:
    k = area_class(area)
    out = np.full(len(AREA_CLASSES) - 1, fallback)
    for c in range(len(out)):
        m = (k == c) & np.isfinite(h_obs)
        if m.sum() >= 5:
            out[c] = float(np.median(h_obs[m]))
    return out


def fit_ndsm_correction(h_ndsm: np.ndarray, h_obs: np.ndarray, min_ndsm: float = 4.0,
                        max_obs: float = 30.0) -> tuple[float, float]:
    """Least-squares h_obs = a + b * h_ndsm over buildings the DSM actually resolves.

    Towers are excluded from the fit: in Jeddah the GLO-30 surface model
    (TanDEM-X, 2011-2015) does not contain them at all, so they carry no
    information about the DSM-to-height relation.
    """
    m = np.isfinite(h_ndsm) & np.isfinite(h_obs) & (h_ndsm >= min_ndsm) & (h_obs <= max_obs)
    if m.sum() < 10:
        return 0.0, 1.0
    b, a = np.polyfit(h_ndsm[m], h_obs[m], 1)
    return float(a), float(b)


def impute(df: pd.DataFrame, area: np.ndarray, h_ndsm: np.ndarray, min_ndsm: float = 4.0,
           correction: tuple[float, float] | None = None, medians: np.ndarray | None = None) -> pd.DataFrame:
    """Final height per building with its provenance."""
    h_obs = observed_height(df).to_numpy()
    if medians is None:
        medians = class_medians(area, h_obs)
    if correction is None:
        correction = fit_ndsm_correction(h_ndsm, h_obs, min_ndsm)
    a, b = correction
    h_dsm = np.where(np.isfinite(h_ndsm) & (h_ndsm >= min_ndsm), a + b * h_ndsm, np.nan)
    h_cls = medians[area_class(area)]
    h = np.where(np.isfinite(h_obs), h_obs, np.where(np.isfinite(h_dsm), np.maximum(h_dsm, 3.0), h_cls))
    src = np.where(np.isfinite(h_obs), "osm", np.where(np.isfinite(h_dsm), "ndsm", "class"))
    return pd.DataFrame({"h": h, "h_source": src, "h_obs": h_obs, "h_ndsm": h_ndsm,
                         "h_dsm_corrected": h_dsm, "h_class": h_cls}, index=df.index)


def validate(h_obs: np.ndarray, h_est: np.ndarray) -> pd.DataFrame:
    """Bias / RMSE / MAE of an estimator against observed heights, by height class."""
    m = np.isfinite(h_obs) & np.isfinite(h_est)
    k = np.digitize(h_obs[m], HEIGHT_CLASSES[1:-1])
    e = h_est[m] - h_obs[m]
    rows = []
    labels = [f"{HEIGHT_CLASSES[i]:g}-{HEIGHT_CLASSES[i + 1]:g} m" for i in range(len(HEIGHT_CLASSES) - 1)]
    for c, lab in enumerate(labels):
        s = k == c
        if s.sum() == 0:
            continue
        rows.append({"height_class": lab, "n": int(s.sum()), "bias_m": float(e[s].mean()),
                     "rmse_m": float(np.sqrt((e[s] ** 2).mean())), "mae_m": float(np.abs(e[s]).mean()),
                     "rel_rmse": float(np.sqrt((e[s] ** 2).mean()) / h_obs[m][s].mean())})
    rows.append({"height_class": "all", "n": int(m.sum()), "bias_m": float(e.mean()),
                 "rmse_m": float(np.sqrt((e ** 2).mean())), "mae_m": float(np.abs(e).mean()),
                 "rel_rmse": float(np.sqrt((e ** 2).mean()) / h_obs[m].mean())})
    return pd.DataFrame(rows)


def cross_validate(df: pd.DataFrame, area: np.ndarray, h_ndsm: np.ndarray, k: int = 5,
                   seed: int = 0) -> dict[str, pd.DataFrame]:
    """k-fold CV of the 'ndsm' and 'class' estimators on tagged buildings."""
    h_obs = observed_height(df).to_numpy()
    tagged = np.flatnonzero(np.isfinite(h_obs))
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(tagged), k)
    est_cls = np.full(len(h_obs), np.nan)
    est_dsm = np.full(len(h_obs), np.nan)
    for f in folds:
        train = np.setdiff1d(tagged, f)
        ho = np.full(len(h_obs), np.nan)
        ho[train] = h_obs[train]
        med = class_medians(area, ho)
        a, b = fit_ndsm_correction(h_ndsm, ho)
        est_cls[f] = med[area_class(area[f])]
        ok = np.isfinite(h_ndsm[f]) & (h_ndsm[f] >= 4.0)
        est_dsm[f] = np.where(ok, a + b * h_ndsm[f], est_cls[f])
    return {"class": validate(h_obs, est_cls), "ndsm+class": validate(h_obs, est_dsm)}


def perturb(h: np.ndarray, rmse, rng: np.random.Generator, relative: bool = False) -> np.ndarray:
    """One Monte Carlo draw of heights with the given error (for lambda_F sensitivity).

    ``rmse`` is a scalar or a per-building array (e.g. from :func:`class_rmse`).
    """
    noise = rng.normal(0.0, 1.0, size=h.shape) * np.asarray(rmse, float)
    return np.clip(h * (1 + noise) if relative else h + noise, 3.0, None)


def class_rmse(h_est: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Per-building RMSE looked up by estimated height class from a :func:`validate` table."""
    t = table[table.height_class != "all"].set_index("height_class")["rmse_m"]
    labels = [f"{HEIGHT_CLASSES[i]:g}-{HEIGHT_CLASSES[i + 1]:g} m" for i in range(len(HEIGHT_CLASSES) - 1)]
    vals = np.array([t.get(lab, np.nan) for lab in labels])
    k = np.digitize(h_est, HEIGHT_CLASSES[1:-1])
    return vals[k]
