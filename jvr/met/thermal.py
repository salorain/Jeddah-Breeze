"""Solar geometry, mean radiant temperature and UTCI for the design-window weights.

UTCI follows Broede et al. (2012) via ``pythermalcomfort``. Station records
carry no radiant temperature, so Tmrt is reconstructed for a standing
pedestrian:

* in the sun: Tmrt = Ta + dMRT_solar, with dMRT from the ASHRAE-55 SolarCal
  model driven by ERA5 direct and diffuse irradiance at the sun's altitude;
* in shade: Tmrt = Ta + dMRT from diffuse + reflected radiation only.

This is a screening-level Tmrt (it ignores hot-wall longwave), which is
conservative for the day window: true street-canyon Tmrt is usually higher.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def solar_position(times_utc: pd.DatetimeIndex, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Solar altitude and azimuth (degrees) using the NOAA/Spencer approximation.

    Accurate to ~0.5 deg, ample for comfort weighting.
    """
    t = pd.DatetimeIndex(times_utc)
    doy = t.dayofyear.to_numpy()
    hour = (t.hour + t.minute / 60.0).to_numpy()
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    phi = np.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    zen = np.arccos(np.clip(cosz, -1, 1))
    alt = 90 - np.degrees(zen)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))) + 180
    return alt, az % 360


def rh_from_dewpoint(ta: np.ndarray, td: np.ndarray) -> np.ndarray:
    """Relative humidity (%) from air and dew-point temperature (Magnus, Alduchov & Eskridge 1996)."""
    a, b = 17.625, 243.04
    ta = np.asarray(ta, float)
    td = np.asarray(td, float)
    return np.clip(100 * np.exp(a * td / (b + td) - a * ta / (b + ta)), 1, 100)


def projected_area_factor(alt_deg: np.ndarray) -> np.ndarray:
    """Azimuth-averaged projected area factor of a standing person (Fanger 1970).

    f_p = 0.308 cos[beta (0.998 - beta^2 / 50000)], beta = solar altitude in degrees.
    """
    b = np.clip(np.asarray(alt_deg, float), 0.0, 90.0)
    return 0.308 * np.cos(np.radians(b * (0.998 - b ** 2 / 50000.0)))


def delta_mrt(alt: np.ndarray, ghi: np.ndarray, dir_horizontal: np.ndarray, shaded: bool = False,
              floor_reflectance: float = 0.3, f_svv: float = 1.0, absorptivity: float = 0.7) -> np.ndarray:
    """Solar increment to Tmrt (K) for a standing person, ASHRAE 55 SolarCal.

    ERF = [0.5 f_eff f_svv (I_diff + I_TH R_floor) + f_eff f_p f_bes I_dir] a_SW / a_LW
    dMRT = ERF / (f_eff h_r)

    ``dir_horizontal`` is direct radiation on a horizontal plane (ERA5
    ``direct_radiation``) and is converted to beam-normal. Written in closed
    form so it vectorises over decades of hours.
    """
    alt = np.asarray(alt, float)
    ghi = np.clip(np.asarray(ghi, float), 0, None)
    dirh = np.clip(np.asarray(dir_horizontal, float), 0, None)
    up = alt > 1.0
    sin_alt = np.sin(np.radians(np.clip(alt, 1.0, 90.0)))
    dni = np.where(up, np.minimum(dirh / sin_alt, 1100.0), 0.0)
    diff = np.clip(ghi - dirh, 0, None)
    f_eff, h_r, a_lw = 0.725, 6.0, 0.95
    f_bes = 0.0 if shaded else 1.0
    erf = (0.5 * f_eff * f_svv * (diff + ghi * floor_reflectance)
           + f_eff * projected_area_factor(alt) * f_bes * dni) * absorptivity / a_lw
    return np.where(up, erf / (f_eff * h_r), 0.0)


def utci(ta, tmrt, ws10, rh) -> np.ndarray:
    """UTCI (deg C). Wind is clipped to the model's 0.5-17 m/s validity range."""
    from pythermalcomfort.models import utci as _utci

    ta = np.asarray(ta, float)
    tmrt = np.asarray(tmrt, float)
    v = np.clip(np.asarray(ws10, float), 0.5, 17.0)
    rh = np.asarray(rh, float)
    out = np.full(ta.shape, np.nan)
    ok = np.isfinite(ta) & np.isfinite(tmrt) & np.isfinite(v) & np.isfinite(rh)
    if ok.any():
        r = _utci(tdb=ta[ok], tr=tmrt[ok], v=v[ok], rh=rh[ok], limit_inputs=False, round_output=False)
        out[ok] = np.asarray(r.utci, float)
    return out


def utci_frame(df: pd.DataFrame, lat: float, lon: float, shaded: bool = False) -> pd.Series:
    """UTCI for an hourly UTC frame with columns ta, td, ws, ghi, dirh."""
    alt, _ = solar_position(df.index, lat, lon)
    tmrt = df["ta"].to_numpy() + delta_mrt(alt, df["ghi"].to_numpy(), df["dirh"].to_numpy(), shaded=shaded)
    rh = rh_from_dewpoint(df["ta"], df["td"])
    return pd.Series(utci(df["ta"], tmrt, df["ws"], rh), index=df.index, name="utci")
