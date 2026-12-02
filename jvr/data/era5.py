"""ERA5 point time series from the Open-Meteo open-data mirror on AWS.

Open-Meteo republishes ECMWF ERA5 (Copernicus Climate Change Service) in its
``.om`` format at ``s3://openmeteo/data/copernicus_era5`` (AWS Open Data
registry, CC BY 4.0). Files are chunked as (1 lat x 6 lon x ~1095 h), so a
single-point time series costs a few hundred kB instead of a global download.

Layout (verified 2026-10): ``<var>/year_<YYYY>.om`` for 1940-2021 with shape
(721, 1440, hours_in_year), then ``<var>/chunk_<n>.om`` holding hours
``[n*504, (n+1)*504)`` since 1970-01-01T00Z. Grid: lat = -90 + 0.25 i,
lon = -180 + 0.25 j. Values are hourly UTC.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR
from .http import RangeFS, exists

BASE = "https://openmeteo.s3.amazonaws.com/data/copernicus_era5"
CHUNK_HOURS = 504
EPOCH = pd.Timestamp("1970-01-01")

VARIABLES = (
    "temperature_2m", "dew_point_2m", "shortwave_radiation", "direct_radiation",
    "wind_u_component_10m", "wind_v_component_10m",
    "wind_u_component_100m", "wind_v_component_100m",
    "boundary_layer_height", "cloud_cover", "pressure_msl", "sea_surface_temperature",
)

_fs = RangeFS()


def grid_index(lat: float, lon: float) -> tuple[int, int]:
    i = int(round((lat + 90.0) / 0.25))
    j = int(round(((lon + 180.0) % 360.0) / 0.25)) % 1440
    return i, j


def _reader(url: str):
    import omfiles  # optional dependency, imported lazily
    return omfiles.OmFileReader.from_fsspec(_fs, url)


def _read_year_file(var: str, year: int, i: int, j: int) -> pd.Series | None:
    url = f"{BASE}/{var}/year_{year}.om"
    if not exists(url):
        return None
    r = _reader(url)
    x = np.asarray(r[i:i + 1, j:j + 1, :], dtype=float).ravel()
    t = pd.date_range(f"{year}-01-01", periods=x.size, freq="h")
    return pd.Series(x, index=t, name=var)


def _read_chunks(var: str, start: pd.Timestamp, end: pd.Timestamp, i: int, j: int) -> pd.Series:
    h0 = int((start - EPOCH) / pd.Timedelta(hours=1))
    h1 = int((end - EPOCH) / pd.Timedelta(hours=1))
    parts = []
    for n in range(h0 // CHUNK_HOURS, h1 // CHUNK_HOURS + 1):
        url = f"{BASE}/{var}/chunk_{n}.om"
        if not exists(url):
            continue
        r = _reader(url)
        x = np.asarray(r[i:i + 1, j:j + 1, :], dtype=float).ravel()
        t = EPOCH + pd.to_timedelta(np.arange(n * CHUNK_HOURS, n * CHUNK_HOURS + x.size), unit="h")
        parts.append(pd.Series(x, index=t, name=var))
    if not parts:
        return pd.Series(dtype=float, name=var)
    s = pd.concat(parts)
    return s[(s.index >= start) & (s.index < end)]


def point_series(var: str, lat: float, lon: float, years: range | list[int],
                 cache_dir: Path | None = None) -> pd.Series:
    """Hourly UTC series of ``var`` at the ERA5 cell nearest (lat, lon)."""
    i, j = grid_index(lat, lon)
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "era5")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for y in years:
        f = cache_dir / f"{var}_{i}_{j}_{y}.parquet"
        if f.exists():
            out.append(pd.read_parquet(f)[var])
            continue
        s = _read_year_file(var, y, i, j)
        if s is None:
            s = _read_chunks(var, pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01"), i, j)
        s = s[~s.index.duplicated()]
        if len(s) and y < pd.Timestamp.utcnow().year:
            s.to_frame().to_parquet(f)
        out.append(s)
    s = pd.concat(out) if out else pd.Series(dtype=float, name=var)
    s.index.name = "time"
    return s


def point_frame(lat: float, lon: float, years, variables=VARIABLES,
                cache_dir: Path | None = None) -> pd.DataFrame:
    df = pd.concat({v: point_series(v, lat, lon, years, cache_dir) for v in variables}, axis=1)
    df = df.replace([np.inf, -np.inf], np.nan)
    if {"wind_u_component_10m", "wind_v_component_10m"} <= set(df):
        df["ws10"], df["wd10"] = uv_to_speed_dir(df["wind_u_component_10m"], df["wind_v_component_10m"])
    if {"wind_u_component_100m", "wind_v_component_100m"} <= set(df):
        df["ws100"], df["wd100"] = uv_to_speed_dir(df["wind_u_component_100m"], df["wind_v_component_100m"])
    return df


def uv_to_speed_dir(u, v):
    """Meteorological convention: direction the wind blows *from*, degrees clockwise from N."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    ws = np.hypot(u, v)
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd
