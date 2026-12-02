"""NOAA Integrated Surface Database (ISD) "global-hourly" reader.

Source: NOAA NCEI, mirrored on the AWS Open Data registry
(``s3://noaa-global-hourly-pds``), one CSV per station-year. No account needed.

The mandatory fields are comma-packed strings, e.g. ``WND = "330,1,N,0021,1"``
(direction, quality, type, speed*10 [m/s], quality) and ``TMP = "+0240,1"``
(deg C * 10, quality). See the ISD Format Document (NCEI, 2018) section 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, OEJN, Station
from .http import download

ISD_BUCKET = "https://noaa-global-hourly-pds.s3.amazonaws.com"
ISD_HISTORY_URL = "https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv"

# ISD quality codes. 2/3/6/7 are suspect or erroneous; everything else passed
# at least the gross-limits check.
BAD_QC = set("2367")

# Report types in order of preference when several arrive for the same hour.
REPORT_PRIORITY = {"FM-15": 0, "FM-12": 1, "SAO": 2, "FM-16": 3, "SY-MT": 4, "SA-AU": 5}


def isd_url(station_id: str, year: int) -> str:
    return f"{ISD_BUCKET}/{year}/{station_id}.csv"


def fetch_year(station: Station | str, year: int, cache_dir: Path | None = None) -> Path:
    sid = station.isd_id if isinstance(station, Station) else station
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "isd")
    return download(isd_url(sid, year), cache_dir / f"{sid}_{year}.csv")


def _split(col: pd.Series, n: int) -> pd.DataFrame:
    parts = col.fillna("").astype(str).str.split(",", n=n - 1, expand=True)
    for k in range(parts.shape[1], n):
        parts[k] = ""
    return parts


def parse_wnd(col: pd.Series) -> pd.DataFrame:
    p = _split(col, 5)
    d = pd.to_numeric(p[0], errors="coerce")
    dq = p[1].str.strip()
    typ = p[2].str.strip()
    s = pd.to_numeric(p[3], errors="coerce")
    sq = p[4].str.strip()
    ws = np.where((s == 9999) | sq.isin(BAD_QC), np.nan, s / 10.0)
    wd = np.where((d == 999) | dq.isin(BAD_QC) | typ.isin(["V", "9"]), np.nan, d % 360)
    calm = typ.eq("C") | (ws == 0)
    wd = np.where(calm, np.nan, wd)
    ws = np.where(calm & ~np.isnan(ws), 0.0, ws)
    return pd.DataFrame({"ws": ws, "wd": wd, "calm": calm.to_numpy()}, index=col.index)


def parse_signed(col: pd.Series, missing: int = 9999, scale: float = 10.0) -> np.ndarray:
    p = _split(col, 2)
    v = pd.to_numeric(p[0], errors="coerce")
    q = p[1].str.strip()
    out = np.where((v.abs() == missing) | q.isin(BAD_QC), np.nan, v / scale)
    return out.astype(float)


def parse_slp(col: pd.Series) -> np.ndarray:
    return parse_signed(col, missing=99999, scale=10.0)


def parse_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw ISD rows into tidy per-report physical values."""
    t = pd.to_datetime(raw["DATE"], utc=True)
    out = parse_wnd(raw["WND"])
    out["ta"] = parse_signed(raw["TMP"])
    out["td"] = parse_signed(raw["DEW"])
    out["slp"] = parse_slp(raw["SLP"]) if "SLP" in raw else np.nan
    out["report_type"] = raw["REPORT_TYPE"].astype(str).str.strip().values
    out["time"] = t.values
    return out


def to_hourly(reports: pd.DataFrame, max_offset_min: int = 20) -> pd.DataFrame:
    """One row per UTC hour: the preferred report nearest the top of the hour.

    Fields missing in the chosen report are filled from other reports that
    fall in the same hour window (e.g. SYNOP carries SLP, METAR does not).
    """
    r = reports.copy()
    t = pd.DatetimeIndex(r["time"])
    hour = t.round("h")
    offset = np.abs((t - hour).total_seconds()) / 60.0
    r = r.assign(hour=hour, offset=offset,
                 prio=r["report_type"].map(REPORT_PRIORITY).fillna(9))
    r = r[r["offset"] <= max_offset_min]
    r = r.sort_values(["hour", "offset", "prio"])
    # Wind speed and direction must come from the same report, or a calm
    # could be paired with another report's direction.
    wind = r[r["ws"].notna()].groupby("hour")[["ws", "wd", "calm"]].nth(0).set_index(
        r[r["ws"].notna()].groupby("hour").nth(0)["hour"])
    thermo = r.groupby("hour")[["ta", "td", "slp"]].first()  # first non-null per column
    out = thermo.join(wind, how="outer")
    out.index.name = "time"
    out["calm"] = out["calm"].fillna(False).astype(bool)
    return out[["ws", "wd", "calm", "ta", "td", "slp"]]


def load_station(station: Station | str = OEJN, years: range | list[int] = range(1983, 2026),
                 cache_dir: Path | None = None, skip_missing: bool = True) -> pd.DataFrame:
    """Hourly UTC dataframe for a station over ``years`` (downloaded on first use)."""
    frames = []
    for y in years:
        try:
            path = fetch_year(station, y, cache_dir)
        except Exception:
            if skip_missing:
                continue
            raise
        raw = pd.read_csv(path, low_memory=False, dtype=str)
        if raw.empty:
            continue
        frames.append(to_hourly(parse_frame(raw)))
    if not frames:
        raise FileNotFoundError(f"no ISD data for {station} in {list(years)}")
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def station_history(cache_dir: Path | None = None) -> pd.DataFrame:
    path = download(ISD_HISTORY_URL, Path(cache_dir or DATA_DIR / "raw" / "isd") / "isd-history.csv")
    return pd.read_csv(path, dtype=str)


def stations_near(lat: float, lon: float, radius_km: float = 50.0,
                  cache_dir: Path | None = None) -> pd.DataFrame:
    """All ISD stations within ``radius_km`` with their period of record."""
    h = station_history(cache_dir)
    la = pd.to_numeric(h["LAT"], errors="coerce")
    lo = pd.to_numeric(h["LON"], errors="coerce")
    r = 6371.0
    dlat = np.radians(la - lat)
    dlon = np.radians(lo - lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(la)) * np.sin(dlon / 2) ** 2
    h = h.assign(dist_km=2 * r * np.arcsin(np.sqrt(a)))
    return h[h["dist_km"] <= radius_km].sort_values("dist_km")
