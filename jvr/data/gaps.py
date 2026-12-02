"""Probes that close the proposal's data gaps from public, non-governmental access.

Every function here needs a host that the development container could not
reach (egress policy), so each is written against the provider's documented
format and covered by offline tests on format fixtures. Run them from any
normal internet connection.

* G2  ``igra_station_check`` / ``read_igra2`` / ``read_wyoming_text``:
  is there a Jeddah (WMO 41024) radiosonde record, and what does it hold?
* G3  ``citizen_station_density``: how many usable citizen weather stations
  report air temperature inside Jeddah (openSenseMap, Sensor.Community,
  Netatmo with a free developer token)?
* WP4 ``appeears_ecostress_request``: ECOSTRESS night-time LST over Jeddah
  through NASA AppEEARS (free Earthdata login).
* G6  ``read_gba_lod1``: GlobalBuildingAtlas LoD1 tiles once downloaded.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, JEDDAH_BBOX, OEJN
from .http import download, get_text, session

# --------------------------------------------------------------------------- G2
IGRA_BASE = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive"
IGRA_STATIONS = f"{IGRA_BASE}/doc/igra2-station-list.txt"
IGRA_ID_JEDDAH = "SAM00041024"


def parse_igra_station_list(text: str) -> pd.DataFrame:
    """IGRA2 station list (fixed width, IGRA2 format document v2)."""
    rows = []
    for line in text.splitlines():
        if len(line) < 81:
            continue
        rows.append({
            "id": line[0:11].strip(), "lat": float(line[12:20]), "lon": float(line[21:30]),
            "elev": float(line[31:37]), "name": line[41:71].strip(),
            "first_year": int(line[72:76]), "last_year": int(line[77:81]),
            "n_obs": int(line[82:88]) if len(line) >= 88 and line[82:88].strip() else np.nan,
        })
    return pd.DataFrame(rows)


def igra_station_check(lat: float = OEJN.lat, lon: float = OEJN.lon, radius_km: float = 150.0) -> pd.DataFrame:
    """IGRA2 stations near Jeddah with their period of record (closes or confirms G2)."""
    st = parse_igra_station_list(get_text(IGRA_STATIONS))
    d = 6371 * 2 * np.arcsin(np.sqrt(
        np.sin(np.radians(st.lat - lat) / 2) ** 2
        + np.cos(np.radians(lat)) * np.cos(np.radians(st.lat)) * np.sin(np.radians(st.lon - lon) / 2) ** 2))
    return st.assign(dist_km=d)[d <= radius_km].sort_values("dist_km")


def fetch_igra2(station_id: str = IGRA_ID_JEDDAH, cache_dir: Path | None = None) -> Path:
    url = f"{IGRA_BASE}/access/data-por/{station_id}-data.txt.zip"
    return download(url, Path(cache_dir or DATA_DIR / "raw" / "igra") / f"{station_id}-data.txt.zip")


def read_igra2(path_or_text) -> pd.DataFrame:
    """Parse IGRA2 sounding data (header '#' records + fixed-width level records).

    Returns one row per level with time (UTC), pressure (hPa), geopotential
    height (m), temperature (C), wind direction (deg) and speed (m/s).
    Missing values (-9999 / -8888) become NaN.
    """
    if isinstance(path_or_text, (str, Path)) and Path(str(path_or_text)).exists():
        p = Path(path_or_text)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                text = z.read(z.namelist()[0]).decode()
        else:
            text = p.read_text()
    else:
        text = str(path_or_text)

    def num(s, scale=1.0):
        s = s.strip()
        if not s or s in ("-9999", "-8888"):
            return np.nan
        return float(s.rstrip("ABab")) / scale

    rows = []
    t = None
    for line in text.splitlines():
        if line.startswith("#"):
            y, m, d, h = int(line[13:17]), int(line[18:20]), int(line[21:23]), int(line[24:26])
            t = pd.Timestamp(year=y, month=m, day=d, hour=h % 24) if h != 99 else pd.NaT
            continue
        if t is None or len(line) < 51:
            continue
        rows.append({"time": t, "p_hpa": num(line[9:15], 100.0), "gph_m": num(line[16:21]),
                     "t_c": num(line[22:27], 10.0), "wdir": num(line[40:45]), "wspd": num(line[46:51], 10.0)})
    return pd.DataFrame(rows)


def read_wyoming_text(html: str) -> pd.DataFrame:
    """Parse a University of Wyoming TEXT:LIST sounding page (the <pre> table)."""
    import re

    pre = re.findall(r"<pre>(.*?)</pre>", html, re.S | re.I)
    if not pre:
        raise ValueError("no <pre> block (station/time not available?)")
    lines = [ln for ln in pre[0].splitlines() if ln.strip()]
    hdr_i = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ["PRES", "HGHT"])
    cols = lines[hdr_i].split()
    rows = []
    for ln in lines[hdr_i + 2:]:
        if set(ln.strip()) <= set("-"):
            continue
        cells = [ln[i * 7:(i + 1) * 7].strip() for i in range(len(cols))]
        rows.append([float(c) if c else np.nan for c in cells])
    df = pd.DataFrame(rows, columns=cols)
    if "SKNT" in df:
        df["wspd"] = df["SKNT"] * 0.514444
    return df


# --------------------------------------------------------------------------- G3
def _tiles(bbox, n: int):
    lon0, lat0, lon1, lat1 = bbox
    xs = np.linspace(lon0, lon1, n + 1)
    ys = np.linspace(lat0, lat1, n + 1)
    for i in range(n):
        for j in range(n):
            yield xs[i], ys[j], xs[i + 1], ys[j + 1]


def opensensemap_boxes(bbox=JEDDAH_BBOX) -> pd.DataFrame:
    lon0, lat0, lon1, lat1 = bbox
    r = session().get("https://api.opensensemap.org/boxes",
                      params={"bbox": f"{lon0},{lat0},{lon1},{lat1}", "full": "true"}, timeout=120)
    r.raise_for_status()
    rows = []
    for b in r.json():
        lon, lat = b["currentLocation"]["coordinates"][:2]
        has_t = any("temp" in (s.get("title", "") + s.get("unit", "")).lower() or s.get("unit") == "°C"
                    for s in b.get("sensors", []))
        rows.append({"source": "opensensemap", "id": b["_id"], "lon": lon, "lat": lat,
                     "exposure": b.get("exposure"), "has_temperature": has_t,
                     "last": b.get("lastMeasurementAt")})
    return pd.DataFrame(rows)


def sensor_community_stations(bbox=JEDDAH_BBOX) -> pd.DataFrame:
    """Sensor.Community (ex-luftdaten) sensors reporting in the last 5 minutes."""
    r = session().get("https://data.sensor.community/static/v2/data.json", timeout=300)
    r.raise_for_status()
    lon0, lat0, lon1, lat1 = bbox
    rows = []
    for rec in r.json():
        loc = rec.get("location", {})
        try:
            lat, lon = float(loc["latitude"]), float(loc["longitude"])
        except (KeyError, ValueError, TypeError):
            continue
        if not (lon0 <= lon <= lon1 and lat0 <= lat <= lat1):
            continue
        vals = {v["value_type"] for v in rec.get("sensordatavalues", [])}
        rows.append({"source": "sensor.community", "id": rec["sensor"]["id"], "lon": lon, "lat": lat,
                     "exposure": "indoor" if loc.get("indoor") else "outdoor",
                     "has_temperature": "temperature" in vals})
    return pd.DataFrame(rows).drop_duplicates("id") if rows else pd.DataFrame()


def netatmo_public(token: str, bbox=JEDDAH_BBOX, n: int = 6) -> pd.DataFrame:
    """Netatmo public stations (free developer account; tiles the box, API caps results)."""
    rows = []
    for lon0, lat0, lon1, lat1 in _tiles(bbox, n):
        r = session().get("https://api.netatmo.com/api/getpublicdata",
                          params={"lat_ne": lat1, "lon_ne": lon1, "lat_sw": lat0, "lon_sw": lon0,
                                  "required_data": "temperature", "filter": "false"},
                          headers={"Authorization": f"Bearer {token}"}, timeout=120)
        r.raise_for_status()
        for st in r.json().get("body", []):
            lon, lat = st["place"]["location"]
            rows.append({"source": "netatmo", "id": st["_id"], "lon": lon, "lat": lat,
                         "exposure": "outdoor", "has_temperature": True})
    return pd.DataFrame(rows).drop_duplicates("id") if rows else pd.DataFrame()


def citizen_station_density(stations: pd.DataFrame, cell_km: float = 2.0, bbox=JEDDAH_BBOX) -> dict:
    """The G3 decision numbers: usable outdoor temperature stations and grid coverage."""
    s = stations[(stations.has_temperature) & (stations.exposure.fillna("outdoor") != "indoor")]
    lon0, lat0, lon1, lat1 = bbox
    kx = cell_km / (111.32 * np.cos(np.radians(0.5 * (lat0 + lat1))))
    ky = cell_km / 110.57
    nx, ny = int(np.ceil((lon1 - lon0) / kx)), int(np.ceil((lat1 - lat0) / ky))
    i = ((s.lat - lat0) / ky).astype(int)
    j = ((s.lon - lon0) / kx).astype(int)
    occupied = len(set(zip(i, j)))
    return {"usable_stations": int(len(s)), "by_source": s.source.value_counts().to_dict(),
            "cells": nx * ny, "cells_with_station": occupied,
            "coverage": occupied / (nx * ny),
            "verdict": "crowdsourced network viable" if len(s) >= 30 and occupied / (nx * ny) > 0.15
            else "deploy 15-20 shielded loggers by LCZ (proposal fallback)"}


# --------------------------------------------------------------------------- WP4
APPEEARS = "https://appeears.earthdatacloud.nasa.gov/api"


def appeears_login(user: str, password: str) -> str:
    r = session().post(f"{APPEEARS}/login", auth=(user, password), timeout=120)
    r.raise_for_status()
    return r.json()["token"]


def appeears_ecostress_request(token: str, start: str, end: str, bbox=JEDDAH_BBOX,
                               product: str = "ECO_L2T_LSTE.002", layer: str = "LST",
                               name: str = "jeddah_ecostress_lst") -> str:
    """Submit an area request for ECOSTRESS LST (returns the task id)."""
    lon0, lat0, lon1, lat1 = bbox
    geo = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]}}]}
    task = {"task_type": "area", "task_name": name, "params": {
        "dates": [{"startDate": start, "endDate": end}],
        "layers": [{"product": product, "layer": layer}],
        "output": {"format": {"type": "geotiff"}, "projection": "geographic"},
        "geo": geo}}
    r = session().post(f"{APPEEARS}/task", json=task, headers={"Authorization": f"Bearer {token}"}, timeout=120)
    r.raise_for_status()
    return r.json()["task_id"]


# --------------------------------------------------------------------------- G6
def read_gba_lod1(path: Path | str, bbox=JEDDAH_BBOX) -> pd.DataFrame:
    """Read a downloaded GlobalBuildingAtlas LoD1 GeoJSON tile, clipped to ``bbox``.

    GBA (Zhu et al. 2025, ESSD) is distributed as 5 x 5 degree tiles from
    mediaTUM (doi:10.14459/2025mp1782307). Height property names have
    varied between releases, so the first numeric height-like field is used.
    """
    import shapely

    with open(path) as f:
        gj = json.load(f)
    feats = gj["features"]
    geoms = shapely.from_geojson([json.dumps(ft["geometry"]) for ft in feats])
    props = pd.DataFrame([ft.get("properties", {}) for ft in feats])
    hcol = next((c for c in props.columns if "height" in c.lower()), None)
    df = props.assign(geometry=shapely.to_wkb(geoms))
    if hcol:
        df["height"] = pd.to_numeric(props[hcol], errors="coerce")
    c = shapely.centroid(geoms)
    lon0, lat0, lon1, lat1 = bbox
    keep = (shapely.get_x(c) >= lon0) & (shapely.get_x(c) <= lon1) & (shapely.get_y(c) >= lat0) & (shapely.get_y(c) <= lat1)
    return df[keep].reset_index(drop=True)
