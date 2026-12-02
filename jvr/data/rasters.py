"""Open raster layers on AWS: Copernicus DEM GLO-30 and ESA WorldCover 10 m.

* Copernicus DEM GLO-30 (ESA / Airbus, free licence), ``s3://copernicus-dem-30m``,
  1x1 deg COG tiles. Used for the escarpment-to-coast terrain (gap G1 model).
* ESA WorldCover 2021 v200 (CC BY 4.0), ``s3://esa-worldcover``, 3x3 deg COG tiles.
  Used to place the coastline and to classify built / bare / water surfaces.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..config import DATA_DIR
from .http import download

DEM_BUCKET = "https://copernicus-dem-30m.s3.amazonaws.com"
WC_BUCKET = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"

# ESA WorldCover classes
WC_CLASSES = {
    10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare",
    70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss",
}


def _hemi(v: float, pos: str, neg: str, width: int) -> str:
    return f"{pos if v >= 0 else neg}{abs(int(v)):0{width}d}"


def dem_tile_url(lat: int, lon: int) -> str:
    name = f"Copernicus_DSM_COG_10_{_hemi(lat, 'N', 'S', 2)}_00_{_hemi(lon, 'E', 'W', 3)}_00_DEM"
    return f"{DEM_BUCKET}/{name}/{name}.tif"


def worldcover_tile_url(lat: int, lon: int) -> str:
    la, lo = 3 * math.floor(lat / 3), 3 * math.floor(lon / 3)
    return f"{WC_BUCKET}/v200/2021/map/ESA_WorldCover_10m_2021_v200_{_hemi(la, 'N', 'S', 2)}{_hemi(lo, 'E', 'W', 3)}_Map.tif"


def _tiles(bbox, step: int):
    lon0, lat0, lon1, lat1 = bbox
    for la in range(step * math.floor(lat0 / step), math.ceil(lat1), step):
        for lo in range(step * math.floor(lon0 / step), math.ceil(lon1), step):
            yield la, lo


def fetch_dem(bbox, cache_dir: Path | None = None) -> list[Path]:
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "dem")
    out = []
    for la, lo in _tiles(bbox, 1):
        url = dem_tile_url(la, lo)
        try:
            out.append(download(url, cache_dir / url.rsplit("/", 1)[-1]))
        except Exception:
            pass  # all-sea tiles do not exist in GLO-30
    return out


def fetch_worldcover(bbox, cache_dir: Path | None = None) -> list[Path]:
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "worldcover")
    out = []
    seen = set()
    for la, lo in _tiles(bbox, 1):
        url = worldcover_tile_url(la, lo)
        if url in seen:
            continue
        seen.add(url)
        out.append(download(url, cache_dir / url.rsplit("/", 1)[-1]))
    return out


def read_window(paths: list[Path], bbox, res_deg: float | None = None,
                resampling: str = "average") -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Mosaic ``paths`` and read ``bbox`` (lon0, lat0, lon1, lat1) into an array.

    Returns (array[row, col] north-up, (lon0, lat0, lon1, lat1)). ``res_deg``
    resamples; ``resampling`` is a rasterio Resampling name.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge

    srcs = [rasterio.open(p) for p in paths]
    try:
        kw = {"bounds": bbox}
        if res_deg:
            kw["res"] = (res_deg, res_deg)
            kw["resampling"] = getattr(Resampling, resampling)
        arr, transform = merge(srcs, **kw)
    finally:
        for s in srcs:
            s.close()
    a = arr[0].astype(float)
    lon0 = transform.c
    lat1 = transform.f
    lon1 = lon0 + transform.a * a.shape[1]
    lat0 = lat1 + transform.e * a.shape[0]
    return a, (lon0, lat0, lon1, lat1)


def transect(arr: np.ndarray, extent, lat: float, lon0: float, lon1: float, n: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Sample a W-E line at ``lat`` (nearest pixel). Returns (lon, value)."""
    e_lon0, e_lat0, e_lon1, e_lat1 = extent
    ny, nx = arr.shape
    lons = np.linspace(lon0, lon1, n)
    cols = np.clip(((lons - e_lon0) / (e_lon1 - e_lon0) * nx).astype(int), 0, nx - 1)
    row = int(np.clip((e_lat1 - lat) / (e_lat1 - e_lat0) * ny, 0, ny - 1))
    return lons, arr[row, cols]
