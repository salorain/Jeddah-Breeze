"""Building footprints (and heights where known) from Overture Maps.

Overture Maps Foundation releases a conflated global building layer (OSM,
Microsoft ML footprints, Google Open Buildings, Esri community data, ...) as
GeoParquet on AWS Open Data (``s3://overturemaps-us-west-2``, ODbL/CDLA).
It is non-governmental and needs no account.

The theme is ~512 files of ~0.5 GB each, spatially sorted. We read only the
Parquet footers (~1 s each), keep row groups whose bbox statistics intersect
the study area, and download just those row groups.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, UTM_EPSG
from .http import s3_list

BUCKET = "https://overturemaps-us-west-2.s3.amazonaws.com"
COLUMNS = ["id", "height", "num_floors", "min_height", "class", "subtype", "geometry", "sources"]


def latest_release() -> str:
    rel = [p["prefix"] for p in s3_list(BUCKET, "release/", delimiter="/") if "prefix" in p]
    return sorted(rel)[-1].rstrip("/").split("/")[-1]


def building_files(release: str) -> list[str]:
    prefix = f"release/{release}/theme=buildings/type=building/"
    return [f"{BUCKET}/{o['key']}" for o in s3_list(BUCKET, prefix) if o.get("key", "").endswith(".parquet")]


def _open(url: str):
    import fsspec
    fs = fsspec.filesystem("https", client_kwargs={"trust_env": True})
    return fs.open(url, "rb", block_size=1 << 20, cache_type="readahead")


def _row_group_boxes(url: str) -> list[tuple[int, float, float, float, float]]:
    import pyarrow.parquet as pq
    with _open(url) as f:
        md = pq.ParquetFile(f).metadata
    names = [md.schema.column(i).path for i in range(md.num_columns)]
    ci = {n: names.index(n) for n in ("bbox.xmin", "bbox.xmax", "bbox.ymin", "bbox.ymax")}
    out = []
    for rg in range(md.num_row_groups):
        r = md.row_group(rg)
        st = {n: r.column(i).statistics for n, i in ci.items()}
        if any(s is None or not s.has_min_max for s in st.values()):
            out.append((rg, -180.0, 180.0, -90.0, 90.0))
            continue
        out.append((rg, st["bbox.xmin"].min, st["bbox.xmax"].max, st["bbox.ymin"].min, st["bbox.ymax"].max))
    return out


def footer_index(release: str, cache_dir: Path | None = None, workers: int = 8) -> dict[str, list]:
    """Row-group bounding boxes for every building file (cached as JSON)."""
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "overture")
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"footer_index_{release}.json"
    if f.exists():
        return json.loads(f.read_text())
    files = building_files(release)
    with ThreadPoolExecutor(workers) as ex:
        boxes = list(ex.map(_row_group_boxes, files))
    idx = dict(zip(files, boxes))
    f.write_text(json.dumps(idx))
    return idx


def _intersects(box, bbox) -> bool:
    _, x0, x1, y0, y1 = box
    lon0, lat0, lon1, lat1 = bbox
    return not (x1 < lon0 or x0 > lon1 or y1 < lat0 or y0 > lat1)


def fetch_buildings(bbox: tuple[float, float, float, float], release: str | None = None,
                    cache_dir: Path | None = None, workers: int = 4) -> pd.DataFrame:
    """Buildings whose centroid falls in ``bbox`` (lon0, lat0, lon1, lat1).

    Returns a DataFrame with WKB geometry in UTM 37N (``geometry_utm``), the
    reported height / floors, and the contributing source datasets.
    """
    import pyarrow.parquet as pq

    release = release or latest_release()
    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "overture")
    tag = "_".join(f"{v:.3f}" for v in bbox)
    out_file = cache_dir / f"buildings_{release}_{tag}.parquet"
    if out_file.exists():
        return pd.read_parquet(out_file)

    idx = footer_index(release, cache_dir)
    jobs = [(url, [b[0] for b in boxes if _intersects(b, bbox)]) for url, boxes in idx.items()]
    jobs = [(u, rgs) for u, rgs in jobs if rgs]

    def read(job):
        url, rgs = job
        with _open(url) as f:
            t = pq.ParquetFile(f).read_row_groups(rgs, columns=COLUMNS + ["bbox"])
        return t.to_pandas()

    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(read, jobs))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS + ["bbox"])
    cx = df["bbox"].map(lambda b: 0.5 * (b["xmin"] + b["xmax"]))
    cy = df["bbox"].map(lambda b: 0.5 * (b["ymin"] + b["ymax"]))
    lon0, lat0, lon1, lat1 = bbox
    df = df[(cx >= lon0) & (cx <= lon1) & (cy >= lat0) & (cy <= lat1)].copy()
    df["source_datasets"] = df["sources"].map(
        lambda s: ";".join(sorted({x["dataset"] for x in s})) if s is not None else "")
    df = df.drop(columns=["sources", "bbox"])
    df["geometry_utm"] = _to_utm_wkb(df["geometry"].to_numpy())
    df = df.drop(columns=["geometry"])
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_file)
    return df


def _to_utm_wkb(wkb: np.ndarray) -> np.ndarray:
    import shapely
    from pyproj import Transformer

    geoms = shapely.from_wkb(wkb)
    tr = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    geoms = shapely.transform(geoms, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
    return shapely.to_wkb(geoms)
