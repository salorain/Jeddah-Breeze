"""Vertical wind profiles from NOAA GFS 0.25 deg analyses (AWS Open Data).

Why GFS: the proposal's reference-height test (WP1) needs vertical structure in
both design windows. GFS analyses at 00Z and 12Z fall at 03:00 and 15:00 AST,
i.e. inside the night and day windows, and carry wind at 10, 20, 30, 40, 50,
80 and 100 m above ground plus the standard pressure levels. They assimilate
whatever radiosondes are exchanged on the GTS, so they are the best openly
available proxy while gap G2 (a Jeddah sounding record) is unresolved.

Each analysis is ~440 MB, but the companion ``.idx`` lists byte offsets per
field, so only the ~40 fields we need are fetched with HTTP range requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR
from .http import exists, get_range, get_text

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"

AGL_LEVELS = (10, 20, 30, 40, 50, 80, 100)
P_LEVELS = (1000, 975, 950, 925, 900, 850, 800, 750, 700)


def wanted_fields() -> list[tuple[str, str]]:
    f = []
    for z in AGL_LEVELS:
        f += [("UGRD", f"{z} m above ground"), ("VGRD", f"{z} m above ground")]
    for p in P_LEVELS:
        f += [(v, f"{p} mb") for v in ("UGRD", "VGRD", "HGT", "TMP")]
    f += [("HGT", "surface"), ("PRES", "surface"), ("TMP", "2 m above ground")]
    return f


@dataclass(frozen=True)
class IdxEntry:
    n: int
    start: int
    end: int | None
    var: str
    level: str


def parse_idx(text: str) -> list[IdxEntry]:
    rows = []
    for line in text.strip().splitlines():
        parts = line.split(":")
        if len(parts) < 5:
            continue
        rows.append((int(parts[0]), int(parts[1]), parts[3], parts[4]))
    out = []
    for k, (n, start, var, level) in enumerate(rows):
        end = rows[k + 1][1] if k + 1 < len(rows) else None
        out.append(IdxEntry(n, start, end, var, level))
    return out


def merge_ranges(entries: list[IdxEntry]) -> list[tuple[int, int, list[IdxEntry]]]:
    """Group byte-adjacent messages into single range requests."""
    entries = sorted(entries, key=lambda e: e.start)
    groups: list[tuple[int, int, list[IdxEntry]]] = []
    for e in entries:
        if e.end is None:
            raise ValueError("last message in file has no known end; not supported")
        if groups and groups[-1][1] == e.start:
            s, _, members = groups[-1]
            groups[-1] = (s, e.end, members + [e])
        else:
            groups.append((e.start, e.end, [e]))
    return groups


def analysis_url(t: pd.Timestamp, product: str = "pgrb2.0p25") -> str | None:
    d, h = t.strftime("%Y%m%d"), t.hour
    for sub in ("atmos/", ""):
        for kind in ("f000", "anl"):  # f000 also carries 10 m wind and 2 m T
            url = f"{BUCKET}/gfs.{d}/{h:02d}/{sub}gfs.t{h:02d}z.{product}.{kind}"
            if exists(url + ".idx"):
                return url
    return None


def grid_ij(lat: float, lon: float, res: float = 0.25) -> tuple[int, int]:
    return int(round((90.0 - lat) / res)), int(round((lon % 360.0) / res))


def extract(t: pd.Timestamp, points: dict[str, tuple[float, float]],
            fields: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Values of ``fields`` at ``points`` from the GFS analysis valid at ``t`` (UTC)."""
    import pygrib  # optional dependency

    url = analysis_url(t)
    if url is None:
        raise FileNotFoundError(f"no GFS analysis for {t}")
    idx = parse_idx(get_text(url + ".idx"))
    want = set(fields or wanted_fields())
    sel = [e for e in idx if (e.var, e.level) in want]
    ij = {name: grid_ij(*ll) for name, ll in points.items()}
    recs = []
    for start, end, members in merge_ranges(sel):
        blob = get_range(url, start, end)
        for e in members:
            msg = pygrib.fromstring(blob[e.start - start:e.end - start])
            vals = msg.values
            for name, (i, j) in ij.items():
                recs.append((t, name, e.var, e.level, float(vals[i, j])))
    return pd.DataFrame(recs, columns=["time", "point", "var", "level", "value"])


def to_profiles(raw: pd.DataFrame) -> pd.DataFrame:
    """Long table of (time, point, z_agl, u, v, ws, wd, T) from raw field values."""
    out = []
    for (t, pt), g in raw.groupby(["time", "point"]):
        v = {(r.var, r.level): r.value for r in g.itertuples()}
        zs = v.get(("HGT", "surface"), 0.0)
        ps = v.get(("PRES", "surface"), np.inf) / 100.0
        for z in AGL_LEVELS:
            u, w = v.get(("UGRD", f"{z} m above ground")), v.get(("VGRD", f"{z} m above ground"))
            if u is not None and w is not None:
                out.append((t, pt, float(z), u, w, np.nan))
        for p in P_LEVELS:
            if p > ps:
                continue  # level below ground
            h = v.get(("HGT", f"{p} mb"))
            u, w = v.get(("UGRD", f"{p} mb")), v.get(("VGRD", f"{p} mb"))
            if h is None or u is None or w is None:
                continue
            z = h - zs
            if z <= max(AGL_LEVELS):
                continue  # keep AGL levels as the near-surface truth
            out.append((t, pt, float(z), u, w, v.get(("TMP", f"{p} mb"), np.nan)))
    df = pd.DataFrame(out, columns=["time", "point", "z", "u", "v", "T"])
    df["ws"] = np.hypot(df.u, df.v)
    df["wd"] = (np.degrees(np.arctan2(-df.u, -df.v)) + 360.0) % 360.0
    return df.sort_values(["time", "point", "z"]).reset_index(drop=True)


def fetch_profiles(times, points: dict[str, tuple[float, float]], cache_dir: Path | None = None,
                   workers: int = 4) -> pd.DataFrame:
    """Fetch and cache profiles for many analysis times (parallel, resumable)."""
    from concurrent.futures import ThreadPoolExecutor

    cache_dir = Path(cache_dir or DATA_DIR / "raw" / "gfs")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(t):
        import time

        import requests

        f = cache_dir / f"gfs_{pd.Timestamp(t):%Y%m%d%H}.parquet"
        if f.exists():
            return pd.read_parquet(f)
        for attempt in range(6):  # connections reset mid-stream are not covered by the HTTP retry adapter
            try:
                raw = extract(pd.Timestamp(t), points)
                break
            except FileNotFoundError:
                return None
            except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.Timeout) as e:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
                print(f"retry {t}: {type(e).__name__}", flush=True)
        raw.to_parquet(f)
        return raw

    with ThreadPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(one, list(times)) if p is not None]
    if not parts:
        return pd.DataFrame()
    return to_profiles(pd.concat(parts, ignore_index=True))
