"""Fetch ERA5 point series at the Jeddah transect points (Open-Meteo AWS mirror).

Output: data/processed/era5_<point>.parquet (hourly UTC)

    python scripts/fetch_era5_transect.py --years 2002 2021
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import DATA_DIR, TRANSECT_POINTS  # noqa: E402
from jvr.data import era5  # noqa: E402

VARS = ("temperature_2m", "dew_point_2m", "shortwave_radiation", "direct_radiation",
        "wind_u_component_10m", "wind_v_component_10m",
        "wind_u_component_100m", "wind_v_component_100m", "boundary_layer_height")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs=2, default=[2002, 2021])
    ap.add_argument("--points", nargs="+", default=list(TRANSECT_POINTS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    years = list(range(a.years[0], a.years[1] + 1))

    jobs = [(p, v, y) for p in a.points for v in VARS for y in years]

    def one(job):
        p, v, y = job
        lat, lon = TRANSECT_POINTS[p]
        era5.point_series(v, lat, lon, [y])

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))

    out_dir = DATA_DIR / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in a.points:
        lat, lon = TRANSECT_POINTS[p]
        df = era5.point_frame(lat, lon, years, VARS)
        df.to_parquet(out_dir / f"era5_{p}.parquet")
        print(p, df.shape, flush=True)


if __name__ == "__main__":
    main()
