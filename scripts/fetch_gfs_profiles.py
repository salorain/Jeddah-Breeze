"""Fetch GFS analysis wind profiles over the Jeddah transect for the design windows.

00Z and 12Z analyses fall at 03:00 and 15:00 AST, inside the night and day
windows. Output: data/processed/gfs_profiles.parquet

    python scripts/fetch_gfs_profiles.py --years 2023 2024 --months 5 6 7 8 9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import DATA_DIR, TRANSECT_POINTS  # noqa: E402
from jvr.data import gfs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", type=int, nargs="+", default=[2023, 2024])
    ap.add_argument("--months", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--cycles", type=int, nargs="+", default=[0, 12])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    days = [d for y in a.years for d in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
            if d.month in a.months]
    times = [d + pd.Timedelta(hours=c) for d in days for c in a.cycles]
    print(f"{len(times)} analysis times", flush=True)
    prof = gfs.fetch_profiles(times, TRANSECT_POINTS, workers=a.workers)
    out = DATA_DIR / "processed" / "gfs_profiles.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    prof.to_parquet(out)
    print(f"wrote {out} ({len(prof)} rows, {prof.time.nunique()} times)")


if __name__ == "__main__":
    main()
