"""Mesoscale experiment: does the city move V_infinity? (proposal section 02)

Four 2D land-sea breeze runs that differ only in the urban patch (0-20 km
inland): bare desert (the JVR counterfactual), full city (roughness + heat),
roughness only, heat only. Two spin-up days, then one recorded day.

    python scripts/run_seabreeze.py

``run_one`` is reused by scripts/run_seabreeze_sensitivity.py (revision ensemble).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jvr.config import RESULTS_DIR  # noqa: E402
from jvr.sim import seabreeze2d as sb  # noqa: E402

SCENARIOS = {
    "desert": None,
    "city_full": sb.URBAN_FULL,
    "city_drag_only": sb.URBAN_DRAG_ONLY,
    "city_heat_only": sb.URBAN_HEAT_ONLY,
}
PROBES_KM = (-30.0, -5.0, 2.0, 6.0, 10.0, 14.0, 18.0, 25.0, 40.0)
# 25 m is the centre of the lowest model layer (no log-law extrapolation); 2 m and 10 m are
# log-law diagnostics below it, kept for continuity with the submitted analysis.
HEIGHTS = (2.0, 10.0, 25.0, 50.0, 100.0, 150.0, 300.0, 500.0, 1000.0)


def run_one(name: str, cfg: sb.Config, out: Path) -> float:
    """Spin up two days, record day 3 every 10 min at the probes, save ``out/name.npz``."""
    t0 = time.time()
    m = sb.SeaBreeze2D(cfg)
    m.run(48.0, record_every_s=3600 * 6)
    snaps = {}
    rec = {"t_h": [], **{f"u{int(h)}": [] for h in HEIGHTS}, **{f"v{int(h)}": [] for h in HEIGHTS}, "theta_sfc": []}
    idx = [int(np.argmin(np.abs(m.x / 1000 - p))) for p in PROBES_KM]
    for _ in range(24 * 6):  # 10-min records through day 3
        m.run(1 / 6, record_every_s=600)
        rec["t_h"].append(m.t / 3600.0)
        for h in HEIGHTS:
            u, v = m.wind_at(h)
            rec[f"u{int(h)}"].append(u[idx])
            rec[f"v{int(h)}"].append(v[idx])
        rec["theta_sfc"].append(m.th[idx, 0])
        hr = round(m.hour_ast() * 6) / 6
        if hr in (4.0, 15.0):
            snaps[int(hr)] = m.snapshot()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"{name}.npz", probes_km=np.array(PROBES_KM), heights=np.array(HEIGHTS),
        z0_probe=m.z0[idx], is_city_probe=m.is_city[idx], is_sea_probe=m.is_sea[idx],
        **{k: np.array(v) for k, v in rec.items()},
        **{f"snap{h}_{k}": v for h, s in snaps.items() for k, v in s.items() if isinstance(v, np.ndarray)})
    return time.time() - t0


def main() -> None:
    out = RESULTS_DIR / "seabreeze"
    for name, city in SCENARIOS.items():
        dt = run_one(name, sb.Config(city=city), out)
        print(f"{name}: {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
