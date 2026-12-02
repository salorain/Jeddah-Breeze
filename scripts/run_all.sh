#!/usr/bin/env bash
# Reproduce every result (written to results/) from public data. Downloads are cached in data/.
# Rough wall-clock on 4 cores: fetch ~40 min, analysis ~10 min, simulations ~3 h.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

# 1. data (all public, non-governmental access; see README "Data")
$PY scripts/fetch_era5_transect.py --years 2002 2021
$PY scripts/fetch_gfs_profiles.py --years 2021 2022 2023 2024 2025  # 2023-24 published, 2021-25 revision
$PY - <<'EOF'
import sys; sys.path.insert(0, ".")
from jvr.data import isd, overture, rasters
from jvr.config import OEJN, JEDDAH_BBOX, OVERTURE_RELEASE
isd.load_station(OEJN, range(1983, 2026))
overture.fetch_buildings(JEDDAH_BBOX, release=OVERTURE_RELEASE)
rasters.fetch_dem((38.9, 21.0, 40.6, 22.0)); rasters.fetch_worldcover(JEDDAH_BBOX)
EOF

# 2. WP1 climatology, weights, reference height, inflow tables
$PY scripts/analyse_climatology.py
# 3. Tier 0 city-wide screening + G6 height errors
$PY scripts/run_tier0.py
# 4. simulations
$PY scripts/run_seabreeze.py && $PY scripts/analyse_seabreeze.py
$PY scripts/run_drainage.py
$PY scripts/run_tier1.py && $PY scripts/run_tier1.py --set solutions
$PY scripts/run_wall_porosity.py
$PY scripts/analyse_tier1.py
# 5. revision analyses (reviewers of UCLIM-D-26-04278); the 1 m runs take ~4 h on 4 cores
if [ "${REVISION:-1}" = "1" ]; then
  $PY scripts/analyse_revision_climatology.py
  $PY scripts/run_tier0_towers.py
  $PY scripts/run_seabreeze_sensitivity.py --workers 4 && $PY scripts/analyse_seabreeze_sensitivity.py
  $PY scripts/run_drainage_sensitivity.py
  $PY scripts/run_tier1.py --angles 60 --set all --out-dir tier1_60deg --scale-oblique \
      --only coastal_wall permeable_towers aligned_slabs villas_solid_walls villas_porous_walls grid \
             al_balad_analogue coastal_wall_lifted permeable_towers_lifted neo_balad_aligned
  for lay in coastal_wall villas_porous_walls villas_solid_walls al_balad_analogue aligned_slabs; do
    $PY scripts/run_tier1.py --dx 1 --angles 0 --set all --out-dir tier1_dx1 --only $lay
    cp results/tier1_dx1/summary.csv results/tier1_dx1/summary_$lay.csv
  done
  $PY scripts/run_benchmark_cube.py
  $PY scripts/analyse_tier1_robustness.py && $PY scripts/analyse_tier1.py
fi
# 6. tests
$PY -m pytest -q
