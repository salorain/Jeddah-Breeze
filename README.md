# Jeddah Breeze: the Jeddah Velocity Ratio (JVR)

Code for computing the Jeddah Velocity Ratio, a pedestrian-level ventilation metric for a
sea-breeze city, from open data and idealized models.

```
JVR(theta, w) = V_p^built(2 m; theta, w) / V_p^ref(2 m; theta, w)
```

Both speeds are time means at the same point under the same inflow. The reference replaces the
site with bare desert (z0 = 0.03 m, no buildings, no anthropogenic heat). Sector ratios are
combined with heat-stress weights, separately for a day window and a night window, and are
reported together with a through-flow ratio R_u (time-mean along-wind velocity over the
reference) that flags reversed flow. No pass/fail threshold is applied.

This repository holds the code only. Model output, figures and manuscript files are not included;
the scripts below regenerate the output locally in `results/`.

## Layout

| Path | Contents |
|---|---|
| `jvr/data/` | Fetchers for NOAA ISD, ERA5 (Open-Meteo), GFS analyses, Overture buildings, Copernicus DEM and ESA WorldCover |
| `jvr/met/` | UTCI and heat-stress sector weights, reference-height analysis |
| `jvr/morph/` | Building heights and morphometrics (λP, λF, z0) for the city-wide screen |
| `jvr/metric/` | The JVR, the through-flow ratio and window aggregation |
| `jvr/sim/` | D3Q19 lattice-Boltzmann LES (`lbm.py`), urban-form archetypes (`layouts.py`), 2D land–sea breeze model (`seabreeze2d.py`), single-layer cold-air drainage model (`drainage.py`) |
| `jvr/config.py` | Station, transect, bounding box and time windows (the only Jeddah-specific file) |
| `scripts/` | Fetch, analysis and simulation entry points; `run_all.sh` runs everything |
| `tests/` | Unit tests (`pytest`) |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data,dev]"
```

Python 3.10 or newer. The simulations use `numba`; set `NUMBA_NUM_THREADS` to the number of cores.

## Reproduce

```bash
bash scripts/run_all.sh
```

Roughly 40 min of downloads (cached in `data/`), 10 min of analysis and several hours of
simulation on 4 cores; the 1 m lattice-Boltzmann runs take about 1.5 h each. Individual steps:

```bash
python scripts/analyse_climatology.py          # weights, reference height, inflow tables
python scripts/run_tier0.py                    # city-wide morphometric screen
python scripts/run_seabreeze.py && python scripts/analyse_seabreeze.py
python scripts/run_drainage.py
python scripts/run_tier1.py                    # archetypes, 2 m grid
python scripts/analyse_tier1.py
```

Sensitivity tests: `analyse_revision_climatology.py`, `run_tier0_towers.py`,
`run_seabreeze_sensitivity.py`, `run_drainage_sensitivity.py`, `run_benchmark_cube.py`,
`analyse_tier1_robustness.py`, and `run_tier1.py` with `--angles 60 --scale-oblique` or `--dx 1`.

## Other coastal cities

Only `jvr/config.py` is specific to Jeddah. Change the ISD station (`OEJN`), `TRANSECT_POINTS`,
`JEDDAH_BBOX` and `COAST_NORMAL_DEG`, and the fetchers and analyses run unchanged.

## Data sources

All inputs are public and need no institutional access.

| Layer | Source | Licence |
|---|---|---|
| Hourly station observations | NOAA ISD (`s3://noaa-global-hourly-pds`) | NOAA open data |
| ERA5 hourly | ECMWF/C3S via Open-Meteo (`s3://openmeteo`) | CC BY 4.0 |
| GFS 0.25° analyses | NOAA (`s3://noaa-gfs-bdp-pds`) | NOAA open data |
| Building footprints | Overture Maps (`s3://overturemaps-us-west-2`) | ODbL / CDLA |
| Terrain and surface model | Copernicus GLO-30 (`s3://copernicus-dem-30m`) | Copernicus DEM licence |
| Land cover | ESA WorldCover 2021 (`s3://esa-worldcover`) | CC BY 4.0 |

## Limitations

- The lattice-Boltzmann model is research grade (neutral stratification, laminar-plus-noise
  inflow, log-law floor, periodic lateral boundaries). It ranks layouts; it is not a validated
  compliance tool.
- The 2D sea-breeze model has flat terrain and no moisture, and its urban heat flux is an assumption.
- The drainage model's cold-air production and urban heat release are not calibrated with local data.
- Most building heights are area-class medians; tall towers come from OpenStreetMap tags only.
