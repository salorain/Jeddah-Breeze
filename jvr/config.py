"""Site constants, design windows and sector definitions for the Jeddah Velocity Ratio.

Everything a planning officer would need to reproduce a number lives here, so a
change of threshold or window is a one-line, reviewable diff.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("JVR_DATA_DIR", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("JVR_RESULTS_DIR", REPO_ROOT / "results"))

# Arabia Standard Time is UTC+3 with no daylight saving.
AST_OFFSET_H = 3

# Metric CRS for Jeddah: UTM zone 37N.
UTM_EPSG = 32637


@dataclass(frozen=True)
class Station:
    name: str
    icao: str
    usaf: str
    wban: str
    wmo: str
    lat: float
    lon: float
    elev_m: float

    @property
    def isd_id(self) -> str:
        return f"{self.usaf}{self.wban}"


OEJN = Station(
    name="Jeddah King Abdulaziz Intl",
    icao="OEJN",
    usaf="410240",
    wban="99999",
    wmo="41024",
    lat=21.680,
    lon=39.157,
    elev_m=14.6,
)

# Points along a west-east transect through Jeddah at ~21.5 N, used for the
# reanalysis breeze climatology and as upwind boundaries for each design window.
TRANSECT_POINTS: dict[str, tuple[float, float]] = {
    "offshore_30km": (21.50, 38.90),
    "coast": (21.50, 39.15),
    "al_balad": (21.49, 39.19),
    "city_east": (21.50, 39.30),
    "inland_25km": (21.50, 39.45),
    "foothills": (21.45, 39.70),
    "escarpment": (21.35, 40.20),
}

# Study area (lon_min, lat_min, lon_max, lat_max) covering Jeddah from
# Al-Khumra in the south to Obhur in the north.
JEDDAH_BBOX = (39.05, 21.30, 39.35, 21.85)

# Overture Maps release used in the paper. Pinned so that Tier 0 and the drainage model are
# reproducible: newer releases add footprints (e.g. 335,906 instead of 314,031 in 2026-11-18.0).
OVERTURE_RELEASE = "2026-09-23.1"

# Smaller box used for demonstrations in this repository (central Jeddah incl. Al-Balad).
CENTRAL_BBOX = (39.12, 21.45, 39.26, 21.60)


@dataclass(frozen=True)
class DesignWindow:
    """A design window: which hours, which months, which sectors, how weighted."""

    name: str
    hours_ast: tuple[int, ...]
    months: tuple[int, ...]
    sectors: tuple[tuple[float, float], ...]  # (from_deg, to_deg) clockwise, meteorological "from"
    weighting: str  # "utci" or "ta"
    threshold_c: float


SUMMER = (5, 6, 7, 8, 9)

# The Jeddah coastline trends roughly NNW-SSE (~340/160 deg), so the seaward
# normal points ~250 deg. Onshore = any wind whose "from" direction lies within
# 90 deg of that normal; offshore (land breeze, escarpment drainage) is the rest.
COAST_NORMAL_DEG = 250.0
ONSHORE_BAND = ((COAST_NORMAL_DEG - 90.0) % 360.0, (COAST_NORMAL_DEG + 90.0) % 360.0)
OFFSHORE_BAND = (ONSHORE_BAND[1], ONSHORE_BAND[0])  # wraps through north and east

DAY = DesignWindow(
    name="day",
    hours_ast=tuple(range(12, 20)),  # 12:00-19:59 AST
    months=SUMMER,
    sectors=(ONSHORE_BAND,),
    weighting="utci",
    threshold_c=32.0,  # UTCI strong-heat-stress threshold
)

# T*night is gap G5. Without Ministry of Health data the default is a
# percentile of the local summer nocturnal temperature distribution (see
# jvr.met.weighting.provisional_night_threshold); this constant is only used
# when a caller asks for a fixed value.
#
# Revision (reviewers R1.2, R2.3): 54% of hot-night exceedance at OEJN occurs with onshore
# wind and 17% in calms, so the night window is weighted over all non-calm directions; calms
# are reported separately, and the offshore half-plane is kept as a diagnostic subset
# (NIGHT_OFFSHORE) for land-breeze and drainage conditions.
ALL_DIRECTIONS = (0.0, 360.0)
NIGHT = DesignWindow(
    name="night",
    hours_ast=tuple(range(0, 7)),  # 00:00-06:59 AST
    months=SUMMER,
    sectors=(ALL_DIRECTIONS,),
    weighting="ta",
    threshold_c=30.0,
)
NIGHT_OFFSHORE = DesignWindow(
    name="night_offshore",
    hours_ast=NIGHT.hours_ast,
    months=SUMMER,
    sectors=(OFFSHORE_BAND,),
    weighting="ta",
    threshold_c=30.0,
)

WINDOWS = {"day": DAY, "night": NIGHT}


def sector_edges(fine: float = 15.0, coarse: float = 30.0,
                 fine_band: tuple[float, float] = (225.0, 315.0)) -> list[tuple[float, float]]:
    """Sector bins: `fine` degrees across the onshore band and `coarse` elsewhere.

    Returns a list of (start, end) pairs covering 0-360 exactly once, clockwise.
    The default reproduces the proposal: 15 deg over 225-315, 30 deg elsewhere.
    """
    lo, hi = fine_band
    bins: list[tuple[float, float]] = []
    a = lo
    while a < hi - 1e-9:
        bins.append((a, min(a + fine, hi)))
        a += fine
    span = (lo - hi) % 360.0 or 360.0
    n = max(1, round(span / coarse))
    step = span / n
    a = hi
    for _ in range(n):
        bins.append((a % 360.0, (a + step) % 360.0))
        a += step
    return bins


@dataclass(frozen=True)
class Thresholds:
    """Illustrative JVR marks from the proposal. Not used to classify layouts (reviewer R2.7):
    they have no comfort, health or field basis yet, and a ceiling has no clear basis in ventilation."""

    floor: float = 0.85
    ceiling: float = 1.30


THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class ReferenceSurface:
    """The counterfactual surface: bare desert, no buildings, no anthropogenic heat."""

    z0_m: float = 0.03
    displacement_m: float = 0.0
    anthropogenic_heat_w_m2: float = 0.0


REFERENCE_SURFACE = ReferenceSurface()


@dataclass(frozen=True)
class GridSpec:
    """Tier 0 analysis grid."""

    cell_m: float = 100.0
    epsg: int = UTM_EPSG
    extra: dict = field(default_factory=dict)


TIER0_GRID = GridSpec()
