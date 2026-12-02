import numpy as np
import pandas as pd
import pytest

from jvr.config import DAY, NIGHT, sector_edges
from jvr.met import refheight as rh
from jvr.met import thermal, weighting


def test_sector_edges_cover_circle_once():
    e = sector_edges()
    widths = [(b - a) % 360 for a, b in e]
    assert sum(widths) == pytest.approx(360)
    assert e[0] == (225, 240) and (315, 345) in e
    k = weighting.sector_index(np.arange(0, 360, 0.5), e)
    assert (k >= 0).all()


def test_in_sector_wraps_through_north():
    assert weighting.in_sector(np.array([350, 5, 180]), 340, 160).tolist() == [True, True, False]


def test_solar_noon_altitude_jeddah_june():
    # Jeddah solar noon on 21 June ~ 09:20 UTC, sun ~2 deg from zenith
    alt, _ = thermal.solar_position(pd.DatetimeIndex(["2023-06-21 09:20"]), 21.5, 39.2)
    assert 86 < alt[0] < 90


@pytest.mark.parametrize("alt", [20, 45, 70])
def test_solarcal_matches_pythermalcomfort(alt):
    from pythermalcomfort.models import solar_gain
    I = 700.0
    ghi = I * np.sin(np.radians(alt)) + 0.2 * I
    mine = float(thermal.delta_mrt(alt, ghi, I * np.sin(np.radians(alt)), floor_reflectance=0.6))
    ref = np.mean([solar_gain(sol_altitude=alt, sharp=s, sol_radiation_dir=I, sol_transmittance=1, f_svv=1,
                              f_bes=1, asw=0.7, posture="standing").delta_mrt for s in range(0, 181, 15)])
    assert mine == pytest.approx(ref, abs=1.0)


def test_delta_mrt_zero_at_night_and_shade_lower():
    assert thermal.delta_mrt(-5, 0, 0) == 0
    assert thermal.delta_mrt(60, 900, 700, shaded=True) < thermal.delta_mrt(60, 900, 700)


def test_utci_known_value():
    assert thermal.utci([35], [60], [3], [50])[0] == pytest.approx(40.9, abs=0.3)


def test_rh_from_dewpoint():
    assert thermal.rh_from_dewpoint(30.0, 30.0) == pytest.approx(100, abs=0.1)
    assert 40 < thermal.rh_from_dewpoint(30.0, 15.0) < 45


def _synthetic_hours():
    t = pd.date_range("2020-06-01", periods=24 * 30, freq="h")  # naive UTC
    ast_h = (t.hour + 3) % 24
    wd = np.where((ast_h >= 12) & (ast_h < 20), 300.0, 60.0)
    utci = np.where((ast_h >= 12) & (ast_h < 20), 40.0, 30.0)
    ta = np.where(ast_h < 7, 31.0, 35.0)
    return pd.DataFrame({"wd": wd, "calm": False, "utci": utci, "ta": ta}, index=t)


def test_direction_weights_put_all_day_weight_in_one_sector():
    w = weighting.direction_weights(_synthetic_hours(), DAY, "utci", 32.0)
    assert w.weight.sum() == pytest.approx(1.0)
    assert w.loc[w.weight.idxmax(), "sector"] == "300-315"
    assert w.weight.max() == pytest.approx(1.0)
    assert w.attrs["hours_in_window"] == 30 * 8


def test_night_weights_and_calms_reported_separately():
    df = _synthetic_hours()
    df.loc[df.index[:7], "calm"] = True
    df.loc[df.index[:7], "wd"] = np.nan
    w = weighting.direction_weights(df, NIGHT, "ta", 30.0)
    assert w.loc[w.weight.idxmax(), "sector"] == "45-75"
    assert w.attrs["calm_hours"] > 0


def _profiles(n_days=60, seed=0):
    """Synthetic profiles whose speed is most repeatable at 100 m."""
    rng = np.random.default_rng(seed)
    rows = []
    zs = rh.CV_HEIGHTS
    for d in range(n_days):
        t = pd.Timestamp("2023-06-01 12:00") + pd.Timedelta(days=d)
        for z in zs:
            noise = 0.05 + 0.5 * abs(np.log(z / 100.0)) / 4
            ws = 6.0 * (1 + noise * rng.standard_normal())
            rows.append((t, "p", z, ws, 0.0))  # u > 0: blowing from the west
    df = pd.DataFrame(rows, columns=["time", "point", "z", "u", "v"])
    df["ws"] = np.hypot(df.u, df.v)
    df["wd"] = (np.degrees(np.arctan2(-df.u, -df.v)) + 360) % 360
    return df


def test_reference_height_recovers_minimum_cv_level():
    mat = rh.daily_window_speeds(_profiles(), DAY, "p")
    r = rh.reference_height(mat, zmin=20, zmax=2000, n_boot=200)
    assert r.z_ref == pytest.approx(100.0)
    assert r.ci90[0] <= 100 <= r.ci90[1]


def test_plateau_top_is_at_or_above_minimum():
    mat = rh.daily_window_speeds(_profiles(), DAY, "p")
    z, ci = rh.plateau_top(mat, rel_tol=0.5, n_boot=50)
    assert z >= 100


def test_inflow_table_normalised_at_reference():
    t = rh.inflow_table(_profiles(), DAY, "p", z_ref=100.0, sectors=[(225, 315)], min_cases=5)
    assert t["r_100m"].iloc[0] == pytest.approx(1.0)
    assert t["r_2m"].iloc[0] < t["r_10m"].iloc[0]  # log layer imposed below the lowest level


def test_sector_centre_wraps():
    assert rh.sector_centre(345, 15) == pytest.approx(0.0)
    assert rh.sector_centre(225, 240) == pytest.approx(232.5)
