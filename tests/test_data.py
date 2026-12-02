from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jvr.data import era5, gaps, gfs, isd, rasters

FIX = Path(__file__).parent / "fixtures"


def test_isd_parse_real_sample():
    raw = pd.read_csv(FIX / "isd_oejn_sample.csv", dtype=str)
    rep = isd.parse_frame(raw)
    hr = isd.to_hourly(rep)
    # 2023-01-01T00:00 has both SYNOP and METAR: one row, METAR wind, SYNOP pressure
    first = hr.loc["2023-01-01 00:00"]
    assert first.ws == pytest.approx(2.1)
    assert first.wd == pytest.approx(330)
    assert first.ta == pytest.approx(24.0)
    assert first.slp == pytest.approx(1016.0)
    assert hr.index.is_unique


def test_isd_calm_has_no_direction():
    w = isd.parse_wnd(pd.Series(["999,9,C,0000,1", "330,1,N,0021,1", "999,9,V,0031,1", "120,1,N,9999,9"]))
    assert w.calm.tolist() == [True, False, False, False]
    assert np.isnan(w.wd[0]) and w.ws[0] == 0.0
    assert w.wd[1] == 330 and w.ws[1] == pytest.approx(2.1)
    assert np.isnan(w.wd[2])          # variable direction
    assert np.isnan(w.ws[3])          # missing speed


def test_isd_bad_quality_rejected():
    assert np.isnan(isd.parse_signed(pd.Series(["+0325,3"]))[0])
    assert isd.parse_signed(pd.Series(["-0012,1"]))[0] == pytest.approx(-1.2)


def test_era5_grid_index_and_wind_convention():
    assert era5.grid_index(-90, -180) == (0, 0)
    assert era5.grid_index(21.5, 39.25) == (446, 877)
    ws, wd = era5.uv_to_speed_dir([3.0, 0.0], [0.0, -2.0])  # westerly, northerly
    assert wd[0] == pytest.approx(270) and wd[1] == pytest.approx(0)
    assert ws[0] == pytest.approx(3.0)


def test_gfs_idx_and_ranges():
    entries = gfs.parse_idx((FIX / "gfs_sample.idx").read_text())
    want = {("UGRD", "20 m above ground"), ("VGRD", "20 m above ground"), ("UGRD", "30 m above ground")}
    sel = [e for e in entries if (e.var, e.level) in want]
    groups = gfs.merge_ranges(sel)
    assert len(sel) == 3
    assert len(groups) == 1  # byte-adjacent messages coalesce into one request
    start, end, members = groups[0]
    assert start == sel[0].start and end == sel[-1].end


def test_gfs_profiles_drop_levels_below_ground():
    t = pd.Timestamp("2023-07-15 12:00")
    raw = pd.DataFrame([
        (t, "p", "HGT", "surface", 300.0), (t, "p", "PRES", "surface", 97000.0),
        (t, "p", "UGRD", "10 m above ground", 3.0), (t, "p", "VGRD", "10 m above ground", 0.0),
        (t, "p", "UGRD", "1000 mb", 9.0), (t, "p", "VGRD", "1000 mb", 9.0), (t, "p", "HGT", "1000 mb", 100.0),
        (t, "p", "UGRD", "850 mb", 4.0), (t, "p", "VGRD", "850 mb", 0.0), (t, "p", "HGT", "850 mb", 1500.0),
    ], columns=["time", "point", "var", "level", "value"])
    prof = gfs.to_profiles(raw)
    assert prof.z.tolist() == [10.0, 1200.0]  # 1000 hPa is underground at 970 hPa surface
    assert prof.wd.iloc[0] == pytest.approx(270)


def test_raster_tile_names():
    assert rasters.dem_tile_url(21, 39).endswith("Copernicus_DSM_COG_10_N21_00_E039_00_DEM.tif")
    assert rasters.worldcover_tile_url(21.5, 39.2).endswith("ESA_WorldCover_10m_2021_v200_N21E039_Map.tif")
    assert rasters.worldcover_tile_url(20.5, 38.2).endswith("_N18E036_Map.tif")


def _igra_line(press_pa, gph, temp10, wdir, wspd10):
    s = [" "] * 51
    def put(a, b, v):  # 1-based inclusive columns, right-aligned
        txt = str(v).rjust(b - a + 1)
        s[a - 1:b] = list(txt)
    put(1, 1, 2); put(2, 2, 0); put(4, 8, -9999); put(10, 15, press_pa); put(17, 21, gph)
    put(23, 27, temp10); put(29, 33, -9999); put(35, 39, -9999); put(41, 45, wdir); put(47, 51, wspd10)
    return "".join(s)


def test_igra2_parser_on_format_fixture():
    hdr = "#SAM00041024 2023 07 15 12 1100   12 ncdc-gts ncdc-gts  216800  391600"
    text = "\n".join([hdr, _igra_line(100000, 120, 312, 300, 65), _igra_line(85000, 1520, 265, -9999, -9999)])
    df = gaps.read_igra2(text)
    assert len(df) == 2
    assert df.time.iloc[0] == pd.Timestamp("2023-07-15 12:00")
    assert df.p_hpa.iloc[0] == pytest.approx(1000.0)
    assert df.t_c.iloc[0] == pytest.approx(31.2)
    assert df.wspd.iloc[0] == pytest.approx(6.5)
    assert np.isnan(df.wdir.iloc[1])


def test_igra_station_list_parser():
    # columns per the IGRA2 station-list format: ID 1-11, LAT 13-20, LON 22-30, ELEV 32-37,
    # NAME 42-71, FSTYEAR 73-76, LSTYEAR 78-81, NOBS 83-88
    line = (f"{'SAM00041024':11s} {21.68:8.4f} {39.15:9.4f} {12.0:6.1f}    "
            f"{'JEDDAH (KING ABDUL AZIZ)':30s} {1985:4d} {2026:4d} {14000:6d}")
    assert line[72:76] == "1985"
    st = gaps.parse_igra_station_list(line)
    assert st.id.iloc[0] == "SAM00041024" and st.first_year.iloc[0] == 1985 and st.last_year.iloc[0] == 2026


def test_wyoming_parser():
    html = """<h2>41024 OEJN Jeddah</h2><pre>
-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa     m      C      C      %    g/kg    deg   knot     K      K      K
-----------------------------------------------------------------------------
 1008.0     17   31.0   24.0     66  19.03    310      8  303.5  358.9  306.9
 1000.0     88   30.4   23.4     66  18.43    315     10  303.6  357.3  306.9
</pre>"""
    df = gaps.read_wyoming_text(html)
    assert list(df.HGHT) == [17, 88]
    assert df.wspd.iloc[1] == pytest.approx(5.14444, rel=1e-4)


def test_citizen_density_verdict():
    s = pd.DataFrame({"source": ["netatmo"] * 3, "id": [1, 2, 3], "lon": [39.1, 39.2, 39.3],
                      "lat": [21.5, 21.6, 21.7], "exposure": ["outdoor"] * 3, "has_temperature": [True] * 3})
    r = gaps.citizen_station_density(s)
    assert r["usable_stations"] == 3 and r["cells_with_station"] == 3
    assert "loggers" in r["verdict"]
