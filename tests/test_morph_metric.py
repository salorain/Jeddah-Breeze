import numpy as np
import pandas as pd
import pytest
import shapely

from jvr.metric import jvr as J
from jvr.morph import heights as H
from jvr.morph import morphometrics as M
from jvr.sim import layouts as L


def test_projected_width_of_rectangle():
    g = np.array([shapely.box(0, 0, 40, 10)])  # 40 m E-W, 10 m N-S
    assert M.projected_widths(g, 270.0)[0] == pytest.approx(10.0)  # westerly sees the N-S extent
    assert M.projected_widths(g, 0.0)[0] == pytest.approx(40.0)    # northerly sees the E-W extent
    assert M.projected_widths(g, 315.0)[0] == pytest.approx((40 + 10) / np.sqrt(2))


def test_grid_morphometrics_single_building():
    grid = M.Grid(0, 0, 100, 2, 1)
    g = np.array([shapely.box(10, 10, 30, 30)])  # 400 m2, in cell (0, 0)
    m = M.grid_morphometrics(g, np.array([12.0]), grid, thetas=(270.0,))
    assert m.lambda_p[0, 0] == pytest.approx(0.04)
    assert m.lambda_f[270.0][0, 0] == pytest.approx(12 * 20 / 1e4)
    assert m.h_mean[0, 0] == pytest.approx(12)
    assert m.lambda_p[0, 1] == 0
    z0, zd = m.z0_zd(270.0)
    assert 0 < zd[0, 0] < 12 and 0 < z0[0, 0] < 12


def test_plan_area_split_across_cells():
    grid = M.Grid(0, 0, 100, 2, 1)
    g = np.array([shapely.box(90, 0, 110, 10)])
    m = M.grid_morphometrics(g, np.array([10.0]), grid, thetas=(270.0,))
    assert m.lambda_p[0, 0] == pytest.approx(m.lambda_p[0, 1]) == pytest.approx(0.01)


def test_accumulated_cost_prefers_cheap_route():
    cost = np.ones((5, 5))
    cost[:, 2] = 100
    cost[4, 2] = 1  # a gap in the wall at the bottom row
    src = np.zeros((5, 5), bool)
    src[:, 0] = True
    acc = M.accumulated_cost(cost, src)
    assert acc[4, 4] < acc[0, 4]


def test_heights_imputation_and_validation():
    df = pd.DataFrame({"height": [np.nan, 30.0, np.nan], "num_floors": [2, np.nan, np.nan]})
    area = np.array([200.0, 900.0, 200.0])
    h = H.impute(df, area, np.array([np.nan, 25.0, 8.0]), correction=(0.0, 1.0),
                 medians=np.full(len(H.AREA_CLASSES) - 1, 7.0))
    assert h.h.tolist() == [pytest.approx(6.6), 30.0, 8.0]
    assert h.h_source.tolist() == ["osm", "osm", "ndsm"]
    v = H.validate(np.array([5.0, 10.0, 40.0]), np.array([6.0, 8.0, 40.0]))
    assert v.set_index("height_class").loc["0-8 m", "bias_m"] == pytest.approx(1.0)


def test_ndsm_removes_ground_slope():
    y, x = np.mgrid[0:60, 0:60]
    dsm = 0.5 * x.astype(float)
    dsm[30:33, 30:33] += 20.0  # a 3x3 px building on a slope
    nd = H.ndsm(dsm, window_px=11, smooth_px=0.5)
    assert nd[31, 31] > 15
    assert np.median(nd) < 1.0


def test_jvr_field_and_masks():
    r = J.jvr_field(np.array([1.0, 2.0, np.nan]), np.array([2.0, 0.0, 1.0]))
    assert r[0] == 0.5 and np.isnan(r[1]) and np.isnan(r[2])
    perim, local = J.test_point_masks((160, 80), 2.0, (80.0, 240.0))
    assert local.sum() > perim.sum() > 0


def test_assess_reports_continuous_scores_without_thresholds():
    sec = pd.DataFrame({"sector": ["a", "b"], "jvr_local": [1.0, 0.5]})
    w = pd.DataFrame({"sector": ["a", "b"], "weight": [0.5, 0.5]})
    out = J.assess(sec, w, sec.assign(jvr_local=[1.0, 1.0]), w)
    assert out["day"]["jvr"] == pytest.approx(0.75)
    assert out["night"]["jvr"] == pytest.approx(1.0)
    assert "pass" not in out and "pass_floor" not in out["day"]


def test_assess_requires_both_windows_when_thresholds_are_given():
    from jvr.config import THRESHOLDS
    sec = pd.DataFrame({"sector": ["a", "b"], "jvr_local": [1.0, 0.5]})
    w = pd.DataFrame({"sector": ["a", "b"], "weight": [0.5, 0.5]})
    out = J.assess(sec, w, sec.assign(jvr_local=[1.0, 1.0]), w, thr=THRESHOLDS)
    assert not out["day"]["pass_floor"] and out["night"]["pass_floor"]
    assert out["pass"] is False


def test_assess_reports_unsimulated_weight():
    sec = pd.DataFrame({"sector": ["a", "b"], "jvr_local": [0.9, np.nan]})
    w = pd.DataFrame({"sector": ["a", "b"], "weight": [0.7, 0.3]})
    out = J.assess(sec, w, None, None)
    assert out["day"]["weight_covered"] == pytest.approx(0.7)
    assert out["day"]["jvr"] == pytest.approx(0.9)


def test_layout_families_hold_volume():
    wall = L.coastal_wall()
    assert L.permeable_towers(wall.volume).volume == pytest.approx(wall.volume)
    assert L.aligned_slabs(wall.volume).volume == pytest.approx(wall.volume)
    vols = {lay.name: L.voxel_morphometrics(L.rasterize(lay, 2.0, 160, 80, 48), 2.0)["built_volume_m3"]
            for lay in (L.grid_blocks(), L.grid_blocks(heights="stepped_up"), L.grid_blocks(heights="stepped_down"))}
    assert len({round(v) for v in vols.values()}) == 1


def test_lift_up_opens_ground_but_keeps_mass():
    a = L.voxel_morphometrics(L.rasterize(L.podium_tower(), 2.0, 160, 80, 48), 2.0)
    b = L.voxel_morphometrics(L.rasterize(L.podium_tower(lift_up=6.0), 2.0, 160, 80, 48), 2.0)
    assert b["lambda_p_ground"] < 0.1 < a["lambda_p_ground"]
    assert b["built_volume_m3"] == pytest.approx(a["built_volume_m3"], rel=0.05)


def test_rasterize_rounds_half_up():
    lay = L.Layout("t", [L.Box(0, 0, 4, 4, 9.0)])
    s = L.rasterize(lay, 2.0, 4, 4, 8)
    assert s[:, :, 4].any() and not s[:, :, 5].any()  # 9 m -> 5 cells (10 m)
