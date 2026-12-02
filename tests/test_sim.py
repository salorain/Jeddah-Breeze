"""Short physical sanity runs of the three solvers (seconds each)."""
import numpy as np
import pytest

from jvr.sim import drainage as D
from jvr.sim import lbm
from jvr.sim import seabreeze2d as sb


def test_lbm_reference_keeps_surface_layer_and_block_makes_wake():
    dx, nx, ny, nz = 2.0, 64, 16, 24
    hs = np.array([2, 5, 10, 20, 50.0])
    prof = lbm.inflow_from_table(nz, dx, 0.08, 46.0, hs, np.log(hs / 0.03) / np.log(46 / 0.03))
    empty = np.zeros((nx, ny, nz), bool)
    ref = lbm.run(empty, dx, profile=prof, u_ref=0.08, flow_throughs_spinup=0.6, flow_throughs_avg=0.4,
                  turbulence_intensity=0.0)
    u2, u10 = np.nanmean(ref.level(2.0)[40:50]), np.nanmean(ref.level(10.0)[40:50])
    assert 0.6 < u2 / u10 < 0.85  # log law over z0 = 0.03 m gives 0.72
    solid = empty.copy()
    solid[24:28, 4:12, :6] = True
    b = lbm.run(solid, dx, profile=prof, u_ref=0.08, flow_throughs_spinup=0.6, flow_throughs_avg=0.4,
                turbulence_intensity=0.0)
    wake = np.nanmean(b.level(2.0)[29:34, 6:10]) / np.nanmean(ref.level(2.0)[29:34, 6:10])
    assert wake < 0.6
    assert np.isfinite(b.speed[~solid]).all()


def test_drainage_flows_downslope_and_conserves_without_sources():
    ny, nx, dx = 10, 40, 500.0
    z = np.tile(0.005 * np.arange(nx) * dx, (ny, 1))
    zero = np.zeros((ny, nx))
    sea = np.zeros((ny, nx), bool)
    T = D.Terrain(z=z, dx=dx, dy=dx, sea=sea, urban_frac=zero, lambda_f=zero, lambda_p=zero, h_bldg=zero)
    m = D.ColdAirModel(T)
    m.run(2.0)
    u, _ = m.velocities()
    assert (u[:, 5:-5] < 0).all()  # westward, i.e. downhill toward the coast
    assert 0 < np.median(m.deficit()) < 15


def test_drainage_wall_dams_flow():
    ny, nx, dx = 10, 40, 500.0
    z = np.tile(0.005 * np.arange(nx) * dx, (ny, 1))
    zero = np.zeros((ny, nx))
    sea = np.zeros((ny, nx), bool)
    sea[:, :3] = True
    base = dict(z=z, dx=dx, dy=dx, sea=sea, urban_frac=zero, lambda_f=zero, lambda_p=zero, h_bldg=zero)
    open_ = D.ColdAirModel(D.Terrain(**base)).run(3.0)
    wall = np.zeros((ny, nx), bool)
    wall[:, 6] = True
    dam = D.ColdAirModel(D.Terrain(**base, wall=wall, wall_h=np.full((ny, nx), 500.0))).run(3.0)
    # what still reaches the sea is cold air made between the wall and the shore
    assert abs(dam.hu[:, 4]).sum() < 0.2 * abs(open_.hu[:, 4]).sum()
    assert dam.h[:, 8].mean() > open_.h[:, 8].mean()  # cold air pools behind the wall


@pytest.mark.slow
def test_seabreeze_turns_onshore_in_afternoon():
    m = sb.SeaBreeze2D(sb.Config(x0_km=-80, x1_km=80, dx=2000.0, ztop=3000.0))
    rec = m.run(16.0, record_every_s=3600)  # midnight -> 16:00 AST
    i_coast = rec["probes_km"].index(2.0)
    assert rec["u10"][-1][i_coast] > 2.0      # onshore sea breeze at 16:00
    assert np.isfinite(rec["theta_sfc"]).all()
