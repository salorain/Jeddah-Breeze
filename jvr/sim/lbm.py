"""Tier 1 microscale solver: 3D lattice-Boltzmann large-eddy simulation.

D3Q19 lattice, regularised BGK collision with a Smagorinsky sub-grid model
(Hou et al. 1996), halfway bounce-back on ground and buildings, equilibrium
velocity inlet carrying the standardised inflow profile, zero-gradient outlet,
specular free-slip lid and periodic lateral boundaries (an infinite city strip).

The same code runs the *built* case and the *reference* case (no buildings,
same floor, same inflow), and JVR is their ratio at pedestrian height. Using
an identical solver, mesh and inflow for both is the point: anything that is
not built form cancels.

This is a research-grade screening solver (laminar-plus-noise inflow, no
wall model, neutral stratification). It is adequate for ranking layouts and
for testing the metric; a regulated Tier 1 run would use a validated
code (e.g. PALM, OpenFOAM LES) with the same inflow table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover - numba is a hard requirement for speed only
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]
    prange = range

# D3Q19 lattice
C = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
], dtype=np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
OPP = np.array([int(np.where((C == -c).all(axis=1))[0][0]) for c in C], dtype=np.int64)
MIRZ = np.array([int(np.where((C == c * np.array([1, 1, -1])).all(axis=1))[0][0]) for c in C], dtype=np.int64)
CX = C[:, 0].copy()
CY = C[:, 1].copy()
CZ = C[:, 2].copy()


@njit(cache=True, inline="always")
def _feq(q, rho, ux, uy, uz, usq):
    cu = CX[q] * ux + CY[q] * uy + CZ[q] * uz
    return W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)


@njit(parallel=True, fastmath=True, cache=True)
def _step(f, fn, solid, uin, vin, win, tau0, lmix2, acc_u, acc_v, acc_w, acc_s, accumulate, floor_cd):
    nx, ny, nz = solid.shape
    for x in prange(nx):
        fl = np.empty(19)
        for y in range(ny):
            for z in range(nz):
                if solid[x, y, z]:
                    continue
                for q in range(19):
                    sx = x - CX[q]
                    sy = (y - CY[q]) % ny
                    sz = z - CZ[q]
                    if sz < 0:
                        if floor_cd <= 0.0:
                            fl[q] = f[OPP[q], x, y, z]  # ground: halfway bounce-back (no-slip)
                        else:
                            # ground: specular (free-slip); stress comes from the log-law drag below
                            qm = MIRZ[q]
                            if sx < 0:
                                u0 = uin[sy, 0]
                                v0 = vin[sy, 0]
                                fl[q] = _feq(q, 1.0, u0, v0, 0.0, u0 * u0 + v0 * v0)
                            elif sx >= nx:
                                fl[q] = f[qm, nx - 1, sy, 0]
                            elif solid[sx, sy, 0]:
                                fl[q] = f[OPP[q], x, y, z]
                            else:
                                fl[q] = f[qm, sx, sy, 0]
                    elif sz >= nz:
                        qm = MIRZ[q]  # lid: specular reflection
                        sx2 = min(max(sx, 0), nx - 1)
                        fl[q] = f[qm, sx2, sy, z]
                    elif sx < 0:
                        u0 = uin[sy, sz]
                        v0 = vin[sy, sz]
                        w0 = win[sy, sz]
                        fl[q] = _feq(q, 1.0, u0, v0, w0, u0 * u0 + v0 * v0 + w0 * w0)
                    elif sx >= nx:
                        fl[q] = f[q, nx - 1, sy, sz]  # zero-gradient outflow
                    elif solid[sx, sy, sz]:
                        fl[q] = f[OPP[q], x, y, z]  # building: halfway bounce-back
                    else:
                        fl[q] = f[q, sx, sy, sz]
                rho = 0.0
                jx = 0.0
                jy = 0.0
                jz = 0.0
                for q in range(19):
                    rho += fl[q]
                    jx += CX[q] * fl[q]
                    jy += CY[q] * fl[q]
                    jz += CZ[q] * fl[q]
                ux = jx / rho
                uy = jy / rho
                uz = jz / rho
                usq = ux * ux + uy * uy + uz * uz
                pxx = 0.0
                pyy = 0.0
                pzz = 0.0
                pxy = 0.0
                pxz = 0.0
                pyz = 0.0
                for q in range(19):
                    fne = fl[q] - _feq(q, rho, ux, uy, uz, usq)
                    pxx += CX[q] * CX[q] * fne
                    pyy += CY[q] * CY[q] * fne
                    pzz += CZ[q] * CZ[q] * fne
                    pxy += CX[q] * CY[q] * fne
                    pxz += CX[q] * CZ[q] * fne
                    pyz += CY[q] * CZ[q] * fne
                qn = np.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz))
                tau = 0.5 * (tau0 + np.sqrt(tau0 * tau0 + 18.0 * np.sqrt(2.0) * lmix2[x, y, z] * qn / rho))
                om = 1.0 - 1.0 / tau
                tr = (pxx + pyy + pzz) / 3.0
                # log-law surface drag in the first fluid layer (exact difference method)
                dux = 0.0
                duy = 0.0
                if floor_cd > 0.0 and z == 0:
                    uh = np.sqrt(ux * ux + uy * uy)
                    dux = -floor_cd * uh * ux
                    duy = -floor_cd * uh * uy
                usq2 = (ux + dux) ** 2 + (uy + duy) ** 2 + uz * uz
                for q in range(19):
                    # Q_q : Pi_neq with Q_ab = c_a c_b - delta_ab / 3 (regularised non-equilibrium part)
                    qp = (CX[q] * CX[q] * pxx + CY[q] * CY[q] * pyy + CZ[q] * CZ[q] * pzz
                          + 2.0 * (CX[q] * CY[q] * pxy + CX[q] * CZ[q] * pxz + CY[q] * CZ[q] * pyz)) - tr
                    fn[q, x, y, z] = (_feq(q, rho, ux + dux, uy + duy, uz, usq2) + om * 4.5 * W[q] * qp)
                ux += 0.5 * dux
                uy += 0.5 * duy
                if accumulate:
                    acc_u[x, y, z] += ux
                    acc_v[x, y, z] += uy
                    acc_w[x, y, z] += uz
                    acc_s[x, y, z] += np.sqrt(ux * ux + uy * uy)


@dataclass
class LBMResult:
    u: np.ndarray       # time-mean velocity components (lattice units), shape (nx, ny, nz)
    v: np.ndarray
    w: np.ndarray
    speed: np.ndarray   # time-mean horizontal speed |u_h| (what a pedestrian feels)
    solid: np.ndarray
    dx: float
    u_ref_lattice: float
    z_ref_m: float
    steps: int
    meta: dict = field(default_factory=dict)

    def level(self, z_m: float, field_: str = "speed") -> np.ndarray:
        """Field at height z_m above ground, linear between cell centres ((k+0.5) dx)."""
        a = getattr(self, field_)
        zc = (np.arange(a.shape[2]) + 0.5) * self.dx
        k = int(np.clip(np.searchsorted(zc, z_m) - 1, 0, a.shape[2] - 2))
        t = (z_m - zc[k]) / (zc[k + 1] - zc[k])
        out = (1 - t) * a[:, :, k] + t * a[:, :, k + 1]
        blocked = self.solid[:, :, k] | self.solid[:, :, k + 1]
        return np.where(blocked, np.nan, out)


def inflow_profile(nz: int, dx: float, u_ref: float, z_ref_m: float, alpha: float,
                   z_floor_m: float = 0.0) -> np.ndarray:
    z = (np.arange(nz) + 0.5) * dx
    return u_ref * (np.clip(z - z_floor_m, 0.5 * dx, None) / z_ref_m) ** alpha


def inflow_from_table(nz: int, dx: float, u_ref: float, z_ref_m: float, heights_m: np.ndarray,
                      ratios: np.ndarray) -> np.ndarray:
    """Lattice inflow from a standardised table of U(z)/U(z_ref) (log-z interpolation)."""
    z = (np.arange(nz) + 0.5) * dx
    h = np.asarray(heights_m, float)
    r = np.asarray(ratios, float)
    ok = np.isfinite(r) & (h > 0)
    return u_ref * np.interp(np.log(z), np.log(h[ok]), r[ok]) / np.interp(np.log(z_ref_m), np.log(h[ok]), r[ok])


def run(solid: np.ndarray, dx: float, *, alpha: float = 0.14, z_ref_m: float = 60.0,
        u_ref: float = 0.06, nu: float = 2e-4, cs: float = 0.16,
        flow_throughs_spinup: float = 1.5, flow_throughs_avg: float = 2.0,
        turbulence_intensity: float = 0.05, seed: int = 0, verbose: bool = False,
        profile: np.ndarray | None = None, crosswind_deg: float = 0.0,
        z0_floor_m: float | None = 0.03, near_wall_m: float = 20.0,
        wall_distance_mixing: bool = True) -> LBMResult:
    """Run to statistical steadiness and return time-mean fields.

    ``solid`` is a boolean array (nx, ny, nz) with x along the site's
    reference approach. ``profile`` (length nz, lattice units) overrides the
    power law. ``crosswind_deg`` turns the approach wind by that angle; the
    periodic lateral boundaries carry the cross-wind component, so oblique
    sectors need no rotated geometry.

    ``z0_floor_m``: the ground is free-slip with a log-law drag
    C_d = (kappa / ln(z1 / z0))^2 in the first fluid layer (z1 = dx/2), so the
    reference run carries the bare-desert surface layer of the counterfactual.
    ``None`` restores a plain no-slip bounce-back floor, which at street-scale
    resolution grossly under-predicts near-ground speed (kept for comparison).

    ``wall_distance_mixing``: limit the near-wall mixing length by the distance to
    the nearest building as well as the ground. Off reproduces the first Tier 1
    batch, whose height-only length over-damped flow through narrow openings.
    """
    nx, ny, nz = solid.shape
    prof = inflow_profile(nz, dx, u_ref, z_ref_m, alpha) if profile is None else np.asarray(profile, float)
    th = np.radians(crosswind_deg)
    uin = np.repeat((prof * np.cos(th))[None, :], ny, axis=0)
    vin = np.repeat((prof * np.sin(th))[None, :], ny, axis=0)
    win = np.zeros_like(uin)
    f = np.zeros((19, nx, ny, nz), dtype=np.float32)
    for q in range(19):
        cu = CX[q] * uin[None, :, :] + CY[q] * vin[None, :, :]
        usq = uin[None, :, :] ** 2 + vin[None, :, :] ** 2
        f[q] = (W[q] * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * usq)).astype(np.float32)
    f[:, solid] = 0.0
    fn = f.copy()
    tau0 = 0.5 + 3.0 * nu
    floor_cd = 0.0 if z0_floor_m is None else (0.4 / np.log(0.5 * dx / z0_floor_m)) ** 2
    # Mixing length (lattice units): Smagorinsky C_s*Delta aloft, Prandtl kappa*z near the
    # ground (blended out above ~near_wall_m), the usual hybrid fix for an under-resolved
    # surface layer. Without it the reference surface layer decays along the domain.
    # The Prandtl length is kappa times the distance to the *nearest* wall (ground or building),
    # so flow through narrow gaps, screens and lanes is not over-damped.
    zc = (np.arange(nz) + 0.5) * dx
    lmix2 = np.full((nx, ny, nz), cs * cs)
    if z0_floor_m is not None and near_wall_m > 0:
        d = np.broadcast_to(zc[None, None, :], (nx, ny, nz))
        if wall_distance_mixing and solid.any():
            from scipy import ndimage
            d = np.minimum(d, ndimage.distance_transform_edt(~solid) * dx - 0.5 * dx)
        l_near = 0.4 * np.clip(d, 0.5 * dx, None) * np.exp(-(zc[None, None, :] / near_wall_m) ** 2) / dx
        lmix2 = np.maximum(cs, l_near) ** 2
    t_flow = nx / u_ref
    n_spin = int(flow_throughs_spinup * t_flow)
    n_avg = int(flow_throughs_avg * t_flow)
    acc = [np.zeros((nx, ny, nz)) for _ in range(4)]
    rng = np.random.default_rng(seed)
    # AR(1) inlet perturbations, correlation time 0.05 flow-throughs, scaled by the local mean speed
    pu = np.zeros_like(uin)
    pv = np.zeros_like(uin)
    pw = np.zeros_like(uin)
    r = np.exp(-1.0 / max(1.0, 0.05 * t_flow))
    sig = turbulence_intensity * prof[None, :] * np.sqrt(1 - r * r)
    for it in range(n_spin + n_avg):
        if turbulence_intensity > 0:
            pu = r * pu + sig * rng.standard_normal(uin.shape)
            pv = r * pv + sig * rng.standard_normal(uin.shape)
            pw = r * pw + 0.5 * sig * rng.standard_normal(uin.shape)
        _step(f, fn, solid, uin + pu, vin + pv, win + pw, tau0, lmix2,
              acc[0], acc[1], acc[2], acc[3], it >= n_spin, floor_cd)
        f, fn = fn, f
        if verbose and it % 1000 == 0:
            print(f"  step {it}/{n_spin + n_avg}", flush=True)
        if it % 500 == 0 and not np.isfinite(f[0, nx // 2, ny // 2, nz - 1]):
            raise FloatingPointError(f"LBM diverged at step {it}")
    u, v, w, s = (a / max(n_avg, 1) for a in acc)
    for a in (u, v, w, s):
        a[solid] = np.nan
    return LBMResult(u=u, v=v, w=w, speed=s, solid=solid, dx=dx, u_ref_lattice=u_ref,
                     z_ref_m=z_ref_m, steps=n_spin + n_avg,
                     meta={"alpha": alpha, "nu": nu, "cs": cs, "tau0": tau0, "floor_cd": floor_cd,
                           "wall_distance_mixing": wall_distance_mixing,
                           "turbulence_intensity": turbulence_intensity})
