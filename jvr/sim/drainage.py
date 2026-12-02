"""Nocturnal cold-air drainage: a single-layer model in the KLAM_21 family (gap G1).

KLAM_21 (Deutscher Wetterdienst) treats the nocturnal cold-air layer as a
shallow, dense fluid with depth h and vertically integrated heat deficit E,
driven downslope by its own buoyancy deficit and retarded by surface and
building drag. This module solves the same physical system:

    dh/dt  + div(h u)          = 0
    d(hu)/dt + div(h u u)      = -d/dx(g' h^2 / 2) - g' h dz_s/dx + f h v - drag
    d(hv)/dt + div(h v u)      = -d/dy(g' h^2 / 2) - g' h dz_s/dy - f h u - drag
    dE/dt  + div(E u)          = Q_cool / (rho c_p) + Gamma h (u . grad z_s)

with g' = g E / (theta_0 h) (reduced gravity from the mean deficit E/h).
The Gamma term is adiabatic warming relative to the stable ambient air as
the layer descends (the buoyancy-advection balance of Prandtl's katabatic
model); without it flow on steep slopes accelerates without bound.
Local cooling deepens the layer as well as chilling it. Following KLAM_21,
the deepening is a cold-air *volume production rate* (m^3 per m^2 per hour,
~10-15 for open land in KLAM practice), scaled here by the same local heat
balance that produces the deficit, so built-up cells consume cold air.
Cold air is produced where the surface loses heat (bare desert) and destroyed
where it gains heat (urban storage release, air-conditioning heat rejection,
the warm sea). Buildings act through frontal-area drag and porosity, and a
continuous wall taller than the layer is a dam.

Finite volumes, Rusanov fluxes, explicit sources, adaptive CFL time step.
It is a screening model for testing *whether the city dams the drainage*,
not a substitute for the G1 field campaign that would calibrate it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.81
RHO_CP = 1150.0


@dataclass
class DrainageConfig:
    theta0: float = 300.0
    cool_desert_w_m2: float = -25.0     # nocturnal sensible heat flux, bare desert
    volume_production_m_per_h: float = 10.0  # KLAM-style cold-air production over open land
    gamma_amb: float = 0.005            # ambient potential-temperature lapse above the layer, K m-1
    cd_top: float = 0.002               # interfacial drag at the top of the layer
    urban_w_m2: float = 45.0            # net nocturnal flux in the built-up area (storage + anthropogenic)
    sea_relax_s: float = 1800.0         # deficit destruction over the warm sea
    z0_desert: float = 0.03
    cd_building: float = 1.0
    lat: float = 21.5
    h_min: float = 0.5
    cfl: float = 0.4
    coriolis: bool = True
    open_sides: tuple = ("west",)       # sides that let cold air leave; all others are walls
    extra: dict = field(default_factory=dict)


@dataclass
class Terrain:
    z: np.ndarray          # ground elevation (m), shape (ny, nx), row 0 = south
    dx: float
    dy: float
    sea: np.ndarray        # bool
    urban_frac: np.ndarray  # 0..1, share of the cell that is built-up (drives the heat source)
    lambda_f: np.ndarray   # frontal area index for the drainage direction
    lambda_p: np.ndarray   # plan area index
    h_bldg: np.ndarray     # mean building height (m)
    wall: np.ndarray | None = None  # bool, impermeable walls (height in wall_h)
    wall_h: np.ndarray | None = None


class ColdAirModel:
    def __init__(self, terrain: Terrain, cfg: DrainageConfig | None = None):
        self.T = terrain
        self.c = cfg or DrainageConfig()
        ny, nx = terrain.z.shape
        self.h = np.full((ny, nx), self.c.h_min)
        self.hu = np.zeros((ny, nx))
        self.hv = np.zeros((ny, nx))
        self.E = np.full((ny, nx), 0.1 * self.c.h_min)
        self.t = 0.0
        self.f = 2 * 7.2921e-5 * np.sin(np.radians(self.c.lat)) if self.c.coriolis else 0.0
        # source: kinematic heat flux -> deficit production rate (K m s-1, positive = cooling)
        q = np.where(terrain.urban_frac > 0,
                     (1 - terrain.urban_frac) * (-self.c.cool_desert_w_m2) - terrain.urban_frac * self.c.urban_w_m2,
                     -self.c.cool_desert_w_m2)
        self.prod = np.where(terrain.sea, 0.0, q / RHO_CP)
        # volume production scales with the local heat balance relative to bare desert
        self.vprod = np.where(terrain.sea, 0.0,
                              self.c.volume_production_m_per_h / 3600.0 * q / (-self.c.cool_desert_w_m2))
        self.flux_log: list[dict] = []

    # --------------------------------------------------------------- helpers
    def velocities(self):
        h = np.maximum(self.h, self.c.h_min)
        wet = self.h > 5 * self.c.h_min
        u = np.where(wet, self.hu / h, 0.0)
        v = np.where(wet, self.hv / h, 0.0)
        return u, v

    def gprime(self):
        return G * np.clip(self.E, 0, None) / (self.c.theta0 * np.maximum(self.h, self.c.h_min))

    @staticmethod
    def _rusanov(qL, qR, fL, fR, a):
        return 0.5 * (fL + fR) - 0.5 * a * (qR - qL)

    def step(self) -> float:
        c, T = self.c, self.T
        h = np.maximum(self.h, c.h_min)
        u, v = self.velocities()
        gp = self.gprime()
        cwave = np.sqrt(gp * h)
        amax = float(np.max(np.abs(u) + cwave)) + 1e-6
        bmax = float(np.max(np.abs(v) + cwave)) + 1e-6
        dt = c.cfl * min(T.dx / amax, T.dy / bmax, 60.0)

        # cell porosity (volume not occupied by buildings) and face openness (area open to flow);
        # a wall restricts its faces, not its cell volume, which keeps the update well conditioned
        porosity = 1.0 - np.clip(T.lambda_p, 0, 0.9) * (T.h_bldg > 0)
        face = porosity
        if T.wall is not None:
            # a wall blocks the part of the layer below its top; deeper layers spill over
            open_frac = np.clip(1.0 - T.wall_h / np.maximum(self.h, c.h_min), 0.0, 1.0)
            face = np.where(T.wall, np.minimum(porosity, open_frac), porosity)

        q = np.stack([self.h, self.hu, self.hv, self.E])
        P = 0.5 * gp * h ** 2
        fx = np.stack([self.hu, self.hu * u + P, self.hv * u, self.E * u])
        fy = np.stack([self.hv, self.hu * v, self.hv * v + P, self.E * v])
        ax = np.maximum(np.abs(u) + cwave, 1e-6)
        ay = np.maximum(np.abs(v) + cwave, 1e-6)

        # x-faces (between columns), porosity limits the open face area
        phx = np.minimum(face[:, :-1], face[:, 1:])
        Fx = self._rusanov(q[:, :, :-1], q[:, :, 1:], fx[:, :, :-1], fx[:, :, 1:],
                           np.maximum(ax[:, :-1], ax[:, 1:])) * phx
        phy = np.minimum(face[:-1], face[1:])
        Fy = self._rusanov(q[:, :-1], q[:, 1:], fy[:, :-1], fy[:, 1:],
                           np.maximum(ay[:-1], ay[1:])) * phy
        div = np.zeros_like(q)
        div[:, :, 1:-1] += (Fx[:, :, 1:] - Fx[:, :, :-1]) / T.dx
        div[:, 1:-1, :] += (Fy[:, 1:] - Fy[:, :-1]) / T.dy
        # boundaries: open sides pass outflow only (zero-gradient, never inflow);
        # closed sides are reflective walls (no mass flux, pressure force only)
        def edge(fx_edge, P_edge, comp, sign, side):
            f = np.zeros_like(fx_edge)
            f[comp] = P_edge  # wall: only the hydrostatic pressure on the normal momentum
            if side in c.open_sides:
                out = sign * fx_edge[0] > 0
                f = np.where(out[None], fx_edge, f)
            return f
        west = edge(fx[:, :, 0], P[:, 0], 1, -1, "west")
        east = edge(fx[:, :, -1], P[:, -1], 1, +1, "east")
        south = edge(fy[:, 0, :], P[0, :], 2, -1, "south")
        north = edge(fy[:, -1, :], P[-1, :], 2, +1, "north")
        div[:, :, 0] += (Fx[:, :, 0] - west * face[:, 0]) / T.dx
        div[:, :, -1] += (east * face[:, -1] - Fx[:, :, -1]) / T.dx
        div[:, 0, :] += (Fy[:, 0] - south * face[0]) / T.dy
        div[:, -1, :] += (north * face[-1] - Fy[:, -1]) / T.dy
        q = q - dt * div / np.maximum(porosity, 0.1)

        # sources: slope buoyancy, Coriolis, drag, heat
        dzx = np.gradient(T.z, T.dx, axis=1)
        dzy = np.gradient(T.z, T.dy, axis=0)
        q[1] += dt * (-gp * h * dzx + self.f * self.hv)
        q[2] += dt * (-gp * h * dzy - self.f * self.hu)
        speed = np.hypot(u, v)
        cd_s = (0.4 / np.log(np.maximum(h / (2.7 * c.z0_desert), 2.0))) ** 2
        frac_in_canopy = np.where(T.h_bldg > 0, np.clip(h / np.maximum(T.h_bldg, 1.0), 0, 1), 0.0)
        cd_b = 0.5 * c.cd_building * T.lambda_f * frac_in_canopy
        k = (cd_s + c.cd_top + cd_b) * speed / h
        q[1] /= 1 + dt * k
        q[2] /= 1 + dt * k
        q[3] += dt * (self.prod + c.gamma_amb * (self.hu * dzx + self.hv * dzy))
        q[0] += dt * self.vprod
        q[3] = np.where(T.sea, q[3] / (1 + dt / c.sea_relax_s), q[3])
        q[0] = np.where(T.sea, c.h_min + (q[0] - c.h_min) / (1 + dt / c.sea_relax_s), q[0])
        q[0] = np.maximum(q[0], c.h_min)
        q[3] = np.clip(q[3], 0, None)
        dry = q[0] <= 5 * c.h_min
        q[1][dry] = 0.0
        q[2][dry] = 0.0
        self.h, self.hu, self.hv, self.E = q
        self.t += dt
        return dt

    def run(self, hours: float, log_every_s: float = 900.0, transects: dict | None = None):
        next_log = 0.0
        while self.t < hours * 3600:
            self.step()
            if self.t >= next_log:
                self.log(transects or {})
                next_log += log_every_s
        return self

    def log(self, transects: dict):
        """Record cold-air volume flux (m^3/s) through named column transects.

        ``transects`` maps name -> (column index or per-row column array, rows);
        flux counts westward (seaward) flow as positive.
        """
        rec = {"t_h": self.t / 3600.0}
        for name, (col, rows) in transects.items():
            # col may be one column or an array (one column per row, e.g. along the shore)
            rec[name] = float(-(self.hu[rows, col]).sum() * self.T.dy)
        rec["mean_depth_city"] = float(self.h[self.T.urban_frac > 0.3].mean()) if (self.T.urban_frac > 0.3).any() else np.nan
        self.flux_log.append(rec)

    def deficit(self) -> np.ndarray:
        """Layer-mean temperature deficit (K)."""
        return np.where(self.h > 5 * self.c.h_min, self.E / np.maximum(self.h, self.c.h_min), 0.0)
