"""Idealised 2D (cross-shore x, height z) land-sea breeze model with an urban patch.

Purpose: test the proposal's root-cause argument with physics rather than
assertion. The city enters twice, as roughness (drag) and as heat
(anthropogenic + storage flux), and both can be switched off independently.
Comparing runs shows how much the 500 m "V_infinity" of the Hong Kong VR
moves when only the city changes, and that the counterfactual ratio (JVR)
removes the fetch dependence that the overhead normalisation keeps.

Numerics
--------
Boussinesq, rotating, vorticity-streamfunction form in the x-z plane with an
along-shore wind v:

    d eta/dt = -(g/theta0) d theta'/dx + f dv/dz + d F_x/dz + mixing
    d v/dt   = -f (u - U_g) + F_y + mixing
    d theta'/dt = -w Gamma + surface flux + mixing - theta'/tau_rad
    lap psi = eta,  u = U_bg + d psi/dz,  w = -d psi/dx

Vertical C-grid: psi, eta, w on levels z_k = k dz; u, v, theta' on layers
z_{k+1/2}. psi = 0 on all boundaries (rigid lid, lateral walls with sponges),
Poisson solved by a 2D type-I sine transform. Advection: 3rd-order upwind
with RK3 (Wicker & Skamarock 2002). Vertical mixing: implicit, local
Richardson-number closure with convective enhancement. Surface: prescribed
land sensible heat flux, bulk sea flux with fixed SST, neutral drag with
z0 per surface type.

Simplifications (stated, not hidden): flat terrain, no moisture, no
radiation scheme (Newtonian relaxation instead), 2D (no along-shore
variation). It is a process model, not a forecast.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dstn, idstn

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

G = 9.81
KAPPA = 0.4
RHO_CP = 1150.0  # J m-3 K-1


@njit(cache=True)
def _adv3(phi, ux, wz, dx, dz):
    nx, nz = phi.shape
    out = np.empty_like(phi)
    for i in range(nx):
        im2 = max(i - 2, 0)
        im1 = max(i - 1, 0)
        ip1 = min(i + 1, nx - 1)
        ip2 = min(i + 2, nx - 1)
        for k in range(nz):
            km2 = max(k - 2, 0)
            km1 = max(k - 1, 0)
            kp1 = min(k + 1, nz - 1)
            kp2 = min(k + 2, nz - 1)
            c = phi[i, k]
            u = ux[i, k]
            w = wz[i, k]
            if u > 0:
                gx = (2 * phi[ip1, k] + 3 * c - 6 * phi[im1, k] + phi[im2, k]) / (6 * dx)
            else:
                gx = (-phi[ip2, k] + 6 * phi[ip1, k] - 3 * c - 2 * phi[im1, k]) / (6 * dx)
            if w > 0:
                gz = (2 * phi[i, kp1] + 3 * c - 6 * phi[i, km1] + phi[i, km2]) / (6 * dz)
            else:
                gz = (-phi[i, kp2] + 6 * phi[i, kp1] - 3 * c - 2 * phi[i, km1]) / (6 * dz)
            out[i, k] = -(u * gx + w * gz)
    return out


@njit(cache=True)
def _thomas(a, b, c, d):
    m, n = d.shape
    x = np.empty_like(d)
    cp = np.empty(n)
    dp = np.empty(n)
    for r in range(m):
        cp[0] = c[r, 0] / b[r, 0]
        dp[0] = d[r, 0] / b[r, 0]
        for i in range(1, n):
            den = b[r, i] - a[r, i] * cp[i - 1]
            cp[i] = c[r, i] / den
            dp[i] = (d[r, i] - a[r, i] * dp[i - 1]) / den
        x[r, n - 1] = dp[n - 1]
        for i in range(n - 2, -1, -1):
            x[r, i] = dp[i] - cp[i] * x[r, i + 1]
    return x


@dataclass
class Surface:
    z0: float
    h_day_max: float      # peak daytime sensible heat flux, W m-2 (land only)
    h_night: float        # nocturnal sensible heat flux, W m-2 (land only)
    displacement: float = 0.0


SEA_Z0 = 2e-4
DESERT = Surface(z0=0.03, h_day_max=350.0, h_night=-35.0)
URBAN_FULL = Surface(z0=1.0, h_day_max=330.0 + 70.0, h_night=+45.0, displacement=7.0)  # incl. anthropogenic heat
URBAN_DRAG_ONLY = Surface(z0=1.0, h_day_max=350.0, h_night=-35.0, displacement=7.0)
URBAN_HEAT_ONLY = Surface(z0=0.03, h_day_max=330.0 + 70.0, h_night=+45.0)


@dataclass
class Config:
    x0_km: float = -150.0
    x1_km: float = 150.0
    dx: float = 1000.0
    ztop: float = 4000.0
    dz: float = 50.0
    dt: float = 10.0
    lat: float = 21.5
    theta0: float = 303.0
    gamma: float = 0.0045         # background d theta / dz, K m-1
    sst: float = 305.0            # Red Sea summer SST near Jeddah ~ 31-32 C
    city_x_km: tuple[float, float] = (0.0, 20.0)
    city: Surface | None = None
    land: Surface = field(default_factory=lambda: DESERT)
    ug: float = 0.0               # cross-shore background wind (m/s, + onshore)
    vg: float = -3.0              # along-shore geostrophic wind (m/s, - = from north)
    sunrise_h: float = 5.75       # AST
    sunset_h: float = 19.0
    tau_rad: float = 2 * 86400.0
    sponge_lat_km: float = 30.0
    sponge_top: float = 1000.0


class SeaBreeze2D:
    def __init__(self, cfg: Config):
        self.c = cfg
        c = cfg
        self.x = np.arange(c.x0_km * 1000, c.x1_km * 1000 + 0.5 * c.dx, c.dx)
        self.nx = self.x.size
        self.nz = int(round(c.ztop / c.dz)) + 1     # levels
        self.zk = np.arange(self.nz) * c.dz          # levels (psi, eta)
        self.zj = (np.arange(self.nz - 1) + 0.5) * c.dz  # layers (u, v, theta')
        nx, nz = self.nx, self.nz
        self.f = 2 * 7.2921e-5 * np.sin(np.radians(c.lat))
        self.eta = np.zeros((nx, nz))
        self.psi = np.zeros((nx, nz))
        self.v = np.full((nx, nz - 1), c.vg)
        self.th = np.zeros((nx, nz - 1))
        self.t = 0.0  # seconds since 00:00 AST of day 0
        xs_km = self.x / 1000.0
        self.is_sea = xs_km < 0
        self.is_city = np.zeros(nx, bool) if c.city is None else (xs_km >= c.city_x_km[0]) & (xs_km < c.city_x_km[1])
        self.z0 = np.where(self.is_sea, SEA_Z0, np.where(self.is_city, c.city.z0 if c.city else c.land.z0, c.land.z0))
        # Poisson eigenvalues for interior nodes
        ni, nk = nx - 2, nz - 2
        m = np.arange(1, ni + 1)[:, None]
        n = np.arange(1, nk + 1)[None, :]
        self.lam = (2 * np.cos(np.pi * m / (ni + 1)) - 2) / c.dx ** 2 + (2 * np.cos(np.pi * n / (nk + 1)) - 2) / c.dz ** 2
        # sponges (inverse timescales)
        d_lat = np.minimum(xs_km - c.x0_km, c.x1_km - xs_km)
        s_lat = np.clip(1 - d_lat / c.sponge_lat_km, 0, 1) ** 2 / 600.0
        s_top_k = np.clip((self.zk - (c.ztop - c.sponge_top)) / c.sponge_top, 0, 1) ** 2 / 300.0
        s_top_j = np.clip((self.zj - (c.ztop - c.sponge_top)) / c.sponge_top, 0, 1) ** 2 / 300.0
        self.sp_k = s_lat[:, None] + s_top_k[None, :]
        self.sp_j = s_lat[:, None] + s_top_j[None, :]

    # ------------------------------------------------------------ diagnostics
    def solve_psi(self):
        rhs = self.eta[1:-1, 1:-1]
        hat = dstn(rhs, type=1) / self.lam
        self.psi[1:-1, 1:-1] = idstn(hat, type=1)

    def u_layers(self) -> np.ndarray:
        return self.c.ug + np.diff(self.psi, axis=1) / self.c.dz

    def w_levels(self) -> np.ndarray:
        w = np.zeros_like(self.psi)
        w[1:-1] = -(self.psi[2:] - self.psi[:-2]) / (2 * self.c.dx)
        return w

    # ------------------------------------------------------------ forcing
    def hour_ast(self) -> float:
        return (self.t / 3600.0) % 24.0

    def land_flux(self, s: Surface) -> float:
        h = self.hour_ast()
        c = self.c
        if c.sunrise_h <= h <= c.sunset_h:
            return s.h_day_max * np.sin(np.pi * (h - c.sunrise_h) / (c.sunset_h - c.sunrise_h))
        return s.h_night

    def surface_heat_kinematic(self, u0, v0, th0) -> np.ndarray:
        """Kinematic sensible heat flux (K m s-1) into the lowest layer."""
        c = self.c
        speed = np.maximum(np.hypot(u0, v0), 2.0)
        q = np.empty(self.nx)
        t_air = c.theta0 + th0
        q[self.is_sea] = 1.2e-3 * speed[self.is_sea] * (c.sst - t_air[self.is_sea])
        land = ~self.is_sea
        q[land & ~self.is_city] = self.land_flux(c.land) / RHO_CP
        if c.city is not None:
            q[self.is_city] = self.land_flux(c.city) / RHO_CP
        return q

    # ------------------------------------------------------------ advection
    @staticmethod
    def _adv(phi, ux, wz, dx, dz):
        """3rd-order upwind advection tendency -(u dphi/dx + w dphi/dz), edge-extended."""
        return _adv3(np.ascontiguousarray(phi), np.ascontiguousarray(ux), np.ascontiguousarray(wz), dx, dz)

    def tendencies(self, eta, v, th):
        c = self.c
        self.eta = eta
        self.solve_psi()
        u = self.u_layers()
        w = self.w_levels()
        u_k = np.zeros_like(eta)
        u_k[:, 1:-1] = 0.5 * (u[:, 1:] + u[:, :-1])
        w_j = 0.5 * (w[:, 1:] + w[:, :-1])
        d_eta = self._adv(eta, u_k, w, c.dx, c.dz)
        d_v = self._adv(v, u, w_j, c.dx, c.dz)
        d_th = self._adv(th, u, w_j, c.dx, c.dz)
        # buoyancy torque at levels: -(g/theta0) d theta'/dx, theta' averaged to levels
        th_k = np.zeros_like(eta)
        th_k[:, 1:-1] = 0.5 * (th[:, 1:] + th[:, :-1])
        dthdx = np.zeros_like(eta)
        dthdx[1:-1] = (th_k[2:] - th_k[:-2]) / (2 * c.dx)
        d_eta += -(G / c.theta0) * dthdx
        # Coriolis
        dvdz = np.zeros_like(eta)
        dvdz[:, 1:-1] = (v[:, 1:] - v[:, :-1]) / c.dz
        d_eta += self.f * dvdz
        d_v += -self.f * (u - c.ug)
        # background stratification
        d_th += -w_j * c.gamma
        # horizontal mixing (weak)
        kx = 200.0
        for arr, d in ((eta, d_eta), (v, d_v), (th, d_th)):
            d[1:-1] += kx * (arr[2:] - 2 * arr[1:-1] + arr[:-2]) / c.dx ** 2
        return d_eta, d_v, d_th, u

    # ------------------------------------------------------------ mixing (implicit)
    def mixing_coeff(self, u, v, th) -> np.ndarray:
        """K at interior levels from local Ri, with convective enhancement."""
        c = self.c
        z = self.zk[1:-1]
        lam = 150.0
        l = KAPPA * z / (1 + KAPPA * z / lam)
        du = (u[:, 1:] - u[:, :-1]) / c.dz
        dv = (v[:, 1:] - v[:, :-1]) / c.dz
        s2 = du ** 2 + dv ** 2 + 1e-6
        n2 = G / c.theta0 * (c.gamma + (th[:, 1:] - th[:, :-1]) / c.dz)
        ri = n2 / s2
        fst = np.where(ri < 0, np.sqrt(1 - 16 * np.clip(ri, -10, 0)), np.clip(1 - 5 * ri, 0, 1) ** 2)
        k = l ** 2 * np.sqrt(s2) * fst + 0.1
        k = np.where(n2 < 0, np.maximum(k, 150.0), k)  # convective layers mix strongly
        return np.minimum(k, 400.0)

    @staticmethod
    def _tridiag(a, b, cc, d):
        """Thomas algorithm along axis 1, vectorised over axis 0 (numba-compiled)."""
        return _thomas(np.ascontiguousarray(a), np.ascontiguousarray(b),
                       np.ascontiguousarray(cc), np.ascontiguousarray(d))

    def physics(self, u):
        """Implicit vertical mixing, surface fluxes, drag, sponges, relaxation (dt split)."""
        c = self.c
        dt, dz = c.dt, c.dz
        K = self.mixing_coeff(u, self.v, self.th)          # (nx, nz-2) at interior levels
        nl = self.nz - 1                                   # number of layers
        # layer equations: flux at interior levels k = 1..nz-2 between layers k-1 and k
        a = np.zeros((self.nx, nl))
        b = np.ones((self.nx, nl))
        cc = np.zeros((self.nx, nl))
        r = dt / dz ** 2
        a[:, 1:] = -r * K
        cc[:, :-1] = -r * K
        b[:, 1:] += r * K
        b[:, :-1] += r * K
        # momentum drag at the lowest layer (implicit), neutral Cd at z = dz/2
        cd = (KAPPA / np.log(np.maximum((self.zj[0] - 0.0) / self.z0, 1.5))) ** 2
        speed = np.hypot(u[:, 0], self.v[:, 0])
        bv = b.copy()
        bv[:, 0] += dt * cd * speed / dz
        self.v = self._tridiag(a, bv, cc, self.v)
        # heat: diffuse total theta so mixing acts on the full gradient
        q = self.surface_heat_kinematic(u[:, 0], self.v[:, 0], self.th[:, 0])
        tot = self.th + c.gamma * self.zj[None, :]
        rhs = tot.copy()
        rhs[:, 0] += dt * q / dz
        tot = self._tridiag(a, b, cc, rhs)
        self.th = tot - c.gamma * self.zj[None, :]
        # vorticity: d eta/dt = d2(K eta)/dz2, eta = 0 at boundaries, plus drag torque at level 1
        Ke = np.zeros((self.nx, self.nz))
        Ke[:, 1:-1] = K
        ni = self.nz - 2
        ae = np.zeros((self.nx, ni))
        be = np.ones((self.nx, ni))
        ce = np.zeros((self.nx, ni))
        ae[:, 1:] = -r * Ke[:, 1:-2]
        be += 2 * r * Ke[:, 1:-1]
        ce[:, :-1] = -r * Ke[:, 2:-1]
        rhs = self.eta[:, 1:-1].copy()
        rhs[:, 0] += dt * cd * speed * u[:, 0] / dz ** 2
        self.eta[:, 1:-1] = self._tridiag(ae, be, ce, rhs)
        # sponges and radiative relaxation
        self.eta /= 1 + dt * self.sp_k
        self.v = (self.v + dt * self.sp_j * c.vg) / (1 + dt * self.sp_j)
        self.th /= 1 + dt * (self.sp_j + 1.0 / c.tau_rad)
        self.eta[:, 0] = self.eta[:, -1] = 0.0
        self.eta[0] = self.eta[-1] = 0.0

    def step(self):
        c = self.c
        e0, v0, t0 = self.eta.copy(), self.v.copy(), self.th.copy()
        for frac in (1 / 3, 1 / 2, 1.0):  # Wicker-Skamarock RK3
            de, dv, dth, u = self.tendencies(self.eta, self.v, self.th)
            self.eta = e0 + frac * c.dt * de
            self.v = v0 + frac * c.dt * dv
            self.th = t0 + frac * c.dt * dth
            self.eta[:, 0] = self.eta[:, -1] = 0.0
            self.eta[0] = self.eta[-1] = 0.0
        self.solve_psi()
        self.physics(self.u_layers())
        self.solve_psi()
        self.t += c.dt

    # ------------------------------------------------------------ outputs
    def wind_at(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        """(u, v) at height z for every column; log law below the lowest layer."""
        u = self.u_layers()
        v = self.v
        z1 = self.zj[0]
        if z >= z1:
            j = min(int(np.searchsorted(self.zj, z)), len(self.zj) - 1)
            j0 = max(j - 1, 0)
            t = (z - self.zj[j0]) / (self.zj[j] - self.zj[j0]) if j != j0 else 0.0
            return (1 - t) * u[:, j0] + t * u[:, j], (1 - t) * v[:, j0] + t * v[:, j]
        fac = np.log(np.maximum(z / self.z0, 1.01)) / np.log(np.maximum(z1 / self.z0, 1.01))
        return u[:, 0] * fac, v[:, 0] * fac

    def run(self, hours: float, record_every_s: float = 3600.0, heights=(10.0, 100.0, 500.0),
            probes_km=(-30.0, 2.0, 10.0, 25.0)) -> dict:
        n = int(round(hours * 3600 / self.c.dt))
        every = int(round(record_every_s / self.c.dt))
        idx = [int(np.argmin(np.abs(self.x / 1000 - p))) for p in probes_km]
        rec = {"t_h": [], "probes_km": list(probes_km), "heights": list(heights)}
        for h in heights:
            rec[f"u{int(h)}"] = []
            rec[f"v{int(h)}"] = []
        rec["theta_sfc"] = []
        for it in range(n):
            self.step()
            if (it + 1) % every == 0:
                rec["t_h"].append(self.t / 3600.0)
                for h in heights:
                    u, v = self.wind_at(h)
                    rec[f"u{int(h)}"].append(u[idx])
                    rec[f"v{int(h)}"].append(v[idx])
                rec["theta_sfc"].append(self.th[idx, 0])
                if not np.isfinite(self.th).all():
                    raise FloatingPointError(f"sea-breeze model blew up at t={self.t / 3600:.1f} h")
        return {k: (np.array(v) if isinstance(v, list) and k not in ("probes_km", "heights") else v)
                for k, v in rec.items()}

    def snapshot(self) -> dict:
        return {"x_km": self.x / 1000, "zj": self.zj, "zk": self.zk, "u": self.u_layers(),
                "w": self.w_levels(), "v": self.v.copy(), "th": self.th.copy(), "hour": self.hour_ast()}
