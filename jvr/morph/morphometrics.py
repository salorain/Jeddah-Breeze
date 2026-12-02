"""Tier 0: morphometric screening on a regular grid (no simulation).

For each cell and approach direction theta:

* plan area index        lambda_P = sum(A_roof) / A_cell
* frontal area index     lambda_F(theta) = sum(h_i * w_i(theta)) / A_cell
  where w_i is the building's width projected normal to the wind
  (Grimmond & Oke 1999; Wong et al. 2010 used the same definition on a 100 m grid)
* roughness length and displacement height after Macdonald et al. (1998)
* breeze accessibility: least accumulated lambda_F cost from the coastline
  (a least-cost-path ventilation corridor analysis, after Wong et al. 2010)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Grid:
    x0: float
    y0: float
    cell: float
    nx: int
    ny: int

    @classmethod
    def covering(cls, bounds: tuple[float, float, float, float], cell: float) -> "Grid":
        x0, y0, x1, y1 = bounds
        x0 = np.floor(x0 / cell) * cell
        y0 = np.floor(y0 / cell) * cell
        nx = int(np.ceil((x1 - x0) / cell))
        ny = int(np.ceil((y1 - y0) / cell))
        return cls(x0, y0, cell, nx, ny)

    def index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        i = np.floor((np.asarray(y) - self.y0) / self.cell).astype(int)  # row (south->north)
        j = np.floor((np.asarray(x) - self.x0) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.ny) & (j >= 0) & (j < self.nx)
        return i, j, ok

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        xc = self.x0 + (np.arange(self.nx) + 0.5) * self.cell
        yc = self.y0 + (np.arange(self.ny) + 0.5) * self.cell
        return np.meshgrid(xc, yc)


def projected_widths(geoms, theta_deg: float) -> np.ndarray:
    """Width of each footprint projected on the axis normal to a wind *from* theta."""
    import shapely

    coords, gi = shapely.get_coordinates(geoms, return_index=True)
    th = np.radians(theta_deg)
    # downwind unit vector d = (-sin th, -cos th); crosswind c = (-cos th, sin th)
    proj = coords[:, 0] * -np.cos(th) + coords[:, 1] * np.sin(th)
    n = len(geoms)
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    np.minimum.at(lo, gi, proj)
    np.maximum.at(hi, gi, proj)
    w = hi - lo
    w[~np.isfinite(w)] = 0.0
    return w


@dataclass
class Morphometrics:
    grid: Grid
    lambda_p: np.ndarray
    lambda_f: dict[float, np.ndarray]
    h_mean: np.ndarray       # plan-area-weighted mean height
    h_max: np.ndarray
    h_std: np.ndarray
    n_buildings: np.ndarray
    extra: dict = field(default_factory=dict)

    def z0_zd(self, theta: float, cd: float = 1.2, beta: float = 1.0, a: float = 4.43,
              kappa: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
        """Macdonald et al. (1998) roughness length and zero-plane displacement."""
        lp = np.clip(self.lambda_p, 0, 0.99)
        lf = self.lambda_f[theta]
        h = self.h_mean
        zd_h = 1.0 + a ** (-lp) * (lp - 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            z0_h = (1.0 - zd_h) * np.exp(-(0.5 * beta * cd / kappa ** 2 * (1.0 - zd_h) * lf) ** -0.5)
        z0 = np.where(h > 0, z0_h * h, np.nan)
        zd = np.where(h > 0, zd_h * h, np.nan)
        return z0, zd


def grid_morphometrics(geoms, heights: np.ndarray, grid: Grid,
                       thetas=(255.0, 270.0, 285.0, 300.0, 315.0, 90.0)) -> Morphometrics:
    """Plan and frontal area indices on ``grid``.

    Plan area is clipped to cells exactly. Frontal area is assigned to the
    cell holding the building centroid (buildings here are ~10^2 m^2 against
    10^4 m^2 cells, so the split error is small and documented).
    """
    import shapely

    geoms = np.asarray(geoms)
    h = np.asarray(heights, float)
    ny, nx = grid.ny, grid.nx
    area_cell = grid.cell ** 2

    # exact plan-area clipping
    xs = grid.x0 + np.arange(nx + 1) * grid.cell
    ys = grid.y0 + np.arange(ny + 1) * grid.cell
    cells = shapely.box(*np.meshgrid(xs[:-1], ys[:-1]), *np.meshgrid(xs[1:], ys[1:]))
    cells = cells.ravel()
    tree = shapely.STRtree(geoms)
    ci, bi = tree.query(cells, predicate="intersects")
    a = shapely.area(shapely.intersection(cells[ci], geoms[bi]))
    plan = np.bincount(ci, weights=a, minlength=ny * nx)
    hsum = np.bincount(ci, weights=a * h[bi], minlength=ny * nx)
    h2sum = np.bincount(ci, weights=a * h[bi] ** 2, minlength=ny * nx)
    hmax = np.zeros(ny * nx)
    np.maximum.at(hmax, ci, h[bi])
    nb = np.bincount(ci, minlength=ny * nx)

    with np.errstate(invalid="ignore", divide="ignore"):
        hmean = np.where(plan > 0, hsum / plan, 0.0)
        hstd = np.sqrt(np.clip(np.where(plan > 0, h2sum / plan, 0.0) - hmean ** 2, 0, None))

    cen = shapely.centroid(geoms)
    i, j, ok = grid.index(shapely.get_x(cen), shapely.get_y(cen))
    flat = np.where(ok, i * nx + j, 0)
    lf = {}
    for th in thetas:
        fa = h * projected_widths(geoms, th)
        lf[th] = (np.bincount(flat[ok], weights=fa[ok], minlength=ny * nx) / area_cell).reshape(ny, nx)

    return Morphometrics(grid=grid, lambda_p=(plan / area_cell).reshape(ny, nx), lambda_f=lf,
                         h_mean=hmean.reshape(ny, nx), h_max=hmax.reshape(ny, nx),
                         h_std=hstd.reshape(ny, nx), n_buildings=nb.reshape(ny, nx))


def accumulated_cost(cost: np.ndarray, sources: np.ndarray, cell: float = 1.0,
                     passable: np.ndarray | None = None) -> np.ndarray:
    """Least accumulated cost from any source cell (8-connected Dijkstra).

    Edge cost = mean of the two cell costs x step length. Used for the breeze
    accessibility map: ``cost`` = lambda_F + small floor, ``sources`` = coastline.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    ny, nx = cost.shape
    passable = np.ones_like(cost, bool) if passable is None else passable
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -di), ny - max(0, di)
        c0, c1 = max(0, -dj), nx - max(0, dj)
        a = idx[r0:r1, c0:c1]
        b = idx[r0 + di:r1 + di, c0 + dj:c1 + dj]
        ca = cost.ravel()[a.ravel()]
        cb = cost.ravel()[b.ravel()]
        ok = passable.ravel()[a.ravel()] & passable.ravel()[b.ravel()]
        step = cell * np.hypot(di, dj)
        ww = 0.5 * (ca + cb) * step
        rows += [a.ravel()[ok], b.ravel()[ok]]
        cols += [b.ravel()[ok], a.ravel()[ok]]
        w += [ww[ok], ww[ok]]
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(ny * nx, ny * nx)).tocsr()
    src = idx[sources & passable]
    d = dijkstra(g, directed=False, indices=src, min_only=True)
    return d.reshape(ny, nx)
