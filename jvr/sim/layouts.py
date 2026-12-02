"""Urban-form archetypes for Tier 1 testing, built from axis-aligned boxes.

Coordinates are metres in a site frame: x points downwind for the reference
approach (onshore wind from the sea at x < 0), y across-wind (periodic in the
solver, so every layout is an infinite strip along the coast), z up.

Most layouts in a family hold built volume roughly constant, so differences
in JVR come from arrangement, not from density. ``volume`` and the
morphometrics are reported so this can be checked.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SITE_X0 = 80.0     # site starts 80 m downstream of the inlet
SITE_LEN = 160.0   # along-wind site length (m)
WIDTH = 160.0      # across-wind period (m)


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    z1: float
    z0: float = 0.0

    @property
    def volume(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0) * (self.z1 - self.z0)


@dataclass
class Layout:
    name: str
    boxes: list[Box]
    description: str = ""
    family: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def volume(self) -> float:
        return sum(b.volume for b in self.boxes)


def rasterize(layout: Layout, dx: float, nx: int, ny: int, nz: int) -> np.ndarray:
    solid = np.zeros((nx, ny, nz), dtype=bool)
    def r(v: float) -> int:  # round half up (Python's round() is banker's rounding)
        return int(np.floor(v / dx + 0.5))

    for b in layout.boxes:
        i0, i1 = r(b.x0), r(b.x1)
        j0, j1 = r(b.y0), r(b.y1)
        k0, k1 = r(b.z0), r(b.z1)
        i0, i1 = max(i0, 0), min(i1, nx)
        k0, k1 = max(k0, 0), min(k1, nz)
        if i1 <= i0 or k1 <= k0 or j1 <= j0:
            continue
        js = np.arange(j0, j1) % ny  # periodic across-wind
        solid[i0:i1, js, k0:k1] = True
    return solid


def voxel_morphometrics(solid: np.ndarray, dx: float, theta_rel_deg: float = 0.0,
                        x_range_m: tuple[float, float] = (SITE_X0, SITE_X0 + SITE_LEN)) -> dict:
    """Morphometrics from the voxel model actually simulated, over the site.

    lambda_F counts exposed windward wall area (solid voxel with fluid upwind),
    combining the x- and y-facing components for an approach at
    ``theta_rel_deg`` from the x axis, so adjacent cells of one building are
    never double-counted. ``lambda_p_ground`` is open-ground loss at street
    level (zero under a lift-up podium); ``lambda_p_roof`` counts any mass above.
    """
    i0, i1 = int(round(x_range_m[0] / dx)), int(round(x_range_m[1] / dx))
    s = solid[i0:i1]
    nxs, nys, nz = s.shape
    area = nxs * nys * dx * dx
    th = np.radians(theta_rel_deg)
    up_x = np.zeros_like(s)
    up_x[1:] = s[:-1]
    up_x[0] = solid[i0 - 1] if i0 > 0 else False
    face_x = (s & ~up_x).sum() * dx * dx
    if np.sin(th) >= 0:
        face_y = (s & ~np.roll(s, 1, axis=1)).sum() * dx * dx
    else:
        face_y = (s & ~np.roll(s, -1, axis=1)).sum() * dx * dx
    col = s.any(axis=2)
    hcol = np.where(col, (nz - np.argmax(s[:, :, ::-1], axis=2)) * dx, 0.0)
    return {"lambda_p_ground": float(s[:, :, 0].mean()), "lambda_p_roof": float(col.mean()),
            "lambda_f": float((abs(np.cos(th)) * face_x + abs(np.sin(th)) * face_y) / area),
            "h_mean": float(hcol[col].mean()) if col.any() else 0.0,
            "h_max": float(hcol.max()),
            "built_volume_m3": float(s.sum() * dx ** 3),
            "plot_ratio": float(s.sum() * dx ** 3 / 3.3 / area)}


# ---------------------------------------------------------------- archetypes

def coastal_wall(h: float = 20.0, depth: float = 16.0) -> Layout:
    return Layout("coastal_wall", [Box(SITE_X0, 0, SITE_X0 + depth, WIDTH, h)],
                  "Continuous slab parallel to the coast, the Corniche 'wall' pattern.", "frontage")


def permeable_towers(volume: float | None = None, n: int = 3, tower_w: float = 36.0,
                     depth: float = 16.0) -> Layout:
    """Same volume as ``coastal_wall`` re-cut into towers with breeze gaps (~33% permeability)."""
    volume = volume or coastal_wall().volume
    h = volume / (n * tower_w * depth)
    gap = (WIDTH - n * tower_w) / n
    boxes = [Box(SITE_X0, gap / 2 + k * (tower_w + gap), SITE_X0 + depth,
                 gap / 2 + k * (tower_w + gap) + tower_w, h) for k in range(n)]
    return Layout("permeable_towers", boxes,
                  f"Wall volume as {n} towers, permeability {1 - n * tower_w / WIDTH:.0%} (cf. HK PNAP APP-152).",
                  "frontage", {"permeability": 1 - n * tower_w / WIDTH, "h": h})


def aligned_slabs(volume: float | None = None, n: int = 3, length: float = 48.0, width: float = 16.0) -> Layout:
    """Same volume with long axes parallel to the breeze."""
    volume = volume or coastal_wall().volume
    h = volume / (n * length * width)
    gap = (WIDTH - n * width) / n
    boxes = [Box(SITE_X0, gap / 2 + k * (width + gap), SITE_X0 + length,
                 gap / 2 + k * (width + gap) + width, h) for k in range(n)]
    return Layout("aligned_slabs", boxes, "Wall volume as slabs aligned with the breeze.", "frontage",
                  {"h": h})


def podium_tower(podium_h: float = 10.0, tower_h: float = 30.0, cover: float = 112.0, lift_up: float = 0.0) -> Layout:
    """Deep podium block with a tower; ``lift_up`` > 0 raises the podium on columns."""
    x0 = SITE_X0 + (SITE_LEN - cover) / 2
    y0 = (WIDTH - cover) / 2
    # a lifted podium keeps its floor area: it is raised, not shortened
    boxes = [Box(x0, y0, x0 + cover, y0 + cover, podium_h + lift_up, z0=lift_up)]
    t = 24.0
    tx, ty = x0 + cover / 2 - t / 2, y0 + cover / 2 - t / 2
    boxes.append(Box(tx, ty, tx + t, ty + t, tower_h, z0=0.0))
    if lift_up > 0:
        # structural cores/columns under the raised podium, ~6% of the footprint
        for cx in np.linspace(x0 + 10, x0 + cover - 16, 4):
            for cy in np.linspace(y0 + 10, y0 + cover - 16, 4):
                boxes.append(Box(cx, cy, cx + 6, cy + 6, lift_up))
    name = "podium_lift_up" if lift_up > 0 else "podium_tower"
    desc = ("Podium raised on columns with an open ground floor." if lift_up > 0
            else "Impermeable deep podium with a tower, the common mall/mixed-use form.")
    if lift_up > 0:
        desc += f" Same floor area as the solid podium, ground floor ({lift_up:.0f} m) open."
    return Layout(name, boxes, desc, "podium")


def villa_suburb(walls: str = "solid", plot: tuple[float, float] = (30.0, 32.0), villa: tuple[float, float] = (16.0, 18.0),
                 villa_h: float = 10.0, wall_h: float = 4.0, street: float = 12.0) -> Layout:
    """Detached villas on walled plots, the dominant Jeddah residential fabric.

    Heights are multiples of the 2 m solver grid: 10 m villas (two storeys plus
    roof annex) and 4 m boundary walls.

    ``walls``: "solid" (typical 3 m masonry boundary walls), "porous" (walls
    replaced by 50%-open screens, modelled as alternating 2 m solid/2 m open
    panels) or "none".
    """
    px, py = plot
    boxes = []
    nxp = int(SITE_LEN // (px + street / 2))
    nyp = int(WIDTH // (py + street / 2))
    sx = (SITE_LEN - nxp * px) / nxp
    sy = (WIDTH - nyp * py) / nyp
    for i in range(nxp):
        for j in range(nyp):
            x0 = SITE_X0 + i * (px + sx) + sx / 2
            y0 = j * (py + sy) + sy / 2
            vx0 = x0 + (px - villa[0]) / 2
            vy0 = y0 + (py - villa[1]) / 2
            boxes.append(Box(vx0, vy0, vx0 + villa[0], vy0 + villa[1], villa_h))
            if walls == "none":
                continue
            t = 0.6 if walls == "solid" else 0.6
            sides = [(x0, y0, x0 + px, y0 + t), (x0, y0 + py - t, x0 + px, y0 + py),
                     (x0, y0, x0 + t, y0 + py), (x0 + px - t, y0, x0 + px, y0 + py)]
            for (a, b, c, d) in sides:
                if walls == "solid":
                    boxes.append(Box(a, b, max(c, a + 2.0), max(d, b + 2.0), wall_h))
                else:
                    horizontal = (c - a) > (d - b)
                    L = (c - a) if horizontal else (d - b)
                    for s in np.arange(0, L, 4.0):
                        if horizontal:
                            boxes.append(Box(a + s, b, min(a + s + 2.0, c), b + 2.0, wall_h))
                        else:
                            boxes.append(Box(a, b + s, a + 2.0, min(b + s + 2.0, d), wall_h))
    return Layout(f"villas_{walls}_walls", boxes,
                  {"solid": "Two-storey villas behind 4 m solid boundary walls.",
                   "porous": "Same villas, boundary walls 50% open (screens/railings).",
                   "none": "Same villas, no boundary walls."}[walls], "villas")


def grid_blocks(block: float = 28.0, street: float = 12.0, h: float = 16.0, corridor: bool = False,
                heights: str = "uniform") -> Layout:
    """Regular 4 x 4 block grid (40 m pitch) with streets parallel/normal to the wind.

    ``corridor`` removes one along-wind row of blocks (a 52 m breeze corridor)
    and raises the remaining blocks by 4/3 so built volume is unchanged.
    ``heights``: "uniform", "stepped_up" (low at the coast, rising inland) or
    "stepped_down" (tall frontage); stepped variants keep the mean height.
    """
    pitch = block + street
    nxb = int(round(SITE_LEN / pitch))
    nyb = int(round(WIDTH / pitch))
    skip_row = nyb // 2 - 1 if corridor else None
    scale = nyb / (nyb - 1) if corridor else 1.0
    boxes = []
    for i in range(nxb):
        f = i / max(nxb - 1, 1)
        hh = {"uniform": h, "stepped_up": h * (0.4 + 1.2 * f), "stepped_down": h * (1.6 - 1.2 * f)}[heights]
        for j in range(nyb):
            if j == skip_row:
                continue
            x0 = SITE_X0 + i * pitch + street / 2
            y0 = j * pitch + street / 2
            boxes.append(Box(x0, y0, x0 + block, y0 + block, hh * scale))
    tag = {"uniform": "", "stepped_up": "_stepped_up", "stepped_down": "_stepped_down"}[heights]
    name = f"grid{tag}" + ("_corridor" if corridor else "")
    desc = {"uniform": "Regular block grid, streets aligned with the breeze.",
            "stepped_up": "Block grid with heights rising inland (low frontage).",
            "stepped_down": "Block grid with the tallest blocks on the frontage."}[heights]
    if corridor:
        desc += f" One block row replaced by a {pitch + street:.0f} m breeze corridor, same volume."
    return Layout(name, boxes, desc, "grid")


def al_balad(seed: int = 7, cell: float = 2.0, lane_w=(2, 3), plaza_n: int = 3,
             h_range=(12.0, 20.0)) -> Layout:
    """Procedural compact fabric in the manner of Historic Jeddah.

    Tower-houses of 4-6 storeys on small plots, a meandering lane network
    3-6 m wide that is mostly *not* aligned with the breeze, and a few small
    squares (baraha). It is an analogue for testing, not a survey of Al-Balad.
    """
    rng = np.random.default_rng(seed)
    nxs, nys = int(SITE_LEN / cell), int(WIDTH / cell)
    built = np.ones((nxs, nys), bool)
    # meandering lanes: walkers that mostly cross the wind, plus a few along it
    for k in range(6):
        horizontal = k % 3 == 0  # 1 in 3 lanes runs roughly along the wind (x)
        w = int(rng.integers(lane_w[0], lane_w[1] + 1))
        if horizontal:
            j = int(rng.integers(5, nys - 5))
            for i in range(nxs):
                built[i, [(j + d) % nys for d in range(w)]] = False
                if rng.random() < 0.15:
                    j = (j + int(rng.choice([-2, -1, 1, 2]))) % nys
        else:
            i = int(rng.integers(3, nxs - 3))
            for j in range(nys):
                built[max(0, min(nxs - w, i)):max(0, min(nxs - w, i)) + w, j] = False
                if rng.random() < 0.2:
                    i = int(np.clip(i + rng.choice([-2, -1, 1, 2]), 2, nxs - 3))
    for _ in range(plaza_n):
        ci, cj = int(rng.integers(8, nxs - 8)), int(rng.integers(8, nys - 8))
        r = int(rng.integers(4, 7))
        built[ci - r:ci + r, cj - r:cj + r] = False
    # plots: variable heights on ~10 m parcels
    boxes = []
    pc = int(10 / cell)
    for i0 in range(0, nxs, pc):
        for j0 in range(0, nys, pc):
            hh = float(rng.uniform(*h_range))
            sub = built[i0:i0 + pc, j0:j0 + pc]
            ii, jj = np.nonzero(sub)
            for a, b in zip(ii, jj):
                x = SITE_X0 + (i0 + a) * cell
                y = (j0 + b) * cell
                boxes.append(Box(x, y, x + cell, y + cell, hh))
    lay = Layout("al_balad_analogue", boxes,
                 "Compact 4-6 storey fabric with meandering 4-6 m lanes and small squares.", "historic")
    lay.meta["open_fraction"] = float(1 - built.mean())
    return lay


def lifted(layout: Layout, void: float = 6.0) -> Layout:
    """Raise every block on a ``void`` m open ground storey (pilotis), keeping its volume.

    Structural cores (~6% of each footprint, 4 m square posts on a 12 m grid)
    stay on the ground.
    """
    boxes = []
    for b in layout.boxes:
        boxes.append(Box(b.x0, b.y0, b.x1, b.y1, b.z1 + void, z0=b.z0 + void))
        for cx in np.arange(b.x0 + 2, b.x1 - 3, 12.0):
            for cy in np.arange(b.y0 + 2, b.y1 - 3, 12.0):
                boxes.append(Box(cx, cy, cx + 4, cy + 4, void))
    return Layout(layout.name + "_lifted", boxes,
                  layout.description + f" Raised on {void:.0f} m pilotis (same volume).", layout.family)


def neo_balad(lane: float = 4.0, cross: float = 3.0, block_x: float = 30.0, block_y: float = 16.0,
              h_range=(12.0, 20.0), seed: int = 3) -> Layout:
    """Compact, shaded fabric re-planned for the breeze ("neo-Balad").

    Same storey heights and similar coverage to the Al-Balad analogue, but
    the principal lanes (``lane`` m) run along the approach wind and the
    narrow cross-lanes (``cross`` m) are staggered so no lane is blind.
    Narrow lanes keep the Al-Balad shading; alignment restores through-flow.
    """
    rng = np.random.default_rng(seed)
    boxes = []
    pitch_y = block_y + lane
    pitch_x = block_x + cross
    ny_ = int(round(WIDTH / pitch_y))
    nx_ = int(SITE_LEN // pitch_x)
    for j in range(ny_):
        y0 = j * pitch_y + lane / 2
        off = (pitch_x / 2) * (j % 2)
        for i in range(-1, nx_ + 1):
            x0 = SITE_X0 + i * pitch_x + off
            x1 = x0 + block_x
            x0, x1 = max(x0, SITE_X0), min(x1, SITE_X0 + SITE_LEN)
            if x1 - x0 < 4:
                continue
            boxes.append(Box(x0, y0, x1, y0 + block_y, float(rng.uniform(*h_range))))
    return Layout("neo_balad_aligned", boxes,
                  f"Compact 4-6 storey blocks, {lane:.0f} m lanes along the breeze, staggered {cross:.0f} m cross-lanes.",
                  "historic")


def solutions() -> list[Layout]:
    """Second-round archetypes that test candidate fixes found in the first round."""
    wall = coastal_wall()
    return [lifted(wall), lifted(permeable_towers(wall.volume)), neo_balad()]


def catalogue() -> list[Layout]:
    wall = coastal_wall()
    return [
        wall,
        permeable_towers(wall.volume),
        aligned_slabs(wall.volume),
        podium_tower(),
        podium_tower(lift_up=6.0),
        villa_suburb("solid"),
        villa_suburb("porous"),
        villa_suburb("none"),
        grid_blocks(),
        grid_blocks(corridor=True),
        grid_blocks(heights="stepped_up"),
        grid_blocks(heights="stepped_down"),
        al_balad(),
    ]
