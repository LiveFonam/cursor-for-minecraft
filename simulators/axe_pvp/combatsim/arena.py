"""Arena geometry: the floor, the barrier walls, random stone brick pillars, and ray tests against them.

Every arena uses local coordinates with its center at x = 0, z = 0 (the real side puts arena i at x = 64 i, which
changes nothing here since 64 is a whole number of blocks).

Blocks are kept in a grid of codes per arena, the same codes the bot client uses for its terrain view: 1 a solid block
at feet height (pillar or barrier wall), -1 no floor (outside the arena, the world is a void), 0 open floor.
"""

import numpy as np

from .constants import GRID, HALF, SPAWN_X

OFF = 20  # grid index of block 0
SIZE = 2 * OFF + 1
MAX_PILLARS = 5

# The 7 by 7 terrain view, in the order the bot client builds it: front row first, left to right
_rows, _cols = [], []
for _i in range(GRID, -GRID - 1, -1):
    for _j in range(-GRID, GRID + 1):
        _rows.append(_i)
        _cols.append(_j)
VIEW_I = np.array(_rows, dtype=np.float64)
VIEW_J = np.array(_cols, dtype=np.float64)
VIEW_D = np.hypot(VIEW_I, VIEW_J)
VIEW_DIR = np.arctan2(VIEW_J, VIEW_I)


def empty_grid():
    """Codes for an arena with no pillars: floor inside, the barrier ring at 13, void beyond."""
    b = np.arange(-OFF, OFF + 1)
    bx, bz = np.meshgrid(b, b, indexing="ij")
    m = np.maximum(np.abs(bx), np.abs(bz))
    grid = np.full((SIZE, SIZE), -1, dtype=np.int8)
    grid[m <= HALF + 1] = 1
    grid[m <= HALF] = 0
    return grid


EMPTY = empty_grid()


def rand_int(rng, lo, hi):
    """Same as the real random draw: a whole number from lo to hi, both included."""
    return lo + int(rng.random() * (hi - lo + 1))


def make_pillars(rng, terrain):
    """Random pillars for one round, the same way the real pillar layout places them: 1 or 2 pairs, each pillar 1x1 or 2x1
    or 1x2, 2 or 3 tall, kept 2.5 blocks clear of both spawn columns. Each pair is mirrored across the middle (terrain
    can give one side a real advantage), so both spawns see the same cover. A pillar over blocks x to x+w has its twin
    over -x-w-1 to -x-1."""
    boxes = []
    if terrain == "flat":
        return boxes
    spots = [SPAWN_X, -SPAWN_X]

    def clear(x, z, w, d):
        return all(x + w < sx - 2.5 or x > sx + 2.5 or z + d < -6 or z > 6 for sx in spots)

    for _ in range(rand_int(rng, 1, 2)):
        w = rand_int(rng, 0, 1)
        d = 0 if w else rand_int(rng, 0, 1)
        h = rand_int(rng, 2, 3)
        for _ in range(30):
            x = rand_int(rng, -HALF + 1, HALF - 2 - w)
            z = rand_int(rng, -HALF + 1, HALF - 1 - d)
            mx = -x - w - 1
            apart = mx > x + w or mx + w < x
            if apart and clear(x, z, w, d) and clear(mx, z, w, d):
                boxes += [(x, z, w, d, h), (mx, z, w, d, h)]
                break
    return boxes


def lay_out(grid, pil, pil_ok, boxes):
    """Writes one arena's pillars into its block grid and its list of boxes."""
    grid[:] = EMPTY
    pil_ok[:] = False
    for k, (x, z, w, d, h) in enumerate(boxes):
        grid[x + OFF:x + w + 1 + OFF, z + OFF:z + d + 1 + OFF] = 1
        pil[k] = (x, 100.0, z, x + w + 1, 100.0 + h, z + d + 1)
        pil_ok[k] = True


def cells(grid, arena, x, z):
    """Terrain codes at points (x, z), any shape, arena gives each point's arena index."""
    ix = np.clip(np.floor(x).astype(np.int64) + OFF, 0, SIZE - 1)
    iz = np.clip(np.floor(z).astype(np.int64) + OFF, 0, SIZE - 1)
    return grid[arena, ix, iz]


def ray_box(o, d, bmin, bmax):
    """Distance along each ray to a box, inf on a miss. Same slab test as bridge/probe_client.js rayBox, with the result 0
    when the ray starts inside. Shapes broadcast, xyz on the last axis."""
    par = np.abs(d) < 1e-9
    ds = np.where(par, 1.0, d)
    t1 = (bmin - o) / ds
    t2 = (bmax - o) / ds
    inside = (o >= bmin) & (o <= bmax)
    lo = np.where(par, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(par, np.inf, np.maximum(t1, t2))
    tmin = lo.max(axis=-1)
    tmax = hi.min(axis=-1)
    hit = (tmin <= tmax) & (tmax >= 0)
    return np.where(hit, np.maximum(tmin, 0.0), np.inf)


def pillar_hit(pil, pil_ok, o, d):
    """Distance along each ray to the nearest pillar, inf if none. pil is (A, 5, 6) as
    x0 y0 z0 x1 y1 z1, o and d are (A, ..., 3)."""
    extra = o.ndim - 2
    shape = (pil.shape[0],) + (1,) * extra + pil.shape[1:]
    p = pil.reshape(shape)
    ok = pil_ok.reshape(shape[:-1])
    t = ray_box(o[..., None, :], d[..., None, :], p[..., :3], p[..., 3:])
    return np.where(ok, t, np.inf).min(axis=-1)


def sight_blocked(pil, pil_ok, a, b):
    """True where a pillar cuts the line from point a to point b (the same "no pillar in the way" rule as the
    crosshair and the mobs' sight), shapes as pillar_hit."""
    return pillar_hit(pil, pil_ok, a, b - a) < 1.0


def interior_exit(o, d):
    """Distance along each ray (or segment, with d as the full step) to the inside faces of the walls,
    floor and ceiling, which is where an arrow stops."""
    lo = np.array([-HALF, 100.0, -HALF])
    hi = np.array([HALF + 1, 105.0, HALF + 1])
    par = np.abs(d) < 1e-12
    ds = np.where(par, 1.0, d)
    t = np.where(d > 0, (hi - o) / ds, (lo - o) / ds)
    t = np.where(par, np.inf, t)
    return np.maximum(t.min(axis=-1), 0.0)
