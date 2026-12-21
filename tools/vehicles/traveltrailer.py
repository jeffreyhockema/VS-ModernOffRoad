"""Travel trailer: a big polished aluminium camper on tandem axles that turns into real blocks when it is parked.

One model, two shapes, so that the outside does not jump when one replaces the other:
  shapes/entity/traveltrailer.json   towed: door shut, step and jacks up, curtains drawn, no interior
  shapes/block/travelshell.json      parked: lined inside, curtains tied back, step and jacks down, cut into cells
build() models everything in groups, bake() draws the sheets, after() (called by build_vehicles.py) sorts the groups into the two
shapes and cuts the parked one at the cell borders. after() also writes config/travelshell.json (solid boxes per cell).

The grid: cell (i, j, k) covers x = -48 + 16 i, y = 16 j, z = -16 + 16 k (16 px each); in names a minus is written m: c_m1_0_2.
Free for furniture: i 0..5, j 1..2, k 0..2. Groups: c_<cell>, doorclosed_<cell>, dooropen_<cell>, lampon_<cell>.

Points are P(x, y, h) as in _trailer.py. Axle line x = 8 with the wheels at 1 and 15, coupler at x = -90 (trailer.length 6.125)."""
import json
import math
import os

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import CORNERS, Vehicle, arm_angle, frame_along, rot

from ._trailer import AMBER, ARM, BLK, CAGE, DARK, JOCKEY_UP, LEVER, P, SUB, TRAVEL, TREADPLATE, ZINC, axle, coupler, jockey, painted, plate, reflector
from .sleepertrailer import inside

PX = 8 - 98.0                           # coupler
AXLES, WY, WH, WR, WW, RIM = (1.0, 15.0), 6.0, 22.5, 6.0, 4.2, 3.5
S = 48.0                                # half length of the straight part, centred on x = 0
HW, HO, HI = 26.4, 26.0, 24.03          # half width outside, inside of the skin, face of the lining
FL, CE = 16.0, 48.0                     # floor, ceiling
Y0 = 8.3                                # underside
# the cross section from the belly to the roof: height, half width, how far the round ends reach beyond x = +-48
ROWS = np.array([(Y0, 22.5, 9.2), (10.5, 25.4, 12.0), (14.5, HW, 13.8), (20.4, HW, 14.7), (29.0, HW, 15.0), (42.5, HW, 14.6), (48.2, HW, 12.9), (51.6, 25.3, 10.4),
                 (54.7, 22.6, 7.3), (56.9, 18.0, 4.2), (57.9, 11.5, 2.0)])
COLS = np.array([(1, 0), (.962, .413), (.822, .747), (.568, .94), (.246, 1)])           # plan of the ends: share of half width, of reach
WIN0, WIN1, WROW = 29.0, 42.5, 4        # all big windows; the row of the lattice they fill in the ends
DOORX = (-16.0, 0.0)
ARCH = [(-8.0, 8.4), (-7.3, 11.6), (-5.2, 14.6), (21.2, 14.6), (23.3, 11.6), (24.0, 8.4)]
BAYS = ((-S, DOORX[0]), (DOORX[1], S))  # the walls beside the door, the same on both sides
SIDEWIN = [(-44.4, -34.4, WIN0, WIN1), (18.6, 44.4, WIN0, WIN1)]
KITCHENWIN = (-14.0, -2.0, 32.2, 37.6)  # left only
DOORWIN = (-12.6, -3.4, 32.2, 42.4)
STEPS, STEPSLOW = (4.0, 8.0, 12.0), (0.0, 4.8, 9.6)   # treads of the parked step, from the ground up
SEAMS = (-31.6, -16.8, .8, 17.0, 31.6)


# ---------------------------------------------------------------- polished aluminium

_ENV = np.array([(-1.1, 84, 86, 88), (-.55, 104, 105, 104), (-.24, 136, 135, 129), (-.10, 168, 167, 160), (-.045, 176, 176, 170), (-.03, 128, 134, 138), (.012, 140, 148, 154),
                 (.03, 200, 207, 212), (.10, 224, 229, 233), (.20, 216, 222, 228),
                 (.38, 184, 196, 208), (.62, 196, 206, 216), (1.0, 216, 222, 227), (1.6, 216, 222, 227)], float)


def _polish(c):
    """The surroundings mirrored in the skin, painted on: ground below, a dark line of trees, bright sky. Rivets along the joints."""
    x, y, h = c.P[:, 0], c.P[:, 1], c.P[:, 2] - 8
    ny, nx = c.n[1], c.n[0]
    end = np.abs(x) > S + .3
    key = np.floor(np.where(end, 0, (x + 64) / 16.2)) + 7 * round(nx * 3) + 3 * round(ny * 5)
    jit = (np.sin(key * 12.9898) * 43758.5453) % 1 - .5                 # every panel lies a little differently
    t = 1.10 * ny + .0105 * (y - 28.6) + .012 * jit + .10 * (M.fbm(c.P * [.10, .8, .10], 2.6, 5) - .5) * (1 - abs(ny))
    col = np.stack([np.interp(t, _ENV[:, 0], _ENV[:, k]) for k in (1, 2, 3)], 1)
    m = 1 + .05 * jit + .05 * (M.vnoise(c.P * ([.08, 1, 1] if abs(nx) < .7 else [1, 1, .08]), .5, 3) - .5)
    u = h if abs(ny) > .8 else y                                        # along an upright joint
    w = h if abs(nx) > .55 else x                                       # along a level joint

    def rivets(v, a):
        r = (a / 1.2) % 1
        return np.where((np.abs(v) < .125) & (r < .2), 1.20, np.where((v > -.36) & (v < -.125) & (r < .2), .78, 1.0))
    if not end.all():
        for s in SEAMS:
            d = x - s
            m = m * np.where(np.abs(d) < .125, .62, np.where(np.abs(d - .25) < .125, 1.10, 1.0)) * rivets(d - .62, u) * rivets(d + .62, u)
        m = m * rivets(np.abs(x) - 46.4, u)
    if abs(ny) < .4:
        for s in (14.9, 19.9, 26.6, 45.0, 47.4):
            m = m * rivets(y - s, w)
        m = m * np.where((np.abs(y - 45.6) < .125) & ~end, .70, 1.0)
    elif .35 < ny < .97:
        for s in (51.6, 54.7, 56.9):
            m = m * rivets(y - s + .5, w)
    return m, col


POLISH = M.Mat("polish", (206, 211, 216), pattern=_polish, grain=.010, mottle=.0, edge=.10, dirt=.55, ao=.8, seamless=True)
LID = POLISH.but(name="lid", seamless=False)
TRIM = M.ALU.but(name="brightwork", color=(206, 209, 213), density=3, grain=.02, edge=.12, dirt=.4, reflect="weak")
TRIMIN = M.ALU.but(name="trimin", color=(196, 198, 200), density=3, grain=.02, edge=.14, dirt=.05, reflect=None)
_BR = M.brushed(1)
GUARD = M.Mat("guard", (146, 150, 154), pattern=lambda c: np.where((c.P[:, 1] / .9) % 1 < .24, .74, 1.06) * _BR(c), grain=.03, edge=.10, dirt=.9)
GASKET = M.RUBBER.but(name="gasket", color=(36, 37, 41), density=2.5, dirt=.3, edge=.10)
BELLY = M.Mat("belly", (96, 100, 104), grain=.05, mottle=.10, edge=.08, dirt=1.4, density=1.6)
WELL = DARK.but(name="well", density=2, dirt=1.6)


def _glint(c):
    k, L = c.st[:, 0] + c.st[:, 1] * .8, c.size[0] + c.size[1] * .8
    return (np.abs(k - L * .36) < .22) | (np.abs(k - L * .36 - 1.1) < .11)


PANE = M.GLASS.but(name="pane", alpha=_glint, density=2.5)
TREAD = TREADPLATE.but(name="tread", density=5)
WHITEW = M.Mat("whitew", (226, 226, 218), density=3.5, grain=.02, mottle=.03, edge=.12, dirt=.3)
TEAL, CREAM = (47, 111, 115), (232, 222, 198)


def _ply(c):
    """Honey maple: long flames along the grain, fine pores, a soft satin sheen. Parts named long* have the grain level."""
    a = 0 if abs(c.n[1]) > .5 else 2 if c.part.name.startswith("longend") else 0 if c.part.name.startswith("long") else 1
    q = c.P.copy()
    q[:, a] *= .11
    w = M.vnoise(q, 1.5, 4)
    ring = np.abs((w * 5) % 1 - .5) * 2
    k = np.ones(3)
    k[a] = .1
    return (1 + .15 * (w - .5) + .07 * (ring - .5)) * (1 + .09 * (M.vnoise(c.P * k, .4, 9) - .5))


CRIB = M.Mat("crib", (120, 92, 62), pattern=lambda c: _planks(c), grain=.05, mottle=.07, edge=.12, dirt=.6, density=3, ao=.9)
PLY = M.Mat("maple", (214, 160, 94), pattern=_ply, grain=.018, mottle=.03, edge=.10, dirt=0, density=3, ao=.9)
PLYD = PLY.but(name="mapledark", color=(188, 132, 74), density=3.5)
CREAMP = M.Mat("creampanel", (238, 230, 210), grain=.012, mottle=.025, edge=.08, dirt=0, density=2, ao=.8)


def _planks(c):
    u = c.P[:, 2] / 2.67
    n = np.floor(u)
    e = np.abs(u - n - .5)
    L = 21.0
    s = c.P[:, 0] / L + (np.sin(n * 7.3) * 91.7) % 1
    k = np.floor(s)
    tone = 1 + .22 * ((np.sin(n * 12.99 + k * 4.7) * 43758.5) % 1 - .5)
    g = 1 + .22 * (M.vnoise(c.P * [.10, 1, 1] + (n * 5.3 + k * 2.1)[:, None], .55, 4) - .5)
    return np.where(e > .5 - .05, .60, np.where(np.abs(s - np.round(s)) * L < .14, .62, g * tone))


PLANK = M.Mat("plank", (166, 116, 68), pattern=_planks, grain=.03, mottle=.05, edge=.08, dirt=0, density=3, ao=.9)


def _weave(c):
    """Runner: cream with teal and rust bands towards the ends, small diamonds in the middle, dark selvage."""
    x, h = c.P[:, 0] - 7, c.P[:, 2] - 8
    o = np.full((len(x), 3), (214.0, 200, 170))
    r = 38 - np.abs(x)
    for a, b, col in ((2.0, 5.2, TEAL), (6.0, 6.8, (176, 92, 52)), (7.8, 8.6, TEAL)):
        o[(r > a) & (r < b)] = col
    d = np.abs((x / 5) % 1 - .5) * 5 + np.abs(h) * .8
    o[(r > 10) & (d < 1.9)] = TEAL
    o[(r > 10) & (d < 1.0)] = (206, 142, 70)
    o[np.abs(h) > 4.2] = (38, 88, 92)
    return ((np.floor(x / .25) + np.floor(h / .25)) % 2) * .10 + .94, o


RUNNER = M.Mat("runner", (214, 200, 170), pattern=_weave, grain=.04, mottle=.05, edge=.06, dirt=0, density=4, ao=.7)


def _folds(c):
    u, y = c.st[:, 0], c.P[:, 1]
    o = np.full((len(u), 3), np.nan)
    lo = y.min()
    o[(y > lo + 1.0) & (y < lo + 1.7)] = CREAM
    return .86 + .24 * (.5 + .5 * np.cos(u * 2 * math.pi / 1.7 + .5 * np.sin(y * .25))) + .05 * (((y / .4) % 1 < .5) - .5), o


DRAPE = M.Mat("drape", TEAL, density=3, pattern=_folds, grain=.03, mottle=.04, edge=.05, dirt=0, ao=.6)
DRAPE2 = DRAPE.but(name="drape2", pattern=lambda c: .84 + .30 * (.5 + .5 * np.cos(c.st[:, 0] * 2 * math.pi / .95)))
PIPING = M.Mat("piping", CREAM, grain=.03, edge=.10, dirt=0)
MESHV = M.Mat("meshv", (84, 86, 90), pattern=lambda c: np.where(((c.P[:, 0] / .8) % 1 < .35) | ((c.P[:, 2] / .8) % 1 < .35), 1.5, .55), grain=.02, edge=.05, dirt=0)
LOUV = BLK.but(name="louvre", pattern=M.louvres(.8))
SOLAR = M.Mat("solar", (24, 38, 74), density=4, grain=.02, edge=.05, dirt=.2,
              pattern=lambda c: np.where((np.abs((c.P[:, 0] / 2) % 1 - .5) > .43) | (np.abs((c.P[:, 2] / 2) % 1 - .5) > .43), 2.0, 1 + .3 * (M.vnoise(c.P, 3, 2) - .5)))


def _dome(c):
    """Ribbed glass of the round ceiling lamps (the one at x = -24; the other shares it)."""
    d = np.hypot(c.P[:, 0] + 24, c.P[:, 2] - 8)
    return 1.05 - .16 * M.smooth(d, 1.2, 4.2) - .07 * ((d / .8) % 1 < .4)


CLAMP = M.LAMP.but(name="ceilinglamp", color=(244, 238, 220), pattern=_dome, dirt=0, ao=.1)
CLAMP_ON = M.LAMP_ON.but(name="ceilingon", color=(255, 232, 178), pattern=lambda c: .52 + .48 * _dome(c))
AMBER_ON = M.LAMP_ON.but(name="amberon", color=(255, 176, 60))


def belt_gfx(c):
    y = c.P[:, 1]
    g = np.zeros(len(y), int)
    g[(y > 22.0) & (y < 22.45)] = 2
    if c.part.name.startswith("beltside"):
        g[M.lettering("FALX", (8.0, 23.95), .50)(c)] = 5
    elif c.part.name.startswith("beltend"):
        d = 1.0 if c.n[0] > 0 else -1.0
        m = M.text_mask("FALX")
        g[M.stamp(m, (0, 23.95 + 1.25, 8 + d * m.shape[1] * .25), (0, 0, -d), (0, -1, 0), .5)(c)] = 5
    return g


def _stripes(c):
    return np.where((c.P[:, 0] / 6.0) % 1 < .5, 0, 5)


BELT = painted("belt", wear=0, graphics=belt_gfx, density=4, dirt=.4, seamless=True)
BELTL = BELT.but(name="beltl", asym=True)
AWNING = painted("awning", grain=.03, mottle=.04, edge=.05, wear=0, dirt=.3, density=3, graphics=_stripes)
DECAL = painted("decal", wear=0, dirt=.3, density=3.704)


# ---------------------------------------------------------------- geometry of the shell

def ends_lattice():
    """Points of half a round end, (u, y, h) with u = distance beyond x = 48, made flat facet by facet with the joint held fast."""
    V = np.array([(b * u, y, a * h) for y, h, u in ROWS for a, b in COLS])
    F = K.grid(len(ROWS), len(COLS))
    fast = np.arange(len(V)) % len(COLS) == 0
    for _ in range(300):
        D, n = np.zeros_like(V), np.zeros(len(V))
        for f in F:
            f = list(f)
            Q = V[f]
            c = Q.mean(0)
            m = np.linalg.svd(Q - c)[2][2]
            D[f] -= ((Q - c) @ m)[:, None] * m
            n[f] += 1
        D[fast] = 0
        V = V + D / n[:, None]
    return V


EV = ends_lattice()
NC = len(COLS)


def ept(s, r, c, h=1):
    """Lattice point row r, column c of the end s (-1 front, +1 rear) as a model point; h = -1: right half."""
    u, y, z = EV[r * NC + c]
    return P(s * (S + u), y, h * z)


def outline(y):
    """Half width and the plan of the end (list of (h, u)) at height y."""
    k = int(np.clip(np.searchsorted(ROWS[:, 0], y) - 1, 0, len(ROWS) - 2))
    t = np.clip((y - ROWS[k, 0]) / (ROWS[k + 1, 0] - ROWS[k, 0]), 0, 1)
    A = EV[k * NC:(k + 1) * NC] * (1 - t) + EV[(k + 1) * NC:(k + 2) * NC] * t
    return A[0, 2], [(p[2], p[0]) for p in A]


def on_end(s, y, h):
    """Point and outward normal on the end s at height y, h from the centre."""
    def u(yy, hh):
        pl = outline(yy)[1][::-1]
        return np.interp(abs(hh), [p[0] for p in pl], [p[1] for p in pl])
    dy, dh = (u(y + .4, h) - u(y - .4, h)) / .8, (u(y, h + .4) - u(y, h - .4)) / .8
    n = np.array([s, -dy, -dh])
    return P(s * (S + u(y, h)), y, h), n / np.linalg.norm(n)


def flip(p):
    """The point's twin across the centre plane."""
    return p * [1, 1, -1] + [0, 0, 16]


def side_box(g, side, x0, x1, y0, y1, d0, d1, mat, open_=(), **kw):
    """Box on a side wall from d0 to d1 (distance from the centre plane); its back is not drawn. open_: more faces left out."""
    lo, hi = sorted((side * d0, side * d1))
    return g.box(P(x0, y0, lo), P(x1, y1, hi), mat, skip=("north" if side > 0 else "south",) + tuple(open_), **kw)[0]


def panel(g, x0, x1, y0, y1, h0, h1, side, mat, holes=(), inner=False, name="panel", sym=False):
    """Upright sheet on the side `side` between h0 < h1; only the face towards the outside (inner: towards the inside) is drawn.
    holes: polygons (x, y) cut out of it."""
    face = "south" if (side > 0) != inner else "north"
    lo, hi = (h0, h1) if side > 0 else (-h1, -h0)

    def cut(c):
        ok = np.ones(len(c.P), bool)
        for w in holes:
            ok &= ~inside(c.P[:, :2], w)
        return ok
    kw = dict(alpha=cut, edge=0, wear=0) if holes else {}
    p = g.box(P(x0, y0, lo), P(x1, y1, hi), mat.but(**kw), name=name, skip=[f for f in ("up", "down", "east", "west", "north", "south") if f != face])[0]
    if holes:
        p.occ = []                                       # stand-ins for the occlusion rays: columns that stop at the openings
        n = int((x1 - x0) / 1.2)
        w, ys = (x1 - x0) / n, np.arange(y0 + .1, y1, .2)
        for k in range(n):
            x = x0 + (k + .5) * w
            on = np.ones(len(ys), bool)
            for u in (x - w / 2, x, x + w / 2):
                q = np.stack([np.full(len(ys), u), ys], 1)
                for o in holes:
                    on &= ~inside(q, o)
            e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
            for a, z in zip(e[::2], e[1::2]):
                p.occ.append(((x - p.c[0], (ys[a] + ys[z - 1]) / 2 - p.c[1], 0), (w / 2, (ys[z - 1] - ys[a]) / 2, (h1 - h0) / 2 - .02)))
    if sym:
        g.parts.append(p.mirrored(p.name + "M"))


def under(parts):
    """Texels hidden by things standing on the part take the look of their open neighbours: no dark fringe around those."""
    for p in parts:
        p.occ = [((0, 0, 0), tuple(p.h))]


def octagon(x0, x1, y0, y1, r=1.6):
    return np.array([(x0 + r, y0), (x1 - r, y0), (x1, y0 + r), (x1, y1 - r), (x1 - r, y1), (x0 + r, y1), (x0, y1 - r), (x0, y0 + r)])


def moulding(g, pts, h0, h1, w, mat, side, closed=True, shift=0.0, name="trim", **kw):
    """Strip along (x, y) points on the side `side`, from h0 to h1, w wide; shift > 0 moves it outwards of a closed anticlockwise line."""
    pts = [np.asarray(p, float) for p in pts]
    if closed:
        pts = pts + [pts[0]]
    m, t = side * (h0 + h1) / 2, h1 - h0
    for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([d[1], -d[0]]) * shift
        e = .008 * (k % 2)
        g.beam(P(*(p + n), m), P(*(q + n), m), t - 2 * e, w - 2 * e, mat, ext=w * .21 + max(0, shift) * .4, name=name, **kw)


# ---------------------------------------------------------------- outside

def hull(g, V, F, mat=POLISH, name="end", **kw):
    """Riveted skin over the facets with a soft crease between them, no rims."""
    n = len(g.parts)
    K.skin(g, V, F, mat, name=name, ridge=mat, rim=False, back=False, flat=False, crease=9, ew=.38, **kw)
    for p in g.parts[n:]:
        if p.name.startswith(name + "e_"):
            p.skip |= {"north", "south"}                 # the flanks of the crease strips would mirror the bright sky


def turned(parts, g, tag="t"):
    """The parts turned by half a turn about the middle of the body (x = 0), sharing their textures: the rear end from the front one."""
    R = rot(0, 180, 0)
    for p in parts:
        q = p.copy(p.name + tag)
        q.c, q.R = np.array([-p.c[0], p.c[1], 16 - p.c[2]]), R @ p.R
        g.parts.append(q)


def end_shells(b):
    """The round ends: riveted facets, left out where the windows are; belt; stone guards at the front."""
    n0 = len(b.parts)
    V = [P(-S - u, y, h) for u, y, h in EV]
    face = {(r, c): (r * NC + c, r * NC + c + 1, (r + 1) * NC + c + 1, (r + 1) * NC + c) for r in range(len(ROWS) - 1) for c in range(NC - 1)}
    guard = [(r, c) for r in (1, 2) for c in (1, 2)]
    own = guard + [(WROW, 2), (WROW, 3)]
    kw = dict(out=lambda c: (np.sign(c[0]) * max(4, abs(c[0]) - 40), (c[1] - 32) * .8, c[2] - 8), along=(0, 0, 1))
    hull(b, V, [f for k, f in face.items() if k not in own], sym=True, **kw)
    W = []                                                                      # the flat strip down the middle, lapping over its neighbours
    for r in range(len(ROWS)):
        q = ept(-1, r, NC - 1) + [0, 0, .30]
        W += [q, flip(q)]
    hull(b, W, [(2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2) for r in range(len(ROWS) - 1) if r != WROW], name="endmid", **kw)
    for r, m, o in ((len(ROWS) - 1, POLISH, 1), (0, BELLY, -1)):               # crown and belly
        plate_of(b, -1, [(p[0], p[2]) for p in EV[r * NC:(r + 1) * NC]], ROWS[r, 0], o, m, "crown")
    for c in range(NC):
        belt_piece(b, -1, c, c < NC - 1)
    turned(b.parts[n0:], b)
    # front only: stone guards with bright edges
    for c in (1, 2):                                                            # column by column, so that the ribs run level
        t = ept(-1, 2, c + 1) - ept(-1, 2, c)
        hull(b, V, [face[k] for k in guard if k[1] == c], GUARD, "guard", sym=True, **{**kw, "along": t * [1, 0, 1]})
    for c in (1, 2, 3):
        for r in (1, 2):
            b.beam(ept(-1, r, c), ept(-1, r + 1, c), .5, .7, TRIM, up=(-1, 0, .5), sym=True, ext=.1, name="guardedge")
    for r in (1, 3):
        for c in (1, 2):
            b.beam(ept(-1, r, c), ept(-1, r, c + 1), .7, .5, TRIM, sym=True, ext=.1, name="guardedge")
    # rear only: plain panels in their place and beside the smaller window, lapping over the neighbours
    for k in guard + [(WROW, 2)]:
        q = np.array([ept(1, *divmod(i, NC)) for i in face[k]])
        d = q - q.mean(0)
        hull(b, q + d / np.linalg.norm(d, axis=1)[:, None] * .12, [(0, 1, 2, 3)], name="endrear", sym=True, **kw)
    for a, z in [((r, c), (r + 1, c)) for r in (1, 2) for c in (1, 2, 3)] + [((r, c), (r, c + 1)) for r in (1, 2, 3) for c in (1, 2)] + [((WROW, 2), (WROW + 1, 2)), ((WROW, 2), (WROW, 3)), ((WROW + 1, 2), (WROW + 1, 3))]:
        p, q = ept(1, *a), ept(1, *z)
        m = (p + q) / 2
        n = on_end(1, m[1], m[2] - 8)[1]
        b.beam(p - n * .11, q - n * .11, .36, .28, POLISH, up=n, sym=True, name="endcrease", skip=("east", "west", "down", "north", "south"))


def plate_of(g, s, q, y, up, mat, name):
    """Level plate in the end s with the outline q (list of (u, h), left half), seen from above (up 1) or below (-1)."""
    q = [(0, q[0][1])] + list(q)
    poly = np.array([(s * (S + u), h) for u, h in q] + [(s * (S + u), -h) for u, h in q[::-1]])
    a, z = sorted((s * S, s * (S + max(u for u, h in q))))
    w = max(h for u, h in q)
    y0, y1 = (y - .4, y) if up > 0 else (y, y + .4)
    p = g.box(P(a, y0, -w), P(z, y1, w), mat.but(alpha=lambda c: inside(c.P[:, [0, 2]] - [0, 8], poly), edge=0), name=name,
              skip=("down" if up > 0 else "up", "north", "south", "east", "west"))[0]
    p.occ = [((0, 0, 0), (p.h[0] * .8, .15, p.h[2] * .8))]


def belt_piece(b, s, c, sym):
    pl = outline(23.5)[1]
    (h0, u0), (h1, u1) = pl[c], pl[c + 1] if sym else (-pl[c][0], pl[c][1])
    p, q = P(s * (S + u0), 23.5, h0), P(s * (S + u1), 23.5, h1)
    d = (q - p) / np.linalg.norm(q - p)
    n = np.array([d[2], 0, -d[0]])
    n = n if n @ [s, 0, .3 * sym] > 0 else -n             # outwards
    e = .003 * (c % 2)
    back = "north" if frame_along(q - p)[:, 2] @ n > 0 else "south"
    b.beam(p + n * .02, q + n * .02, .62 - e, 4.0, BELT if sym else BELTL, sym=sym, ext=.10, skip=("east", "west", back), name="belt" if sym else "beltend")
    for y in (21.35, 25.65):
        o = np.array([0, y - 23.5, 0]) + n * .08
        b.beam(p + o, q + o, .84 - e, .42, TRIM, sym=sym, ext=.14, name="bead", skip=("east", "west"))


def body(b):
    # floor slab, belly pans, wheel wells
    b.box(P(-7.7, 14.9, -HI - .3), P(23.7, FL - .1, HI + .3), WELL, name="slab", skip=("up", "east", "west", "north", "south"))
    for x0, x1 in ((-S - .2, -7.6), (23.6, S + .2)):
        b.box(P(x0, Y0, -22.6), P(x1, Y0 + .5, 22.6), BELLY, name="bellypan", skip=("up", "north", "south"))
    b.box(P(-7.7, Y0, -17.6), P(23.7, Y0 + .5, 17.6), BELLY, name="bellypan", skip=("up", "north", "south"))
    b.box(P(-7.7, Y0, 17.2), P(23.7, 15, 17.6), WELL, sym=True, name="well", skip=("north", "up", "down"))
    for x in (-7.8, 23.4):
        b.box(P(x, Y0, 17.4), P(x + .4, 15, 25.6), WELL, sym=True, name="well", skip=("up", "down"))
    # lower skirt, open over the wheels
    for f in (0, 1):
        V = []
        for y, h, _ in ROWS[:3]:
            e = float(np.interp(y, [8.4, 11.6, 14.6], [-8.0, -7.3, -5.2]))
            V += [P(S, y, h), P(16 - e, y, h)] if f else [P(-S, y, h), P(e, y, h)]
        hull(b, V, [(0, 1, 3, 2), (2, 3, 5, 4)], name="skirt", out=(0, -.3, 1), sym=True)
    for side in (1, -1):
        moulding(b, ARCH, 25.0, 27.1, .9, TRIM, side, closed=False, name="arch")
        for x0, x1 in BAYS:
            belt_side(b, x0, x1, side)
    for x0, x1 in BAYS:
        panel(b, x0, x1, 14.45, 48.2, HO, HW, 1, POLISH, [octagon(*w) for w in SIDEWIN if x0 < w[0] < x1], name="wall", sym=True)
    panel(b, *DOORX, 14.45, 48.2, HO, HW, 1, POLISH, [octagon(*KITCHENWIN)], name="wall")
    belt_side(b, *DOORX, 1)
    panel(b, *DOORX, 14.45, 15.6, HO, HW, -1, POLISH, name="wallsill")
    # shoulders and roof
    up = [(HW, 48.2)] + [(h, y) for y, h, _ in ROWS[7:]]
    V = [P(x, y, h) for h, y in up for x in (-S, S)]
    hull(b, V, [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(4)], name="shoulder", out=(0, 1, 1), sym=True)
    b.box(P(-S, 57.5, 0), P(S, 57.9, 11.6), POLISH, sym=True, name="roof", skip=("down", "east", "west", "north", "south"))
    under(b.parts[-2:])
    # bright bands over the joints with the ends
    sec = [(h, y) for y, h, _ in ROWS[[0, 1, 2, 6, 7, 8, 9, 10]]]
    for x in (-S, S):
        for k, ((h0, y0), (h1, y1)) in enumerate(zip(sec[:-1], sec[1:])):
            b.beam(P(x, y0, h0), P(x, y1, h1), .7 - .01 * (k % 2), 1.5, TRIM, up=(1, 0, 0), sym=True, ext=.12, name="band", skip=("east", "west"))
        b.box(P(x - .75, 57.6, -11.6), P(x + .75, 58.24, 11.6), TRIM, name="band", skip=("north", "south", "down"))


def belt_side(g, x0, x1, side, h=HW, name="beltside"):
    ends = () if name == "beltdoor" else ("east", "west")
    side_box(g, side, x0, x1, 21.5, 25.5, h - .1, h + .33, BELTL, ("up", "down") + ends, name=name)
    for y in (21.35, 25.65):
        side_box(g, side, x0, x1, y - .21, y + .21, h - .1, h + .5, TRIM, ends, name="bead")


def window(b, box, side, h=HW, two=False, rail=True, sym=False):
    """Aluminium frame, black gasket, panes with glints. The opening is `box`."""
    x0, x1, y0, y1 = box
    o = octagon(*box)
    moulding(b, o, h - .5, h + .55, .9, TRIM, side, shift=.30, name="frame", sym=sym)
    moulding(b, o, h - .9, h + .30, .55, GASKET, side, shift=-.32, name="gasket", sym=sym)
    xs = [x0, (x0 + x1) / 2, x1] if two else [x0, x1]
    lo, hi = sorted((side * (h - .55), side * (h - .47)))
    for a, z in zip(xs[:-1], xs[1:]):
        b.box(P(a + .4, y0 + .4, lo), P(z - .4, y1 - .4, hi), PANE, name="glass", sym=sym, skip=("up", "down", "east", "west"))
    if two:
        lo, hi = sorted((side * (h - .9), side * (h + .32)))
        b.box(P(xs[1] - .45, y0, lo), P(xs[1] + .45, y1, hi), GASKET, sym=sym, name="mullion")
    if rail:
        side_box(b, side, x0 - .4, x1 + .4, y1 + 1.0, y1 + 1.35, h - .1, h + .95, TRIM, sym=sym, name="driprail")


def end_windows(b, draw):
    """The panorama: one pane per facet, black posts between them, bright rails above and below. draw: the drawn curtains.
    The rear window has the middle three of the five panes."""
    r0, r1 = WROW, WROW + 1

    def pane(c):
        mid = c == NC - 1
        q = [ept(-1, r0, c), ept(-1, r0, c, -1) if mid else ept(-1, r0, c + 1), ept(-1, r1, c, -1) if mid else ept(-1, r1, c + 1), ept(-1, r1, c)]
        ctr = sum(q) / 4
        ax = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
        n = np.cross(ax, q[3] - q[0])
        n /= -np.linalg.norm(n) * np.sign(n[0])
        up = np.cross(n, ax) * np.sign(np.cross(n, ax)[1])
        w, h = np.linalg.norm((q[0] + q[3] - q[1] - q[2]) / 2), np.linalg.norm((q[0] + q[1] - q[2] - q[3]) / 2)
        back = "north" if frame_along(ax, up)[:, 2] @ n > 0 else "south"
        for g, d, ww, hh, m, skip, nm in ((b, -.35, w - .5, h - .5, PANE, (), "glass"), (draw, -1.35, w + .8, h + 1.0, DRAPE, (back,), "drawn")):
            g.beam(ctr + n * d - ax * ww / 2, ctr + n * d + ax * ww / 2, .08, hh, m, up=up, sym=not mid, name=nm, skip=("up", "down", "east", "west") + skip)
        for p0, p1, k in ((q[0], q[1], -1), (q[3], q[2], 1)):
            b.beam(p0 + up * k * .25, p1 + up * k * .25, 1.0, 1.1, TRIM, up=up, sym=not mid, ext=.10, name="endrail")
            b.beam(p0 - up * k * .55 - n * .15, p1 - up * k * .55 - n * .15, .8, .55, GASKET, up=up, sym=not mid, ext=.06, name="endgasket")

    def post(c, s=-1, edge=False):
        n = np.array([s * (1.0 if c > 2 else .8), 0, (.65, .25, 0)[c - 2]])
        b.beam(ept(s, r0, c), ept(s, r1, c), 1.0 if edge else .9, 1.05 if edge else .8, TRIM if edge else GASKET, up=(-n[2] * s, 0, n[0] * s), sym=True, ext=.2 if edge else -.2, name="post")
    n0, d0 = len(b.parts), len(draw.parts)
    pane(NC - 1)
    pane(3)
    post(4)
    turned(b.parts[n0:], b)
    turned(draw.parts[d0:], draw)
    pane(2)
    post(3)
    post(2, edge=True)
    post(3, 1, True)


def details(b, left, on, brake):
    """Everything screwed to the outside. left: fittings only that side has; the wall behind them shares its texture with the other side."""
    m, px = M.text_mask("42"), 1.35
    w, h = m.shape[1] * px, m.shape[0] * px
    for d in (1, -1):
        f = M.stamp(m, (-24 - d * w / 2, 36.6 + h / 2, 0), (d, 0, 0), (0, -1, 0), px)
        p = side_box(b, d, -24 - w / 2, -24 + w / 2, 36.6 - h / 2, 36.6 + h / 2, HW - .1, HW + .07, DECAL.but(alpha=f, edge=0, asym=True), ("up", "down", "east", "west"), name="number")
        p.occ = [((0, 0, 0), (.01, .01, .01))]
    n = len(b.parts)
    locker(b, 1, -40, -27, 15.6, 20.2)
    q = b.parts[n:]
    q += b.instance(q, (68.5, 0, 0))
    b.parts += [p.mirrored(p.name + "M") for p in q]
    # left: the ice box vent, the cooker's flue, power and water
    vent(left, 1, 4.6, 12.4, 33.0, 41.4)
    vent(left, 1, -29.4, -25.4, 43.0, 45.2)
    side_box(left, 1, 4.2, 7.0, 16.6, 19.2, HW - .1, HW + .35, WHITEW, name="inlet")
    side_box(left, 1, 4.6, 6.6, 17.0, 18.5, HW + .3, HW + .5, DARK, name="inletlid")
    left.cyl(P(10.4, 17.9, HW + .2), "z", 1.1, .7, TRIM, sides=12, name="filler")
    left.cyl(P(10.4, 17.9, HW + .5), "z", .6, .6, BLK, sides=8, name="fillercap")
    # right: porch lamp, grab rail, fold-down table
    side_box(b, -1, 1.9, 4.3, 40.6, 43.6, HW - .1, HW + .5, TRIM, name="porchbase")
    side_box(b, -1, 2.2, 4.0, 40.9, 43.3, HW + .4, HW + 1.2, M.LAMP, name="porchlamp")
    b.path([P(2.9, 27.6, -HW), P(2.9, 27.6, -HW - 1.5), P(2.9, 37.4, -HW - 1.5), P(2.9, 37.4, -HW)], .6, M.CHROME, name="grabrail")
    side_box(b, -1, 6.2, 15.0, 28.2, 36.2, HW - .1, HW + .45, TRIM, name="tableframe")
    side_box(b, -1, 6.7, 14.5, 28.7, 35.7, HW + .3, HW + .62, LID, name="tableleaf")
    side_box(b, -1, 9.6, 11.6, 34.3, 35.0, HW + .5, HW + .85, M.DARKMETAL, name="tablelatch")
    # clearance lamps in the front and rear brow, side markers
    for s, m, o in ((-1, AMBER, AMBER_ON), (1, M.TAIL, M.TAIL_ON)):
        for h in (0, 3.0, 13.0):
            p, n = on_end(s, 55.8 if h < 4 else 54.6, h)
            w = np.array([0, 0, 1.0]) - n * n[2]
            w /= np.linalg.norm(w)
            up = np.cross(n, w) * (1 if np.cross(n, w)[1] > 0 else -1)
            for g, d, a, t, hh, mm, nm in ((b, .1, 1.0, .6, 1.1, TRIM, "brow"), (b, .35, .75, .6, .7, m, "browlens"), (on, .39, .75, .6, .71, o, "browon")):
                g.beam(p - w * a + n * d, p + w * a + n * d, t, hh, mm, up=up, sym=h > 0, name=nm)
        side_box(b, 1, s * 45.6 - 1, s * 45.6 + 1, 17.0, 18.2, HW - .1, HW + .3, m, name="marker", sym=True, density=8)
        side_box(on, 1, s * 45.6 - .95, s * 45.6 + .95, 17.05, 18.15, HW, HW + .36, o, name="markeron", sym=True)
    awning(b)
    roof(b)
    rear(b, on, brake)
    # frame and tanks under the belly
    b.box(P(-S - 7, 6.4, 9.0), P(S + 9, 8.4, 10.6), SUB, sym=True, name="rail", density=3)
    for x in (-44, -28, 30, 45):
        b.box(P(x - .8, 6.9, -9.2), P(x + .8, 8.4, 9.2), SUB, name="cross", density=3)
    for x in (-35.5, 37.5):
        b.box(P(x - 4.5, 5.6, -7.4), P(x + 4.5, 8.4, 7.4), M.PLASTIC_GREY, name="tank", density=3)
    b.cyl(P(37.5, 5.4, 5.0), "y", .8, 1.0, BLK, sides=8, name="drain")
    for x in AXLES:
        b.box(P(x + ARM[0] - .8, 6.1, -18.0), P(x + ARM[0] + .8, 7.7, 18.0), ZINC, name="axletube", density=3)
        b.box(P(x + ARM[0] - 1.4, 5.7, 8.6), P(x + ARM[0] + 1.4, 7.9, 11.0), SUB, sym=True, name="axleplate")


def locker(b, side, x0, x1, y0, y1):
    side_box(b, side, x0, x1, y0, y1, HW - .1, HW + .16, GASKET, name="lockergap")
    side_box(b, side, x0 + .28, x1 - .28, y0 + .28, y1 - .28, HW, HW + .30, LID, name="locker")
    for x in (x0 + 2.4, x1 - 2.4):
        side_box(b, side, x - .7, x + .7, y1 - 1.6, y1 - .8, HW + .2, HW + .62, M.CHROME, name="lockerlatch")


def vent(b, side, x0, x1, y0, y1):
    side_box(b, side, x0, x1, y0, y1, HW - .1, HW + .38, TRIM, name="ventframe")
    side_box(b, side, x0 + .5, x1 - .5, y0 + .5, y1 - .5, HW, HW + .46, LOUV, name="vent", density=6)


def awning(b):
    """Rolled up in its cradle over the door, with the arms folded down along the wall."""
    y, h, L = 50.9, -28.5, 46.2
    end = M.PLASTIC_GREY.but(name="awnend", color=(190, 192, 194))
    b.cyl(P(0, y, h), "x", 1.75, 2 * L - 1.6, AWNING, cap=end, sides=12, name="awning")
    for x in (L, -L):
        b.cyl(P(x, y, h), "x", 2.0, 1.0, end, sides=12, name="awningcap")
    n = len(b.parts)
    b.box(P(x - .45, 48.4, -28.6), P(x + .45, 50.4, -25.8), TRIM, name="awningarm")
    b.box(P(x - .45, 16.2, -HW - 1.0), P(x + .45, 49.6, -HW - .35), TRIM, name="awningarm")
    b.box(P(x - .25, 18.0, -HW - 1.3), P(x + .25, 44.0, -HW - .9), CAGE, name="awningstrut")
    for yy in (20.4, 31.0, 46.6):
        b.box(P(x - .7, yy - .5, -HW - .5), P(x + .7, yy + .5, -HW + .1), M.DARKMETAL, name="awningfoot")
    b.instance(b.parts[n:], (2 * L, 0, 0))
    b.box(P(-L, 52.15, -26.8), P(L, 52.7, -25.2), TRIM, name="awningrail", rot_=(-30, 0, 0))
    b.box(P(-L + .8, 48.3, -30.0), P(L - .8, 50.0, -29.8), AWNING, name="valance")
    for x in (-24.0, 21.0):
        b.box(P(x - .5, 48.9, -30.5), P(x + .5, 53.0, -26.6), BLK, name="awningstrap")


def roof(b):
    y = 57.9
    # air conditioner
    b.box(P(1.2, y - .2, -6.4), P(14.8, y + .7, 6.4), BLK, name="acbase")
    b.box(P(1.6, y + .6, -6.0), P(14.4, y + 3.4, 6.0), WHITEW, name="ac")
    b.box(P(2.6, y + 3.3, -5.0), P(13.4, y + 4.7, 5.0), WHITEW, name="ac")
    for x, r in ((2.15, -40), (13.85, 40)):
        b.box(P(x - .25, y + 3.14, -5.6), P(x + .25, y + 4.76, 5.6), WHITEW, rot_=(0, 0, r), name="acslope")
    b.box(P(4.2, y + 1.1, -6.12), P(11.8, y + 3.0, 6.12), LOUV, name="aclouvre", skip=("up", "down", "east", "west"))
    b.box(P(14.3, y + 1.1, -4.4), P(14.55, y + 3.0, 4.4), LOUV, name="aclouvre", skip=("west",))
    # two roof vents, lids a hand's breadth open
    for x in (-8.0, 40.0):
        b.box(P(x - 3.4, y - .2, -3.4), P(x + 3.4, y + .9, 3.4), TRIM, name="skylight")
        b.box(P(x - 2.9, y + .85, -2.9), P(x + 2.9, y + 1.2, 2.9), DARK, name="skylightmesh", skip=("down",))
        for d, w in ((0, 3.7), (.45, 2.9)):
            b.box(P(x - w, y + 1.55 + d, -w), P(x + w, y + 2.0 + d, w), WHITEW, rot_=(0, 0, 5), name="skylightlid")
        b.box(P(x + 2.4, y + .9, -.3), P(x + 2.8, y + 2.0, .3), M.STEEL, name="skylightstay")
    # solar panel on feet, plumbing vent
    b.box(P(17.4, y + .6, -7.0), P(32.4, y + 1.05, 7.0), SOLAR, face_mats={"down": DARK}, name="solar", skip=("north", "south", "east", "west"))
    for h in (-6.9, 6.5):
        b.box(P(17.2, y + .5, h - .15), P(32.6, y + 1.2, h + .55), TRIM, name="solarframe")
    for x in (17.2, 31.95):
        b.box(P(x, y + .51, -7.0), P(x + .65, y + 1.19, 7.0), TRIM, name="solarframe")
    for x in (18.4, 31.4):
        b.box(P(x - .6, y - .2, 6.2), P(x + .6, y + .7, 7.8), SUB, sym=True, name="solarfoot")
    b.cyl(P(-26.0, y + .7, 7.0), "y", .8, 1.8, WHITEW, sides=8, name="pipe")
    b.cyl(P(-26.0, y + 1.8, 7.0), "y", 1.15, .5, WHITEW, sides=8, name="pipecap")
    # aerial, folded flat
    b.cyl(P(-36.0, y + .3, 0), "y", 1.6, .9, TRIM, sides=12, name="aerialbase")
    b.beam(P(-36.0, y + 1.0, 0), P(-22.5, y + .9, 0), .7, .5, TRIM, name="aerialarm")
    b.beam(P(-23.0, y + 1.2, -5.0), P(-23.0, y + 1.2, 5.0), 1.5, .5, WHITEW, name="aerial")


def rear(b, on, brake):
    # round lamps in chrome rims: big tail and brake lamp, small indicator and reverse lamp
    for h, y, r, m, tail in ((12.6, 16.6, 2.0, M.TAIL.but(name="tailred", color=(188, 28, 24), ao=.2), True), (8.5, 17.4, 1.25, M.INDICATOR.but(ao=.2), False), (8.5, 14.6, .95, M.LAMP, False)):
        x = on_end(1, y, h)[0][0]
        b.cyl(P(x - .3, y, h), "x", r + .45, 1.7, M.CHROME, sides=12, sym=True, name="bezel")
        b.cyl(P(x + .35, y, h), "x", r, .7, m, sides=12, sym=True, name="lens")
        if tail:
            on.ring(P(x + .42, y, h), "x", r - .02, r * .42, .70, M.TAIL_ON, sides=12, sym=True, name="tailon", skip=("up", "down", "west"))
            brake.cyl(P(x + .44, y, h), "x", r * .62, .70, M.BRAKE_ON, sides=8, sym=True, name="brakeon")
    # boot lid with the number plate, bumper with a tread on top
    p, n = on_end(1, 17.4, 0)
    up = (-n[1], n[0], 0)
    b.beam(p - [0, 0, 5.9], p + [0, 0, 5.9], .4, 5.2, GASKET, up=up, name="boot")
    b.beam(p + [.06, 0, -5.6], p + [.06, 0, 5.6], .5, 4.6, LID, up=up, name="bootlid")
    plate(b, p[0] + .35, 16.6, 0)
    b.box(P(p[0] + .2, 18.9, -1.0), P(p[0] + .8, 19.4, 1.0), M.CHROME, name="boothandle")
    b.box(P(S + 11.8, 8.0, -14.5), P(S + 15.6, 10.4, 14.5), SUB, density=3, face_mats={"up": TREAD}, name="bumper")
    b.beam(P(S + 13.7, 9.2, 14.4), P(S + 6.6, 9.2, 23.6), 3.2, 2.38, SUB, density=3, face_mats={"up": TREAD}, sym=True, ext=.5, name="bumper")
    b.box(P(S + 15.5, 8.5, -14.4), P(S + 15.9, 9.9, 14.4), M.RUBBER, name="bumperpad")
    for h in (5.0, 9.8):
        b.box(P(S + 6, 6.6, h - .7), P(S + 13, 8.1, h + .7), SUB, sym=True, name="bumperstay")
    b.box(P(S + 13.4, 5.3, 12.4), P(S + 13.7, 8.1, 15.0), BLK, sym=True, name="reflexplate")
    reflector(b, S + 13.75, 6.5, 13.7, .9)


# ---------------------------------------------------------------- door, step, jacks

def door(d, din, drawn):
    """The leaf, closed: outside h = -26.6, inside -24.1, filling the opening. din: what only shows from inside."""
    x0, x1, y0, y1 = DOORX[0] + .05, DOORX[1] - .05, 16.03, 47.97
    w = octagon(*DOORWIN)
    panel(d, x0, x1, y0, y1, 26.1, 26.55, -1, POLISH, [w], name="leaf")
    for a, z in (((x0, y0), (x0 + .5, y1)), ((x1 - .5, y0), (x1, y1)), ((x0 + .5, y0), (x1 - .5, y0 + .5)), ((x0 + .5, y1 - .5), (x1 - .5, y1))):
        d.box(P(*a, -26.5), P(*z, -24.1), TRIM, name="leafedge")
    # a raised seam all round, with the belt running across
    moulding(d, octagon(x0 + .9, x1 - .9, y0 + .9, y1 - .9, 2.2), 26.3, 26.75, .5, TRIM, -1, name="leafbead")
    belt_side(d, x0, x1, -1, 26.55, name="beltdoor")
    window(d, DOORWIN, -1, h=26.5, rail=False)
    side_box(d, -1, -3.6, -1.2, 26.9, 30.7, 26.4, 27.0, M.CHROME, name="lockplate")
    side_box(d, -1, -4.6, -1.8, 28.9, 29.7, 26.4, 27.7, M.CHROME, name="handle")
    side_box(d, -1, -2.8, -2.0, 27.4, 28.2, 26.4, 27.12, M.DARKMETAL, name="keyhole")
    panel(din, x0 + .3, x1 - .3, y0 + .3, y1 - .3, HI + .1, HI + .5, -1, PLY, [w], inner=True, name="leafin")
    moulding(din, w, 23.95, 24.5, .8, TRIMIN, -1, shift=.25, name="casing")
    reveal(din, DOORWIN, 24.4, 26.1, -1)
    din.box(P(-3.9, 27.4, -24.3), P(-1.6, 30.2, -23.8), M.CHROME, name="lockin")
    din.box(P(-5.0, 28.5, -24.4), P(-2.2, 29.1, -23.74), M.CHROME, name="handlein")
    din.box(P(-12.4, 18.6, -24.4), P(-3.6, 23.4, -23.85), PLYD, name="longpocket")
    net = M.Mat("net", (60, 58, 54), pattern=lambda c: np.where(((c.P[:, 0] + c.P[:, 1]) % .9 < .3) | ((c.P[:, 0] - c.P[:, 1]) % .9 < .3), 1.6, .8), dirt=0)
    din.box(P(-11.8, 20.0, -24.3), P(-4.2, 22.8, -23.80), net, name="pocketnet", skip=("up", "down", "north", "east", "west"))
    x0, x1, y0, y1 = DOORWIN
    drawn.box(P(x0 - .4, y0 - .4, -25.5), P(x1 + .4, y1 + .4, -25.3), DRAPE, name="drawndoor", skip=("south", "up", "down", "east", "west"))


def open_leaf(src, dst):
    """The leaf swung out by 90 degrees, along the front border of the door cells."""
    R = rot(0, 90, 0)
    for g in src:
        for p in g.parts:
            q = p.copy(p.name + "o")
            q.c, q.R = np.array([p.c[2] + 3.1, p.c[1], -p.c[0] - 32.0]), R @ p.R
            dst.parts.append(q)


def door_frame(b, lin):
    """Bright frame around the opening, hinges at the front edge, threshold."""
    x0, x1 = DOORX
    for a, z in ((x0 - .9, x0), (x1, x1 + .9)):
        b.box(P(a, 15.2, -HW - .35), P(z, 49.0, -HW + .3), TRIM, name="doorframe")
    b.box(P(x0 - .9, 48.0, -HW - .36), P(x1 + .9, 49.0, -HW + .6), TRIM, name="doorframe")
    b.box(P(x0 - .9, 49.0, -HW - 1.1), P(x1 + .9, 49.35, -HW + .3), TRIM, name="doorhood")
    for y in (20.0, 31.0, 44.0):
        b.cyl(P(x0 - .35, y, -HW - .55), "y", .42, 2.4, M.CHROME, sides=8, name="hinge")
    b.box(P(x0, 15.35, -HW - .7), P(x1, FL, -HI + .02), TREAD, name="threshold", skip=("south",))
    for a, z, f in ((x0 - .45, x0, "west"), (x1, x1 + .45, "east")):
        lin.box(P(a, FL, -HW + .1), P(z, CE, -HI), TRIMIN, name="jamb", skip=("up", "down", "north", "south", f))
    lin.box(P(x0, CE, -HW + .1), P(x1, CE + .45, -HI + .2), TRIMIN, name="jamb", skip=("east", "west", "north", "south", "up"))


def step(up, down, low):
    """Towed: one tread, folded up. Parked: three treads down to the ground, or (low) to ground that is half a block lower."""
    x0, x1 = -14.6, -1.4
    up.box(P(x0, 6.9, -25.4), P(x1, 7.6, -18.6), TREAD, name="treadup")
    for x in (x0 - .1, x1 - .4):
        up.box(P(x, 5.9, -25.0), P(x + .5, 8.3, -18.0), SUB, name="stepside")
    for g, ys, foot in ((down, STEPS, 0.0), (low, STEPSLOW, -8.0)):
        for (h0, h1), y in zip(((-40.0, -35.6), (-36.0, -31.2), (-31.6, -26.2)), ys):
            g.box(P(x0, y - .6, h0), P(x1, y, h1), TREAD, name="tread")
            g.box(P(x0 - .02, y - 1.05, h0 - .15), P(x1 + .02, y - .05, h0 + .25), TRIM, name="treadnose")
        for x in (x0 - .15, x1 - .35):
            g.beam(P(x + .25, ys[2] - 1.6, -27.0), P(x + .25, max(ys[0] - 1.7, foot + .9), -39.0), .5, 1.5, SUB, name="stringer")
            g.box(P(x + .02, foot + .6, -39.4), P(x + .48, ys[0] - .3, -38.4), SUB, name="stepleg")
            g.box(P(x - .15, foot, -40.0), P(x + .65, foot + .7, -37.8), BLK, name="stepfoot")
            g.box(P(x, 6.0, -27.4), P(x + .5, max(8.3, ys[2] - .5), -21.0), SUB, name="stepside")


def cribs(g):
    """Timber under the wheels, the jacks and the stand where the ground is half a block lower."""
    for x in (-3.4, 5.6, 14.6):
        g.box(P(x, -8, 17.6), P(x + 5.2, -4, 27.6), CRIB, sym=True, name="crib")
    g.box(P(-4.6, -4, 19.2), P(21.0, 0, 25.8), CRIB, sym=True, name="crib")
    for x in (-41.0, 43.0):
        g.box(P(x - 3.2, -8, 15.6), P(x + 3.2, -4, 22.8), CRIB, sym=True, name="crib")
        g.box(P(x - 2.6, -4, 16.6), P(x + 2.6, 0, 21.8), CRIB, sym=True, name="crib")
    g.box(P(-81.0, -8, 3.2), P(-76.2, 0, 8.0), CRIB, name="crib")


def jacks(up, down):
    """Scissor jacks at the four corners."""
    y1 = 8.2
    x = -41.0
    for g, foot in ((up, 6.0), (down, 0.0)):
        y0 = foot + .5
        m = (y0 + y1) / 2
        r = math.sqrt(4.6 ** 2 - (m - y0) ** 2)
        g.box(P(x - 1.6, y1 - .3, 18.0), P(x + 1.6, y1 + .2, 20.4), ZINC, sym=True, name="jackplate")
        for d in (-r, r):
            g.beam(P(x, y1 - .4, 19.2), P(x + d, m, 19.2), 1.3, .7, ZINC, sym=True, name="jackarm")
            g.beam(P(x + d, m, 19.2), P(x, y0, 19.2), 1.1, .7, ZINC, sym=True, name="jackarm")
        g.tube(P(x - r - .8, m, 19.2), P(x + r + .8, m, 19.2), .32, M.STEEL, sides=4, sym=True, name="jackscrew")
        g.box(P(x - 1.9, foot, 17.6), P(x + 1.9, foot + .55, 20.8), M.DARKMETAL, sym=True, name="jackfoot")
        g.instance(list(g.parts), (84, 0, 0))


# ---------------------------------------------------------------- inside

def reveal(g, box, h0, h1, side, mat=PLYD, sym=False):
    """The four faces of a window opening between the lining and the skin."""
    x0, x1, y0, y1 = box
    lo, hi = sorted((side * h0, side * h1))
    e = .5
    g.box(P(x0 - e, y0 - e, lo), P(x1 + e, y0, hi), mat, sym=sym, name="longreveal", skip=("down", "north", "south", "east", "west"))
    g.box(P(x0 - e, y1, lo), P(x1 + e, y1 + e, hi), mat, sym=sym, name="longreveal", skip=("up", "north", "south", "east", "west"))
    g.box(P(x0 - e, y0, lo), P(x0, y1, hi), mat, sym=sym, name="reveal", skip=("west", "north", "south", "up", "down"))
    g.box(P(x1, y0, lo), P(x1 + e, y1, hi), mat, sym=sym, name="reveal", skip=("east", "north", "south", "up", "down"))


def side_curtains(tied, drawn, box, sym):
    """drawn: folds from edge to edge; tied: a bunch at each side with a cream band, a pleated valance."""
    x0, x1, y0, y1 = box

    def b(g, xa, xb, ya, yb, h0, h1, mat, name, skip=()):
        xa, xb = sorted((xa, xb))
        g.box(P(xa, ya, h0), P(xb, yb, h1), mat, name=name, skip=skip, sym=sym)
    b(drawn, x0 - .4, x1 + .4, y0 - .4, y1 + .4, 25.0, 25.2, DRAPE, "drawn", ("up", "down", "east", "west", "north"))
    H = y1 - y0
    if H < 7:                                            # kitchen window: a short valance only
        b(tied, x0, x1, y1 - 1.7, y1 - .05, 24.5, 25.1, DRAPE2, "valance", ("up",))
        b(tied, x0, x1, y1 - 1.95, y1 - 1.65, 24.47, 25.13, PIPING, "valancehem")
        return
    b(tied, x0 + .02, x1 - .02, y1 - 2.3, y1 - .05, 24.35, 25.15, DRAPE2, "valance", ("up", "east", "west"))
    b(tied, x0 + .02, x1 - .02, y1 - 2.6, y1 - 2.25, 24.32, 25.18, PIPING, "valancehem", ("east", "west"))
    yt = y0 + H * .36
    for x, d in ((x0, 1), (x1, -1)):
        for w, a, z in ((2.7, yt + 2.6, y1 - 2.0), (2.1, yt + .5, yt + 2.7), (2.0, y0 + .02, yt - .4)):
            b(tied, x, x + d * w, a, z, 24.45, 25.05, DRAPE2, "tied", ("up", "down"))
        b(tied, x, x + d * 1.6, yt - .5, yt + .6, 24.41, 25.09, PIPING, "tieband")


def lining(b, lin, tied, drawn, lens):
    # floor and runner (its centre lies below y = 16, so it belongs to the floor cells)
    under(lin.box(P(-S - .4, 15.5, -24.3), P(S + .4, FL, 24.3), PLANK, name="floor", skip=("down", "east", "west", "north", "south")))
    lin.box(P(-31, 15.6, -4.9), P(45, FL + .16, 4.9), RUNNER, name="runner", skip=("down",))
    fringe = PIPING.but(name="fringe", pattern=lambda c: np.where((c.P[:, 2] / .6) % 1 < .55, 1.0, .45))
    for a, z in ((-31.9, -31), (45, 45.9)):
        lin.box(P(a, 15.6, -4.9), P(z, FL + .10, 4.9), fringe, name="fringe", skip=("down",))
    # walls
    def bar(xa, xb, ya, yb, h, name, sym, *skip):
        lin.box(P(xa, ya, h), P(xb, yb, 24.3), TRIMIN, name=name, sym=sym, skip=("south",) + skip)
    for x0, x1, sym in [(*x, True) for x in BAYS] + [(*DOORX, False)]:
        panel(lin, x0 - .4 * (x0 == -S), x1 + .4 * (x1 == S), FL, CE, HI, 24.45, 1, PLY, [octagon(*w) for w in SIDEWIN + [KITCHENWIN] if x0 < w[0] < x1], inner=True, name="lining", sym=sym)
        bar(x0, x1, FL, FL + .9, 23.82, "skirting", sym, "down", "east", "west")
        bar(x0, x1, CE - .8, CE, 23.82, "cornice", sym, "up", "east", "west")
    for x in (-32, -16.36, .36, 16, 32):
        for a, z in ([(FL + .9, WIN0 - 1.2), (WIN1 + 1.2, CE - .8)] if 18 < x < 45 else [(FL + .9, CE - .8)]):
            bar(x - .35, x + .35, a, z, 23.90, "strip", True, "up", "down")
    for w in SIDEWIN + [KITCHENWIN]:
        kw = dict(sym=w is not KITCHENWIN)
        window(b, w, 1, two=w[1] - w[0] > 20, rail=w[3] - w[2] > 7, **kw)
        moulding(lin, octagon(*w), 23.78, 24.5, .9, TRIMIN, 1, shift=.30, name="casing", **kw)
        reveal(lin, w, 24.3, HO, 1, **kw)
        side_curtains(tied, drawn, w, **kw)
    for s in (-1, 1):
        end_wall(lin, s)
    # ceiling, ribs, lamps, grilles
    under(lin.box(P(-S - .4, CE, 0), P(S + .4, CE + .5, 24.4), CREAMP.but(seamless=True, edge=0, ao=.45), sym=True, name="ceiling", skip=("up", "east", "west", "north", "south")))
    rib = CREAMP.but(name="rib", color=(222, 212, 188), density=3)
    for x in (-40, -32, -16, 0, 16, 32, 40):
        lin.box(P(x - .4, CE - .18, -23.8), P(x + .4, CE + .3, 23.8), rib, name="rib", skip=("up", "north", "south"))
    x, n0 = -24.0, len(lin.parts)
    kw = dict(sides=16, density=3)
    lin.cyl(P(x, CE + .1, 0), "y", 4.6, .66, TRIMIN, name="lampring", **kw)
    lin.cyl(P(x, CE + .1, 0), "y", 3.9, .74, CLAMP, name="lamplens", **kw)
    lens.cyl(P(x, CE + .1, 0), "y", 3.92, .78, CLAMP_ON, name="lampon", **kw)
    for p in lin.parts[n0:] + lens.parts:
        p.skip.add("east")                               # the upper end
    lin.instance(lin.parts[n0:], (48, 0, 0))
    lens.instance(list(lens.parts), (48, 0, 0))
    slots = LOUV.but(name="louvrein", color=(214, 208, 194), pattern=lambda c: np.where((c.P[:, 0] / .9) % 1 < .4, .35, 1.05), dirt=0)
    for x, m, w in ((-8.0, MESHV, 3.4), (8.0, slots, 4.4)):
        lin.box(P(x - w, CE - .2, -w), P(x + w, CE + .3, w), TRIMIN, name="grilleframe", skip=("up",))
        lin.box(P(x - w + .6, CE - .24, -w + .6), P(x + w - .6, CE + .3, w - .6), m, name="grille", skip=("up", "east", "west", "north", "south"))
    side_box(lens, -1, 2.18, 4.02, 40.88, 43.32, HW + .45, HW + 1.24, M.LAMP_ON, name="porchon")


def end_wall(lin, s):
    """Inner wall of an end with the window niche behind it: sill, soffit, cheeks, curtains tied back."""
    c = 2 if s < 0 else 3
    q0, q1 = ([(EV[r * NC + k][0] - .35, EV[r * NC + k][2] - .15) for k in range(c, NC)] for r in (WROW, WROW + 1))
    hw = q0[0][1]
    face, back = ("east", "west") if s < 0 else ("west", "east")

    def bx(d0, d1, y0, y1, h0, h1, mat, name, skip=(), sym=False):
        a, z = sorted((s * (S + d0), s * (S + d1)))
        lin.box(P(a, y0, h0), P(z, y1, h1), mat, name=name, skip=skip, sym=sym)
    only = tuple(f for f in ("up", "down", "east", "west", "north", "south") if f != face)
    if s > 0:                                            # shared from the back, whose trims are the shorter ones
        n0 = len(lin.parts)
        bx(.03, .5, FL, WIN0, -24.03, 24.03, PLY, "longend", only)
        bx(.03, .5, WIN1, CE, -24.03, 24.03, PLY, "longend", only)
        under(lin.parts[n0:])
        turned(lin.parts[n0:], lin)
    bx(.03, .5, WIN0, WIN1, hw, 24.03, PLY, "longend", only, True)
    for y0, y1, h in ((FL, FL + .9, 24), (CE - .8, CE, 24), (WIN0 - 1.0, WIN0, hw + .9), (WIN1, WIN1 + .9, hw + .9)):
        bx(-.18, .3, y0, y1, -h, h, TRIMIN, "endtrim", (back, "north", "south"))
    bx(-.17, .3, WIN0, WIN1, hw, hw + .9, TRIMIN, "endtrim", (back, "up", "down"), True)
    for q, y, o, m in ((q0, WIN0, 1, PLYD.but(name="sill")), (q1, WIN1, -1, CREAMP)):
        plate_of(lin, s, q, y, o, m, "niche")
    e = q0[0][0]
    bx(0, e - .1, WIN0, WIN1, hw, hw + .4, CREAMP, "cheek", ("up", "down", "south", "east", "west"), True)
    yt, xe = WIN0 + 4.8, e - .9
    for w, a, z in ((2.6, yt + 2.4, WIN1 - .1), (1.9, yt + .5, yt + 2.5), (2.0, WIN0 + .02, yt - .3)):
        bx(xe - 2.4, xe, a, z, hw - w, hw - .02, DRAPE2, "tied", ("south", "up", "down"), True)
    bx(xe - 2.45, xe + .05, yt - .4, yt + .6, hw - 1.7, hw - .02, PIPING, "tieband", ("south",), True)
    u, hv = EV[(WROW + 1) * NC + 3][0] - 1.5, 14.4 if s < 0 else hw - .1
    bx(u, u + .5, WIN1 - 2.0, WIN1 - .02, -hv, hv, DRAPE2, "valance", ("up",))
    bx(u - .03, u + .53, WIN1 - 2.3, WIN1 - 1.95, -hv, hv, PIPING, "valancehem")
    niche_things(lin, s)


def niche_things(g, s):
    """A few things on the window sills: books, a radio, a cactus; a lantern and folded blankets at the back."""
    y = WIN0

    def mat(name, col, **kw):
        return M.Mat(name, col, **{**dict(grain=.04, edge=.18, dirt=0), **kw})

    def bx(d0, d1, y0, y1, h0, h1, m, name, **kw):
        a, z = sorted((s * (S + d0), s * (S + d1)))
        g.box(P(a, y + y0, h0), P(z, y + y1, h1), m, name=name, **kw)
    dark = M.DARKMETAL.but(dirt=0)
    if s < 0:
        z = -13.0
        for w, t, col in ((.9, 5.6, (150, 62, 44)), (.8, 5.0, (62, 96, 112)), (1.1, 6.0, (196, 156, 84)), (.8, 5.2, (74, 98, 66)), (.9, 5.5, (222, 206, 172))):
            bx(5.8, 9.6, 0, t, z, z + w, mat("book", col, pattern=lambda c: np.where(np.abs((c.P[:, 1] / 2.4) % 1 - .5) < .07, 1.5, 1)), "book",
               face_mats={"up": mat("pages", (226, 214, 184))}, skip=("down",))
            z += w + .04
        bx(7.2, 10.0, 0, 4.2, 4.0, 11.0, mat("radio", (188, 74, 48)), "radio", skip=("down",))
        bx(7.0, 7.25, .5, 3.7, 4.4, 8.4, mat("radiocloth", CREAM, pattern=lambda c: np.where((c.P[:, 2] / .55) % 1 < .4, .6, 1.0)), "radiocloth")
        g.cyl(P(-S - 6.95, y + 2.5, 9.7), "x", .85, .4, M.BRASS.but(dirt=0), sides=8, name="radioknob")
        g.beam(P(-S - 9.4, y + 4.1, 10.4), P(-S - 9.8, y + 10.6, 12.4), .22, .22, M.CHROME, name="radioaerial")
        bx(8.3, 8.9, 4.15, 5.0, 5.4, 9.6, dark, "radiogrip")
        px, pz = -S - 8.6, 0.0
    else:
        px, pz = S + 8.8, -9.6
        lx, lz = S + 8.4, 9.0
        g.cyl(P(lx, y + .4, lz), "y", 1.6, .8, dark, sides=8, name="lanternfoot")
        g.cyl(P(lx, y + 2.2, lz), "y", 1.15, 2.8, M.LAMP.but(name="lanternglass", color=(250, 226, 160), pattern=None, dirt=0), sides=8, name="lanternglass")
        g.cyl(P(lx, y + 3.9, lz), "y", 1.4, .7, dark, sides=8, name="lanterntop")
        for h in (-1.25, 1.25):
            g.box(P(lx - .15, y + .6, lz + h - .15), P(lx + .15, y + 5.2, lz + h + .15), dark, name="lanternwire")
        g.box(P(lx - .15, y + 5.0, lz - 1.25), P(lx + .15, y + 5.3, lz + 1.25), dark, name="lanternwire")
        for d0, d1, y0, y1, h0, h1, col, k in ((6.8, 10.4, 0, 1.1, -3.0, 3.4, (176, 92, 52), 1.4), (7.0, 10.2, 1.05, 2.1, -2.7, 3.1, CREAM, .7)):
            bx(d0, d1, y0, y1, h0, h1, mat("blanket", col, pattern=lambda c, k=k: np.where((c.P[:, 2] / 1.6) % 1 < .3, k, 1)), "blanket", skip=("down",))
    clay = mat("pot", (200, 112, 68))
    g.cyl(P(px, y + 1.2, pz), "y", 1.5, 2.4, clay, sides=8, name="pot")
    g.cyl(P(px, y + 2.35, pz), "y", 1.75, .7, clay, cap=mat("soil", (70, 50, 36)), sides=8, name="potrim")
    cac = mat("cactus", (84, 136, 74), pattern=lambda c: np.where((c.st[:, 0] / .55) % 1 < .3, 1.35, .95))
    g.cyl(P(px, y + 4.4, pz), "y", .95, 4.0, cac, sides=8, name="cactus")
    g.box(P(px - .45, y + 4.2, pz + .8), P(px + .45, y + 5.0, pz + 2.0), cac, name="cactusarm")
    g.box(P(px - .44, y + 4.4, pz + 1.5), P(px + .44, y + 6.6, pz + 2.3), cac, name="cactusarm")
    g.box(P(px - .4, y + 6.35, pz - .4), P(px + .4, y + 6.8, pz + .4), mat("bloom", (226, 96, 120)), name="bloom")


# ---------------------------------------------------------------- drawbar

def bottle(b, x, h):
    y = 8.9
    m = WHITEW.but(name="bottle", dirt=.5, mottle=.05)
    b.cyl(P(x, y + .5, h), "y", 2.55, 1.0, m, sides=12, name="bottlefoot")
    b.cyl(P(x, y + 5.0, h), "y", 3.0, 8.2, m, sides=12, name="bottle")
    b.cyl(P(x, y + 5.0, h), "y", 3.05, 2.2, painted("bottleband", wear=0, dirt=.4), caps=False, sides=12, name="bottleband")
    b.cyl(P(x, y + 9.4, h), "y", 2.5, .8, m, sides=12, name="bottleneck")
    b.cyl(P(x, y + 10.1, h), "y", 1.5, .8, m, sides=8, name="bottletop")
    for z in (-1.5, 1.5):
        b.box(P(x - 1.1, y + 9.7, h + z - .15), P(x + 1.1, y + 12.4, h + z + .15), m, name="bottleguard")
    b.box(P(x - .4, y + 10.3, h - .4), P(x + .4, y + 11.8, h + .4), M.BRASS, name="valve")


def drawbar(b):
    b.beam(P(-54.5, 7.2, 18.2), P(-82.4, 6.9, 1.0), 1.7, 2.2, SUB, sym=True, name="drawbar", ext=.3, density=3)
    b.box(P(-S - 7.6, 6.3, -17.0), P(-S - 6.2, 8.4, 17.0), SUB, name="headbeam", density=3)
    b.box(P(-83.0, 7.9, -1.9), P(-77.4, 8.3, 1.9), SUB, name="gusset")
    coupler(b, PX, -80.8)
    jockey(b, -78.6, 5.6)
    b.box(P(-79.4, 6.3, 3.0), P(-77.8, 7.9, 5.4), M.DARKMETAL, name="clampfoot")
    # bottles on their tray, held by a yoke; battery box in front of them
    b.box(P(-72.6, 8.2, -6.6), P(-65.8, 8.9, 6.6), TREAD, name="tray")
    n = len(b.parts)
    bottle(b, -69.2, -3.25)
    b.instance(b.parts[n:], (0, 0, 6.5))
    b.tube(P(-69.2, 8.9, 0), P(-69.2, 21.2, 0), .3, M.STEEL, sides=4, name="yokerod")
    b.box(P(-69.7, 19.9, -3.2), P(-68.7, 20.4, 3.2), ZINC, name="yoke")
    b.box(P(-69.8, 20.4, -1.0), P(-68.6, 20.9, 1.0), LEVER, name="wingnut")
    b.path([P(-69.2, 20.6, -3.2), P(-70.8, 21.0, -2.0), P(-71.4, 19.8, 0), P(-70.8, 21.0, 2.0), P(-69.2, 20.6, 3.2)], .35, M.RUBBER, name="gashose")
    b.cyl(P(-71.5, 19.6, 0), "x", .95, .9, ZINC, sides=8, name="regulator")
    b.box(P(-77.0, 8.2, -2.4), P(-73.4, 11.6, 2.4), BLK, name="battery")
    b.box(P(-77.2, 11.4, -2.6), P(-73.2, 12.1, 2.6), DARK, name="batterylid")
    b.box(P(-75.7, 12.0, -2.7), P(-74.7, 12.3, 2.7), M.Mat("belt", (60, 62, 68), grain=.05, edge=.1), name="batterybelt")


def build():
    v = Vehicle("traveltrailer")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(S + 14, 17, 0))
    brake = b.group("BrakeOn", P(S + 14, 17, 0))
    g = {n: b.group(n, (8, 0, 8)) for n in ("LeftSide", "Lining", "Tied", "Drawn", "Lens", "DoorShut", "DoorIn", "DoorOpen", "StepUp", "StepDown", "StepLow", "Crib", "JackUp", "JackDown")}
    end_shells(b)
    end_windows(b, g["Drawn"])
    body(b)
    details(b, g["LeftSide"], on, brake)
    lining(b, g["Lining"], g["Tied"], g["Drawn"], g["Lens"])
    door_frame(b, g["Lining"])
    door(g["DoorShut"], g["DoorIn"], g["Drawn"])
    open_leaf((g["DoorShut"], g["DoorIn"]), g["DoorOpen"])
    step(g["StepUp"], g["StepDown"], g["StepLow"])
    cribs(g["Crib"])
    jacks(g["JackUp"], g["JackDown"])
    drawbar(b)
    w = axle(v, "RL1", AXLES[0], WY, 18.6, WH, WR, WW, RIM)
    for p in w.parts:
        p.density = min(p.density or p.mat.density or 5, 4.6)
    axle(v, "RL2", AXLES[1], WY, 18.6, WH, WR, WW, RIM, share=(list(w.parts), AXLES[0]))
    for r in [r for r in v.roots if r.name.startswith("ArmRL")]:
        v.mirror(r, lambda n: n.replace("RL", "RR"))

    def pose(side):
        return lambda d: {f"Arm{side}{t}": dict(rot=(0, 0, arm_angle(ARM, (0, 0), d))) for t in (1, 2)}
    v.susp("susprl", TRAVEL, pose("RL"))
    v.susp("susprr", TRAVEL, pose("RR"))
    v.spin("wheelspinrear", [f"Wheel{s}{t}" for s in ("RL", "RR") for t in (1, 2)])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    v.anim("parked", 2, {0: {"Parked": dict(off=(0, JOCKEY_UP, 0))}, 1: {"Parked": dict(off=(0, 0, 0))}})
    iso = ("LeftSide", "WheelRL1", "WheelRL2", "WheelRR1", "WheelRR2", "Drawn", "Tied", "Lens", "DoorShut", "DoorIn", "DoorOpen", "StepUp", "StepDown", "StepLow", "Crib", "JackUp", "JackDown")
    return v, dict(width=1024, density=4.4, dirt=0.5, dirt_height=13.0, isolate=iso)


# ---------------------------------------------------------------- the two shapes

PARKED_ONLY = ("Lining", "Tied", "Lens", "DoorIn", "DoorOpen", "StepDown", "StepLow", "Crib", "JackDown")
TOWED_ONLY = ("Drawn", "StepUp", "JackUp", "LightsOn", "BrakeOn")
PREFIX = {"DoorShut": "doorclosed", "DoorIn": "doorclosed", "DoorOpen": "dooropen", "Lens": "lampon", "StepDown": "stepdown", "StepLow": "steplow", "Crib": "crib"}
END = {"west": (0, 0), "east": (0, 1), "down": (1, 0), "up": (1, 1), "north": (2, 0), "south": (2, 1)}


def cell_of(p):
    return tuple(int(math.floor((p[a] - o) / 16)) for a, o in ((0, -48.0), (1, 0.0), (2, -16.0)))


def cell_name(c):
    return "_".join(f"m{-n}" if n < 0 else str(n) for n in c)


def turn(e):
    return rot(*(e.get("rotation" + a, 0) for a in "XYZ"))


def boxes(shape):
    """(element with absolute from / to, group chain) of every box. The groups of this model are never turned at rest."""
    out = []

    def rec(e, o, chain):
        fr = np.array(e["from"], float) + o
        if e.get("faces"):
            q = {k: v for k, v in e.items() if k != "children"}
            q["from"], q["to"], q["rotationOrigin"] = fr, np.array(e["to"], float) + o, np.array(e["rotationOrigin"], float) + o
            out.append((q, chain))
        for c in e.get("children") or []:
            rec(c, fr, chain + (e["name"],))
    for r in shape["elements"]:
        rec(r, np.zeros(3), ())
    return out


def slice_box(e, alphas):
    """Cuts a box at the cell borders that its own axes cross; the cut faces stay open, fully clear faces are dropped."""
    R, o, F, T = turn(e), e["rotationOrigin"], e["from"], e["to"]
    todo, done = [(F.copy(), T.copy(), frozenset())], []
    for ax in range(3):
        straight = np.abs(R[:, ax]).max() > .9999
        keep, L = .45 if straight else 1.5, T[ax] - F[ax]
        nxt = []
        for fr, to, cut in todo:
            a = (fr + to) / 2
            z = a.copy()
            a[ax], z[ax] = fr[ax], to[ax]
            A, B = o + R @ (a - o), o + R @ (z - o)
            ts = []
            for m in range(3):
                if abs(B[m] - A[m]) > 1e-6 and (straight or L >= 7):
                    for n in range(-8, 9):
                        t = (16.0 * n - A[m]) / (B[m] - A[m])
                        if keep < t * L < L - keep and all(abs(t - q) * L > keep for q in ts):
                            ts.append(t)
            ts = [0.0] + sorted(ts) + [1.0]
            for k, (t0, t1) in enumerate(zip(ts[:-1], ts[1:])):
                f2, t2 = fr.copy(), to.copy()
                f2[ax], t2[ax] = fr[ax] + L * t0, fr[ax] + L * t1
                nxt.append((f2, t2, cut | ({(ax, 0)} if k else set()) | ({(ax, 1)} if k < len(ts) - 2 else set())))
        todo = nxt
    for fr, to, cut in todo:
        faces = {}
        for f, fd in e["faces"].items():
            if END[f] in cut:
                continue
            u1, v1, u2, v2 = fd["uv"]
            tl, tr, bl = (np.array(c) for c in CORNERS[f])
            uv = []
            for q, p1, p2 in ((tr, u1, u2), (bl, v1, v2)):
                a = int(np.argmax(np.abs(q - tl)))
                L = T[a] - F[a]
                s0, s1 = ((fr[a] - F[a]) / L, (to[a] - F[a]) / L) if L > 1e-9 else (0.0, 1.0)
                if tl[a] == 1:
                    s0, s1 = 1 - s1, 1 - s0
                uv.append((p1 + (p2 - p1) * s0, p1 + (p2 - p1) * s1))
            (x0, x1), (y0, y1) = (sorted(t) for t in uv)
            al = alphas[fd["texture"].lstrip("#")]
            if not al[int(y0):max(int(y0) + 1, math.ceil(y1 - 1e-6)), int(x0):max(int(x0) + 1, math.ceil(x1 - 1e-6))].any():
                continue
            faces[f] = dict(fd, uv=[round(float(q), 3) for q in (uv[0][0], uv[1][0], uv[0][1], uv[1][1])])
        if faces:
            done.append(dict(e, **{"from": fr, "to": to, "faces": faces}))
    return done


def centre(e):
    o = np.asarray(e["rotationOrigin"], float)
    return o + turn(e) @ ((np.asarray(e["from"], float) + e["to"]) / 2 - o)


def after(assets):
    """Splits what bake() wrote into the towed entity shape and the parked, sliced block shape."""
    from PIL import Image
    p = os.path.join(assets, "shapes", "entity", "traveltrailer.json")
    shape = json.load(open(p, encoding="utf-8"))
    al = {k: np.array(Image.open(os.path.join(assets, "textures", t.split(":")[1] + ".png")).convert("RGBA"))[..., 3] > 127 for k, t in shape["textures"].items()}
    groups = {}
    for e, chain in boxes(shape):
        if set(chain) & set(TOWED_ONLY):
            continue
        pre = next((PREFIX[c] for c in chain if c in PREFIX), "c")
        cuts = slice_box(e, al)
        for n, q in enumerate(cuts):
            c = cell_of(centre(q))
            if pre.startswith("door"):                   # the tip of a handle does not claim another cell
                c = (2, c[1], -1)
            elif pre.startswith("step"):
                c = (2, 0, -1)
            elif pre == "crib":                          # hangs under its cell
                c = (c[0], 0, c[2])
            q = dict(q, name=e["name"] + (f"_{n}" if len(cuts) > 1 else ""))
            for k in ("from", "to", "rotationOrigin"):
                q[k] = [round(float(x), 4) for x in q[k]]
            groups.setdefault((pre, c), []).append(q)
    zero, order = [0.0, 0.0, 0.0], ("c", "doorclosed", "dooropen", "lampon", "stepdown", "steplow", "crib")
    block = {k: shape[k] for k in ("editor", "textureWidth", "textureHeight", "textureSizes", "textures")}
    block["elements"] = [{"name": f"{a}_{cell_name(c)}", "from": zero, "to": zero, "rotationOrigin": zero, "faces": {}, "children": groups[a, c]}
                         for a, c in sorted(groups, key=lambda k: (order.index(k[0]), k[1]))]
    d = os.path.join(assets, "shapes", "block")
    os.makedirs(d, exist_ok=True)
    d = os.path.join(d, "travelshell.json")
    with open(d, "w", encoding="utf-8") as f:
        json.dump(block, f, separators=(",", ":"))

    def prune(es):
        return [dict(e, children=prune(e["children"])) if e.get("children") else e for e in es if e["name"] not in PARKED_ONLY]
    shape["elements"] = prune(shape["elements"])
    with open(p, "w", encoding="utf-8") as f:
        json.dump(shape, f, separators=(",", ":"))
    cells = solid_cells({c for a, c in groups})
    with open(os.path.join(assets, "config", "travelshell.json"), "w", encoding="utf-8") as f:
        f.write("{\n\t\"cells\": {\n" + ",\n".join(f"\t\t\"{cell_name(c)}\": {json.dumps(v)}" for c, v in sorted(cells.items())) + "\n\t}\n}\n")
    print("traveltrailer: towed", os.path.getsize(p) // 1024, "kB; parked", os.path.getsize(d) // 1024, "kB,", sum(len(g) for g in groups.values()), "boxes in",
          len({c for a, c in groups}), "cells")


# ---------------------------------------------------------------- collision boxes

def in_hull(q):
    """Points (N, 3) inside the outer shell."""
    x, y, h = q[:, 0], q[:, 1], np.abs(q[:, 2] - 8)
    ok = np.zeros(len(q), bool)
    for yy in np.unique(y):
        if Y0 <= yy <= 57.9:
            s = y == yy
            hw, pl = outline(yy)
            pl = (pl + [(0.0, pl[-1][1])])[::-1]
            ok[s] = (h[s] <= hw) & (np.abs(x[s]) - S <= np.interp(h[s], [p[0] for p in pl], [p[1] for p in pl]))
    return ok


def fit(occ, step):
    """A few boxes (cell px) for a 16 px occupancy grid: one to three slabs along the axis where that fits best."""
    if not occ.any():
        return []
    best = None
    for ax in range(3):
        for n in (1, 2, 3):
            out, err = [], 0
            for i in np.array_split(np.arange(occ.shape[ax]), n):
                o = np.take(occ, i, ax)
                full = np.zeros_like(o)
                if o.any():
                    r = []
                    for a in range(3):
                        m = o.mean(tuple(k for k in range(3) if k != a))
                        m = np.flatnonzero(m > .35 * m.max())
                        r.append((m[0], m[-1] + 1))
                    full[tuple(slice(*t) for t in r)] = True
                    b = np.array(r, float) * step
                    b[ax] += i[0] * step
                    out.append([*b[:, 0], *b[:, 1]])
                err += (full != o).sum()
            score = err / occ.sum() + .08 * len(out)
            if best is None or score < best[0]:
                best = (score, out)
    return best[1]


TONGUE = {(-2, 0, 1): [[0, 3, 2.5, 16, 12, 13.5], [7, 8.2, 1, 15, 16, 15]], (-2, 1, 1): [[7.5, 0, 1.5, 14.5, 5, 14.5]], (-2, 0, 0): [[9, 5.8, 8, 16, 8.3, 16]],
          (-2, 0, 2): [[9, 5.8, 0, 16, 8.3, 8]], (-3, 0, 1): [[1, 3, 3.5, 16, 12, 12.5]]}   # easy to hit; nothing collides with them


def treads(ys):
    """Solid boxes of the step (cell px); the lowest tread never quite vanishes."""
    return [[1, 0, z0, 15, max(y, .4), z1] for y, (z0, z1) in zip(ys, ((0, 4.2), (3.8, 8.4), (8.2, 14)))]


def solid_cells(cells):
    """{cell: {boxes, kind}} for the config file, px in the cell. The two door cells carry `closed` and `open` as well."""
    step = .5
    g = np.arange(step / 2, 16, step)
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    glass = {(-1, 2, k) for k in range(3)} | {(6, 2, k) for k in range(3)} | {(i, 2, k) for i in (0, 4, 5) for k in (-1, 3)} | {(2, 2, 3)}
    out = {}
    for c in cells:
        i, j, k = c
        o = np.array([-48 + 16 * i, 16 * j, -16 + 16 * k], float)
        q = G + o
        door_cell = i == 2 and k == -1 and j in (1, 2)
        occ = in_hull(q) & ~((np.abs(q[:, 0]) < 48) & (np.abs(q[:, 2] - 8) < 24) & (q[:, 1] > 16) & (q[:, 1] < 48)) & (not door_cell)
        bs = fit(occ.reshape((len(g),) * 3), step)
        if j == 0:                                       # wheels
            for ax in AXLES:
                for h0 in (8 - 24.7, 8 + 20.3):
                    a, b, e, f = max(ax - 5, o[0]), min(ax + 5, o[0] + 16), max(h0, o[2]), min(h0 + 4.4, o[2] + 16)
                    if b - a > 1 and f - e > 1:
                        bs.append([a - o[0], 0, e - o[2], b - o[0], 8.5, f - o[2]])
        kind = "cap" if i in (-1, 6) else "roof" if j >= 3 else "floor" if j == 0 else "wall"
        if c in glass:
            kind = "glass"
        if i <= -2:
            kind, bs = "tongue", TONGUE.get(c, [])
        if c == (2, 0, -1):
            kind = "step"
            sill = list(bs)
            bs += treads(STEPS)
        if c == (3, 3, 1):                               # air conditioner
            bs.append([1.5, 9.9, 2, 14.5, 14.5, 14])
        r = {"boxes": [[round(float(t), 2) for t in b] for b in bs], "kind": "door" if door_cell else kind}
        if c in ((1, 3, 1), (4, 3, 1), (3, 2, -1)):
            r["lamp"] = True        # the two ceiling lamps and the porch lamp
        if kind == "step":
            r["low"] = [[round(float(t), 2) for t in b] for b in sill + treads(STEPSLOW)]
        if door_cell:
            r["closed"], r["open"] = [[0, 0, 13.4, 16, 16, 16]], [[0, 0, 0, 1.6, 16, 15.8]]
        out[c] = r
    return out
