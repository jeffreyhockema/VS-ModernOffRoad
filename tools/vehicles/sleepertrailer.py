"""Sleeper trailer: a teardrop camper on one torsion axle. A bunk behind the side doors, a galley with the storage under the
rear hatch.

Points are P(x, y, h) as in _trailer.py. Axle x = 8, coupler at x = -32 (trailer.length 2.5), wheels 12.1 px out. The bulkhead
at x = 17.5 parts the bunk (mattress top y = 12.5) from the galley."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle, aim, frame_along, rot

from ._trailer import (AMBER, BLK, CAGE, CANVAS, DARK, P, ROPE, SUB, TREADPLATE, ZINC, axle, coupler, crate, finish, jockey, lamps, mudflap, painted,
                       plate, reflector, sack, wood)

PX = 8 - 16 * 2.5                       # coupler
AX, WY, WH, WR, WW = 8.0, 5.6, 12.1, 5.6, 4.0
HB = 9.4                                # half width, outside
HI = HB - .5                            # inside of the side walls
Y0 = 8.3                                # underside of the floor
FLOOR = 9.0
BED = 12.5                              # top of the mattress
BX = 17.5                               # bulkhead, and the hinge of the hatch above it
# the teardrop, from the foot of the nose over the roof to the hinge, and on to the sill under the hatch
ROOF = [(-13.7, Y0), (-14.8, 10.6), (-15.2, 13.4), (-14.8, 16.2), (-13.5, 18.9), (-11.4, 21.4), (-8.6, 23.6), (-5.2, 25.3), (-1.2, 26.4), (3.2, 26.9),
        (7.6, 26.8), (11.6, 26.2), (14.8, 25.3), (BX, 24.2)]
LID = [(BX, 24.2), (20.0, 22.6), (22.1, 20.4), (23.6, 17.8), (24.5, 14.8), (24.8, 11.8), (24.8, 9.7)]
OUTLINE = np.array(ROOF + LID[1:] + [(24.8, Y0)])
DOOR = np.array([(-8.4, 9.7), (-2.4, 9.7), (.4, 14.6), (7.0, 14.6), (7.0, 23.2), (6.2, 24.1), (-4.4, 24.1), (-6.4, 23.0), (-8.4, 21.2)])
WINDOW = np.array([(-5.6, 17.1), (-5.0, 16.5), (4.2, 16.5), (4.8, 17.1), (4.8, 21.7), (4.2, 22.3), (-3.6, 22.3), (-5.6, 20.7)])
OPEN = 95.0                             # hatch angle
FRAMES = 21


# ---------------------------------------------------------------- cut-out panels

def inside(q, poly):
    """q (N, 2) inside the polygon (any shape)."""
    ok = np.zeros(len(q), bool)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        if a[1] != b[1]:
            up = (a[1] > q[:, 1]) != (b[1] > q[:, 1])
            ok ^= up & (q[:, 0] < (b[0] - a[0]) * (q[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return ok


def dist(q, poly):
    """Distance to the polygon's outline."""
    d = np.full(len(q), 99.0)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(*(q - a - t[:, None] * (b - a)).T))
    return d


def sheet(b, poly, holes, h0, h1, mat, back, name, density=6, cols=26):
    """Upright panel of any outline, looking to the side; both sides drawn, the cut edges are for the trims to hide."""
    lo, hi = poly.min(0), poly.max(0)

    def cut(c):
        q = c.P[:, :2]
        ok = inside(q, poly)
        for w in holes:
            ok &= ~inside(q, w)
        return ok
    for p in b.box(P(lo[0], lo[1], h0), P(hi[0], hi[1], h1), mat.but(alpha=cut, edge=0, wear=0), face_mats={"north": back.but(alpha=cut, edge=0, wear=0) if back else None},
                   skip=("up", "down", "east", "west") + (() if back else ("north",)), density=density, name=name):
        p.occ = []
        w = (hi[0] - lo[0]) / cols
        ys = np.arange(lo[1] + .1, hi[1], .2)
        for k in range(cols):
            x = lo[0] + (k + .5) * w
            on = np.ones(len(ys), bool)
            for u in (x - w / 2, x, x + w / 2):             # stays inside the outline: a step outside would blacken the trims
                q = np.stack([np.full(len(ys), u), ys], 1)
                on &= inside(q, poly)
                for o in holes:
                    on &= ~inside(q, o)
            e = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
            for a, z in zip(e[::2], e[1::2]):
                y0, y1 = ys[a], ys[z - 1]
                p.occ.append(((x - p.c[0], (y0 + y1) / 2 - p.c[1], 0), (w / 2, (y1 - y0) / 2, (h1 - h0) / 2 - .02)))
        q = p.mirrored(p.name + "M")
        b.parts.append(q)


def trim(b, pts, h0, h1, w, mat, closed=False, shift=0.0, name="trim", **kw):
    """Moulding along a line of (x, y) points, from h0 to h1, w wide in the plane of the panel."""
    pts = [np.asarray(p, float) for p in pts]
    if closed:
        pts = pts + [pts[0]]
    m, t = (h0 + h1) / 2, h1 - h0
    for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([d[1], -d[0]]) * shift
        e = .006 * (k % 2)
        b.beam(P(*(p + n), m), P(*(q + n), m), t - 2 * e, w - 2 * e, mat, sym=True, ext=w * .22, name=name, **kw)


# ---------------------------------------------------------------- materials

def _word(c, text, x, y, px):
    """Lettering on a face looking backwards, to be read from behind."""
    m = M.text_mask(text)
    return M.stamp(m, (x, y + 2.5 * px, 8 + m.shape[1] * px / 2), (0, 0, -1), (0, -1, 0), px)(c)


def swoop(x):
    """The line between the two colours: level along the nose, rising over the wheel to the tail."""
    return 13.4 - .6 * M.smooth(x, -15, -4) + 5.0 * M.smooth(x, 4, 23)


def side_gfx(c):
    x, y = c.P[:, 0], c.P[:, 1]
    q = c.P[:, :2]
    s = y - swoop(x)
    g = np.where(s < 0, 2, 0)
    g[(s > .45) & (s < .95)] = 3
    g[M.lettering("FALX", (12.4, 20.6), .52)(c)] = 5
    g[M.lettering("42", (21.0, 11.4), .52)(c)] = 1
    if c.part.name.startswith("wall"):
        g[(dist(q, DOOR) < .48) & ~inside(q, DOOR)] = 6             # rubber seal around the door
    return g


def roof_gfx(c):
    a = np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(a), int)
    g[(a > 3.0) & (a < 5.4)] = 2
    g[(a > 5.9) & (a < 6.4)] = 3
    g[c.P[:, 1] < 13.4 - .02 * c.P[:, 0]] = 2
    return g


def lid_gfx(c):
    a, y = np.abs(c.P[:, 2] - 8), c.P[:, 1]
    g = np.zeros(len(a), int)
    s = y - 18.2
    g[(a > 3.0) & (a < 5.4) & (s > 1.2)] = 2
    g[(a > 5.9) & (a < 6.4) & (s > 1.2)] = 3
    g[s < 0] = 2
    g[(s > .45) & (s < .95)] = 3
    g[_word(c, "FALX", 0, 15.0, .62)] = 1
    return g


def _ply(c):
    """Birch plywood: calm flowing grain, a joint with screws every 11 px."""
    q = c.P * ([.12, 1, 1] if abs(c.n[2]) > .5 or abs(c.n[1]) > .5 else [1, 1, .12])
    g = 1 + .20 * (M.vnoise(q, .55, 4) - .5) + .10 * (M.vnoise(c.P * [.3, .7, .3], 3.0, 9) - .5)
    u = c.P[:, 0] / 10.4 + .42
    e = np.abs(u - np.round(u)) * 10.4
    screw = (np.abs(e - .8) < .13) & (np.abs((c.P[:, 1] / 3.2) % 1 - .5) < .05)
    return np.where(e < .10, .52, np.where(screw, .6, g)) if abs(c.n[2]) > .5 else g


PLY = M.Mat("plywood", (206, 170, 118), pattern=_ply, grain=.03, mottle=.05, edge=.10, dirt=.15)
OAK = wood("oak", (150, 106, 62), 40, 2, 0)
OAKZ = wood("oakz", (150, 106, 62), 40, 0, 2)
SIDE = painted("side", wear=0, graphics=side_gfx, asym=True)
SKIN = painted("roof", wear=0, density=6, graphics=roof_gfx)
HATCH = painted("hatch", wear=0, density=6, graphics=lid_gfx, asym=True)
TRIM = M.ALU.but(name="moulding", color=(196, 198, 202), dirt=.4, edge=.0, reflect="weak")
PANE = M.GLASS.but(name="pane", alpha=lambda c: np.abs(c.st[:, 0] + c.st[:, 1] * .8 - (c.size[0] + c.size[1] * .8) * .40) < .20)
MESH = M.Mat("mesh", (150, 164, 176), pattern=lambda c: np.where(((c.P[:, 0] / .5) % 1 < .4) | ((c.P[:, 2] / .5) % 1 < .4), .55, 1.0) * np.where(np.minimum(np.minimum(c.st[:, 0], c.size[0] - c.st[:, 0]), np.minimum(c.st[:, 1], c.size[1] - c.st[:, 1])) < .5, .4, 1), ao=.3, dirt=0)
SEAL = M.RUBBER.but(name="seal", dirt=.5)


def _quilt(c):
    s, t = (c.P[:, 0] + c.P[:, 2]) / 3.2, (c.P[:, 0] - c.P[:, 2]) / 3.2
    e = np.minimum(np.abs(s - np.round(s)), np.abs(t - np.round(t)))
    if abs(c.n[1]) < .5:
        return np.where(np.abs(c.P[:, 1] - 11.0) < .12, .6, 1.0)
    return .84 + .20 * M.smooth(e, 0, .22)


def _plaid(c):
    a, b = c.P[:, 0] if abs(c.n[0]) < .5 else c.P[:, 1], c.P[:, 2] if abs(c.n[2]) < .5 else c.P[:, 1]
    o = np.full((len(a), 3), (150.0, 38, 34))
    u, w = (a / 4.2) % 1, (b / 4.2) % 1
    o[(u < .34) ^ (w < .34)] = (92, 26, 28)
    o[(u < .34) & (w < .34)] = (38, 22, 26)
    o[(np.abs(u - .67) < .045) | (np.abs(w - .67) < .045)] = (222, 196, 140)
    tw = .94 + .10 * (((a + b) / .42) % 1 < .5)
    return o * tw[:, None]


MATTRESS = M.Mat("mattress", (222, 214, 194), pattern=_quilt, grain=.03, edge=.08, dirt=.1)
PLAID = M.Mat("plaid", (150, 38, 34), pattern=_plaid, grain=.05, edge=.08, dirt=.1)
LINEN = M.Mat("linen", (236, 232, 220), grain=.03, mottle=.08, edge=.07, dirt=.1)
ENAMEL = M.Mat("enamel", (70, 110, 150), grain=.03, edge=.22, dirt=.2)


# ---------------------------------------------------------------- body

def chassis(b):
    b.box(P(-13.4, Y0, -HI + .1), P(24.6, FLOOR, HI - .1), PLY, face_mats={"down": DARK}, name="floor")
    b.box(P(-13.2, 6.4, 5.2), P(24.6, Y0 + .1, 6.6), SUB, sym=True, name="rail")
    for x in (-10.5, -4.0, 14.6, 21.0):
        b.box(P(x - .6, 7.1, -HB + .3), P(x + .6, Y0 + .05, HB - .3), SUB, name="cross")
    b.box(P(AX - 6.4, 5.7, -7.1), P(AX - 4.8, 7.2, 7.1), ZINC, name="axletube")
    b.box(P(AX - 6.9, 5.4, 5.0), P(AX - 4.3, 7.2, 6.8), SUB, sym=True, name="axleplate")
    b.box(P(-13.9, 7.5, HB - .9), P(24.9, 8.7, HB + .22), BLK, sym=True, name="sill")
    b.box(P(-14.0, 7.5, -HB + .8), P(-13.0, 8.7, HB - .8), BLK, name="sillfront")
    # fresh water tank under the floor
    b.box(P(15.8, 5.6, -4.4), P(20.2, 7.3, 4.4), M.PLASTIC_GREY, name="tank")
    b.cyl(P(18.0, 5.4, 3.0), "y", .4, .6, BLK, sides=8, name="tankdrain")


def shell(b):
    V = [P(x, y, h) for h in (-HI - .1, HI + .1) for x, y in ROOF]
    K.skin(b, V, K.grid(2, len(ROOF)), SKIN, out=lambda c: (c[0] - 4, c[1] - 14, 0), back=PLY.but(name="plyroof"), along=(1, 0, 0), name="roof", th=.42, crease=60, rim=False)
    sheet(b, OUTLINE, [WINDOW], HI, HB, SIDE, PLY, "wall")
    trim(b, OUTLINE[:-1], HI - .05, HB + .22, .85, TRIM, shift=.12, name="moulding")
    # stone guard on the nose
    g = [np.array(p) for p in ROOF[:4]]
    V = [P(*(p + [-.17, -.04 * k]), h) for h in (-HB + .25, HB - .25) for k, p in enumerate(g)]
    K.skin(b, V, K.grid(2, 4), TREADPLATE, out=(-1, 0, 0), along=(0, 0, 1), back=False, name="guard", th=.2, crease=60, rimmat=ZINC)
    for h in (-6.2, 0, 6.2):
        for x, y in ((-14.75, 9.6), (-15.32, 15.0)):
            b.box(P(x - .16, y - .22, h - .22), P(x + .2, y + .22, h + .22), M.STEEL, name="rivet", skip=("east",))
    # roof vent, opened a hand's breadth, and a rail along each side
    b.box(P(-.2, 26.5, -2.9), P(6.0, 27.25, 2.9), ZINC, name="ventframe")
    b.box(P(.2, 27.2, -2.5), P(5.6, 27.5, 2.5), DARK, name="ventmesh")
    b.box(P(-.4, 27.75, -3.1), P(6.2, 28.1, 3.1), M.PLASTIC_GREY.but(name="ventlid", color=(206, 208, 206)), rot_=(0, 0, 3), name="ventlid")
    b.box(P(1.4, 28.0, -2.0), P(4.4, 28.25, 2.0), M.PLASTIC_GREY.but(name="ventlid", color=(206, 208, 206)), rot_=(0, 0, 3), name="ventrib")
    for x in (0.4, 5.4):
        b.box(P(x - .15, 27.2, 2.2), P(x + .15, 27.9, 2.5), M.STEEL, sym=True, name="ventstay")
    rail = [(-6.6, 25.75), (-1.2, 27.35), (3.2, 27.85), (7.6, 27.75), (12.6, 26.95)]
    for p, q in zip(rail[:-1], rail[1:]):
        b.tube(P(*p, 7.6), P(*q, 7.6), .33, CAGE, sides=8, sym=True, ext=.06, name="roofrail")
    for x, y0, y1 in ((-6.5, 24.6, 25.8), (-1.2, 26.2, 27.3), (7.6, 26.6, 27.7), (12.5, 25.8, 26.9)):
        b.box(P(x - .35, y0, 7.3), P(x + .35, y1, 7.9), CAGE, sym=True, name="railfoot")


def door(b):
    sheet(b, DOOR, [WINDOW], HB - .1, HB + .22, SIDE, None, "door")
    trim(b, DOOR, HB - .05, HB + .27, .32, painted("dooredge", wear=.1), closed=True, shift=.0, name="dooredge", skip=("north",))
    trim(b, WINDOW, HI - .12, HB + .5, .5, BLK, closed=True, name="windowframe")
    # sliding pane: its bar and the glints of the glass
    b.box(P(-.55, 16.6, HB - .1), P(-.2, 22.2, HB + .3), BLK, sym=True, name="windowbar")
    for x0, x1, y1 in ((-5.2, -.6, 20.9), (-.2, 4.6, 22.0)):
        b.box(P(x0, 16.8, HB - .02), P(x1, y1, HB + .02), PANE, sym=True, name="glass", skip=("up", "down", "east", "west"))
    b.beam(P(-4.0, 23.1, HB + .45), P(5.4, 23.1, HB + .45), .5, .28, TRIM, sym=True, name="driprail")
    for y in (11.6, 19.6):
        b.cyl(P(-8.5, y, HB + .32), "y", .32, 1.7, ZINC, sides=8, sym=True, name="hinge")
        b.box(P(-8.4, y - .6, HB + .2), P(-7.0, y + .6, HB + .34), ZINC, sym=True, name="hingeleaf")
    b.box(P(5.3, 15.0, HB + .15), P(6.6, 16.0, HB + .36), M.DARKMETAL, sym=True, name="handleplate")
    b.box(P(4.7, 15.35, HB + .36), P(6.4, 15.7, HB + .72), M.CHROME, sym=True, name="handle")
    # grab rail behind the door, porch lamp above it, folding step below
    b.path([P(8.1, 15.4, HB), P(8.1, 15.4, HB + .85), P(8.1, 18.4, HB + .85), P(8.1, 18.4, HB)], .4, CAGE, sym=True, name="grabrail")
    b.box(P(-10.6, 19.2, HB), P(-9.4, 20.6, HB + .5), BLK, sym=True, name="porchlampbase")
    b.box(P(-10.4, 19.4, HB + .4), P(-9.6, 20.4, HB + .85), M.LAMP, sym=True, name="porchlamp")
    b.box(P(-7.4, 6.2, HB - 1.2), P(-3.2, 6.6, HB + 1.5), TREADPLATE, sym=True, name="step")
    for x in (-6.9, -3.7):
        b.box(P(x - .2, 6.5, HB - 1.0), P(x + .2, 7.7, HB - .4), SUB, sym=True, name="stephanger")
    for x in (-11.6, 20.6):
        b.box(P(x - 1.2, 8.95, HB - .05), P(x + 1.2, 9.75, HB + .2), AMBER, sym=True, name="marker", density=8)
    # galley side: a louvred vent
    b.box(P(18.4, 14.9, HB - .05), P(21.4, 16.7, HB + .24), BLK.but(name="louvre", pattern=M.louvres(.6)), sym=True, name="sidevent", density=8)


def fenders(b):
    """Round guard over the wheel with a flat tail, black lip."""
    r = 8.1
    ang = [186, 165, 143, 121, 100, 80, 59, 37, 15, -6]
    line = [(AX + r * math.cos(math.radians(a)), WY + r * math.sin(math.radians(a))) for a in ang]
    V = []
    for k, h in ((0, HB - .1), (0, 13.75), (.6, 14.35)):
        for x, y in line:
            d = np.array([AX - x, WY - y]) / r * k
            V.append(P(x + d[0], y + d[1], h))

    def gfx(c):
        h = np.abs(c.P[:, 2] - 8)
        return np.where(h > 13.71, 6, np.where((h > 12.2) & (h < 13.1), 2, 0))
    K.skin(b, V, K.grid(3, len(line)), painted("fender", wear=0, density=6, graphics=gfx), out=lambda c: (c[0] - AX, c[1] - WY, 8.0 if c[2] > 21.8 else 0), back=BLK, sym=True,
           name="fender", th=.24, ew=.2, crease=24)
    mudflap(b, AX + 8.0, 2.8, 5.6, HB + .8, 13.9)
    for x in (AX - 7.7, AX + 7.7):
        b.box(P(x - .3, 5.0, HB - 1.6), P(x + .3, 5.6, 13.2), ZINC, sym=True, name="stay")
        b.box(P(x - .3, 5.2, HB - 1.6), P(x + .3, 7.6, HB - 1.0), ZINC, sym=True, name="stayfoot")


# ---------------------------------------------------------------- bunk

def bunk(b):
    b.box(P(-13.3, FLOOR, -HI + .1), P(BX - .3, 9.7, HI - .1), OAK, name="slatbase")
    b.box(P(-13.9, 9.7, -HI + .15), P(BX - .2, 12.1, HI - .15), MATTRESS, name="mattress")
    b.box(P(-13.6, 12.0, -HI + .45), P(BX - .3, BED, HI - .45), MATTRESS, name="mattresstop")
    b.box(P(-13.4, BED - .3, -5.6), P(-8.0, BED + .75, 5.6), LINEN, name="pillow")
    b.box(P(-12.9, BED - .3, -5.1), P(-8.5, BED + 1.15, 5.1), LINEN, name="pillow")
    b.box(P(1.2, 11.3, -HI + .08), P(BX - .15, BED + .16, HI - .08), PLAID, name="blanket")
    b.box(P(-.6, 11.6, -HI + .1), P(1.6, BED + .3, HI - .1), LINEN.but(name="fold", color=(228, 222, 206)), name="sheetfold")
    # bulkhead with a shelf over the feet: books, a tin, a lantern
    top = 23.7
    b.box(P(BX - .2, FLOOR, -HI), P(BX + .2, top, HI), PLY, name="bulkhead")
    b.box(P(BX - 3.6, 19.3, -HI), P(BX - .1, 19.7, HI), OAKZ, name="shelf")
    b.box(P(BX - 3.7, 19.3, -HI), P(BX - 3.4, 20.4, HI), OAKZ, name="shelfedge")
    z = -7.6
    for w, t, col in ((.8, 2.6, (124, 36, 32)), (.6, 2.3, (44, 74, 104)), (1.0, 2.9, (62, 88, 52)), (.7, 2.5, (176, 136, 62)), (.8, 2.2, (88, 58, 94))):
        b.box(P(BX - 2.7, 19.7, z), P(BX - .4, 19.7 + t, z + w), M.Mat("book", col, grain=.05, edge=.2, dirt=.1, pattern=lambda c: np.where(np.abs((c.P[:, 1] / 1.9) % 1 - .5) < .06, 1.6, 1)),
              face_mats={"up": M.Mat("pages", (226, 214, 184), grain=.05)}, name="book")
        z += w + .03
    b.cyl(P(BX - 1.8, 20.5, -1.6), "y", .9, 1.6, ENAMEL, sides=8, name="tin")
    lantern(b, BX - 1.9, 19.7, 4.6)
    # rafters and wall battens
    for x in (-10.6, -4.4, 1.2, 6.8, 12.4):
        k = next(i for i in range(len(ROOF) - 1) if ROOF[i][0] <= x <= ROOF[i + 1][0] and i > 3)
        (x0, y0), (x1, y1) = ROOF[k], ROOF[k + 1]
        y, a = y0 + (x - x0) / (x1 - x0) * (y1 - y0), math.degrees(math.atan2(y1 - y0, x1 - x0))
        if not -.6 < x < 6.2:
            b.box(P(x - .45, y - 1.25, -HI), P(x + .45, y - .3, HI), OAKZ, rot_=(0, 0, a), name="rafter")
    b.box(P(-.6, 25.6, -3.4), P(6.4, 26.4, 3.4), OAKZ, name="ventlining", face_mats={"down": MESH})
    b.box(P(-10.8, 15.2, HI - .4), P(BX - .2, 15.8, HI + .02), OAK, sym=True, name="belt")
    # reading lamp at the head end, a pocket for small things on the other wall
    b.box(P(-9.8, 19.2, HI - .3), P(-8.8, 20.4, HI), M.BRASS, name="lampplate")
    b.path([P(-9.3, 19.8, HI - .2), P(-9.3, 20.1, HI - 1.4), P(-9.0, 19.5, HI - 1.9)], .28, M.BRASS, name="lamparm")
    b.box(P(-9.6, 18.6, HI - 2.5), P(-8.4, 19.5, HI - 1.4), M.BRASS, face_mats={"down": M.LAMP}, name="lampshade")
    b.box(P(9.2, 16.4, -HI), P(14.2, 18.9, -HI + .6), CANVAS, name="pocket")
    b.box(P(10.0, 17.9, -HI + .1), P(11.4, 19.6, -HI + .45), LINEN.but(name="map", color=(224, 206, 160)), name="map")


def lantern(g, x, y, h):
    g.cyl(P(x, y + .25, h), "y", .85, .5, M.DARKMETAL, sides=8, name="lanternfoot")
    g.cyl(P(x, y + 1.1, h), "y", .6, 1.2, M.LAMP.but(name="lanternglass", color=(250, 226, 160), pattern=None), sides=8, name="lanternglass")
    g.cyl(P(x, y + 1.9, h), "y", .75, .4, M.DARKMETAL, sides=8, name="lanterntop")
    for s in (-.65, .65):
        g.box(P(x - .1, y + .4, h + s - .1), P(x + .1, y + 2.6, h + s + .1), M.DARKMETAL, name="lanternwire")
    g.box(P(x - .1, y + 2.5, h - .75), P(x + .1, y + 2.7, h + .75), M.DARKMETAL, name="lanternwire")


# ---------------------------------------------------------------- galley

def galley(b, on, brake):
    x0 = BX + .2
    b.box(P(x0, 15.2, -HI), P(23.7, 15.8, HI), OAK, name="counter")
    b.box(P(23.5, 15.1, -HI), P(23.9, 15.9, HI), TRIM, name="counteredge")
    b.box(P(x0, FLOOR, -.3), P(23.9, 15.2, .3), PLY, name="divider")
    b.box(P(x0, 19.5, -HI), P(20.7, 19.9, HI), OAKZ, name="uppershelf")
    b.box(P(20.5, 19.5, -HI), P(20.8, 20.4, HI), OAKZ, name="uppershelfedge")
    # always there: hooks with mugs and a ladle, a board leaning on the bulkhead
    b.box(P(x0, 18.9, -7.6), P(x0 + .3, 19.4, 7.6), M.DARKMETAL, name="hookrail")
    for k, h in enumerate((-6.8, -5.0, -3.2)):
        c = (ENAMEL, M.Mat("enamelw", (226, 224, 214), grain=.03, edge=.2, dirt=.2), ENAMEL.but(name="enamelr", color=(168, 44, 38)))[k]
        b.box(P(x0 + .3, 18.7, h - .1), P(x0 + .8, 18.9, h + .1), M.STEEL, name="mughook")
        b.cyl(P(x0 + .95, 18.0, h), "y", .62, 1.2, c, cap=DARK, sides=8, name="mug")
    b.box(P(x0 + .3, 16.6, 1.5), P(x0 + .5, 19.0, 1.8), M.STEEL, name="ladle")
    b.cyl(P(x0 + .7, 16.5, 1.65), "y", .55, .6, M.STEEL, sides=8, name="ladlebowl")
    b.box(P(x0 + .1, 15.8, 3.4), P(x0 + .6, 18.8, 7.6), wood("board", (186, 140, 86), 2.1, 2, 1), rot_=(0, 0, 4), name="board")
    # sill under the hatch, rear beam with the lamps, number plate and triangles
    b.box(P(23.9, Y0, -HI), P(24.8, 9.6, HI), BLK, name="hatchsill")
    X = 25.0
    b.box(P(X - 1.0, 5.6, -HB - .3), P(X + .4, 8.2, HB + .3), SUB, name="rearbeam")
    lamps(b, on, brake, X + .4, 6.95, 6.8, w=4.9, t=2.1)
    plate(b, X + .4, 6.9, 0)
    b.box(P(X - .1, 3.7, 7.5), P(X + .2, 5.7, 9.7), BLK, sym=True, name="reflexplate")
    reflector(b, X + .2, 4.7, 8.6, .9)


STRUT_A, STRUT_B = (20.8, 12.0), (20.3, 21.0)          # gas strut: on the wall, on the hatch (closed)


def hatch(v, b):
    """The lid, hinged at the roof, and the two gas struts that push it up."""
    g = b.group("Hatch", P(*LID[0]))
    w = HI - .12
    V = [P(x, y, h) for h in (-w, w) for x, y in LID]
    K.skin(g, V, K.grid(2, len(LID)), HATCH, out=lambda c: (c[0] - 12, c[1] - 10, 0), back=PLY.but(name="plylid"), along=(0, 0, 1), name="lid", th=.42, ew=.4, crease=60, rimmat=TRIM)
    g.cyl(P(BX, 24.35, 0), "z", .42, 2 * w, ZINC, sides=8, name="pianohinge")
    for h in (-6.4, 0, 6.4):                              # ribs inside
        for (x0, y0), (x1, y1) in zip(LID[:-1], LID[1:]):
            d = np.array([x1 - x0, y1 - y0]) / math.hypot(x1 - x0, y1 - y0)
            n = np.array([d[1], -d[0]]) * .72
            g.beam(P(x0 + n[0], y0 + n[1], h), P(x1 + n[0], y1 + n[1], h), .7, .6, OAK, name="lidrib", skip=("east", "west"))
    g.box(P(24.6, 11.2, -1.5), P(25.05, 12.7, 1.5), M.DARKMETAL, name="lockplate")
    g.box(P(25.0, 11.75, -1.1), P(25.45, 12.15, 1.1), M.CHROME, name="lockhandle")
    g.box(P(24.6, 9.6, -HI + .3), P(24.95, 10.1, HI - .3), SEAL, name="lidseal")
    for h in (-7.6, 7.6):
        g.box(P(19.9, 20.5, h - .1 if h > 0 else h - .5), P(20.7, 22.0, h + .5 if h > 0 else h + .1), M.DARKMETAL, name="strutbracket")
    A, B = np.array(STRUT_A), np.array(STRUT_B)
    h = 8.35
    s = b.group("StrutL", P(*A, h))
    d = (B - A) / np.linalg.norm(B - A)
    s.tube(P(*A, h), P(*(A + d * 8.2), h), .36, BLK, sides=8, name="strut")
    r = s.group("StrutRodL", P(*B, h))
    r.tube(P(*(A + d * 1.0), h), P(*B, h), .2, M.CHROME, sides=4, name="strutrod")
    r.box(P(*(B - .4), h - .35), P(*(B + .4), h + .3), M.DARKMETAL, name="struteye")
    b.box(P(A[0] - .5, A[1] - .5, h - .3), P(A[0] + .5, A[1] + .5, HI + .02), M.DARKMETAL, sym=True, name="strutfoot")
    b.mirror(s, lambda n: n.replace("RodL", "RodR").replace("StrutL", "StrutR"))
    H, L0 = np.array(LID[0]), np.linalg.norm(B - A)
    keys = {}
    for f in range(FRAMES):
        t = OPEN * f / (FRAMES - 1)
        C = H + rot(0, 0, t)[:2, :2] @ (B - H)
        turn, slide = aim(A, B, C), d * (np.linalg.norm(C - A) - L0)
        k = {"Hatch": dict(rot=(0, 0, t))}
        for e in "LR":
            k["Strut" + e], k["StrutRod" + e] = dict(rot=(0, 0, turn)), dict(off=(slide[0], slide[1], 0))
        keys[f] = k
    v.anim("hatch", FRAMES, keys)


# ---------------------------------------------------------------- drawbar

def jerrycan(b, x, h, mat):
    """Standing across the drawbar."""
    y = 8.35
    b.box(P(x - .95, y, h - 1.9), P(x + .95, y + 5.0, h + 1.9), mat, name="can")
    b.box(P(x - 1.08, y + .7, h - 1.45), P(x + 1.08, y + 4.2, h + 1.45), mat, name="canpress")
    b.box(P(x - .7, y + 5.0, h - 1.5), P(x + .7, y + 5.35, h + .4), mat, name="cantop")
    for z in (-1.4, .2):
        b.box(P(x - .3, y + 5.3, h + z - .15), P(x + .3, y + 6.0, h + z + .15), mat, name="canpost")
    b.box(P(x - .3, y + 5.9, h - 1.6), P(x + .3, y + 6.2, h + .4), mat, name="cangrip")
    b.cyl(P(x, y + 5.3, h + 1.2), "y", .55, .8, BLK, sides=8, name="cancap")


def drawbar(b):
    b.beam(P(-12.6, 7.2, 7.2), P(-25.4, 6.9, 1.0), 1.2, 1.9, SUB, sym=True, name="drawbar", ext=.3)
    b.box(P(-19.6, 6.3, -3.8), P(-18.4, 7.7, 3.8), SUB, name="crossbar")
    b.box(P(-26.0, 7.7, -1.7), P(-22.2, 8.05, 1.7), SUB, name="gusset")
    coupler(b, PX, -23.8)
    jockey(b, -21.0, 4.3)
    b.box(P(-21.7, 6.4, 2.6), P(-20.3, 7.8, 4.0), M.DARKMETAL, name="clampfoot")
    # tray with a battery box and two cans
    b.box(P(-20.0, 7.7, -5.4), P(-14.6, 8.35, 5.4), TREADPLATE, name="tray")
    b.box(P(-20.1, 8.3, -5.5), P(-19.8, 9.7, 5.5), CAGE, name="trayrail")
    for h in (-3.4, .6):
        jerrycan(b, -17.6 if h < 0 else -17.6, h, painted("can" + ("a" if h < 0 else "b"), "accent" if h > 0 else "primary", wear=.25))
    b.box(P(-19.0, 8.3, 2.9), P(-16.0, 11.6, 5.1), BLK, name="battery")
    b.box(P(-19.1, 11.5, 2.8), P(-15.9, 12.1, 5.2), DARK, name="batterylid")
    b.box(P(-18.7, 12.0, 3.2), P(-18.1, 12.4, 3.8), LEVERRED, name="terminal")
    belt = M.Mat("belt", (60, 62, 68), grain=.05, edge=.1, dirt=.4)
    b.box(P(-18.8, 11.0, -5.42), P(-16.4, 11.5, 2.62), belt, name="canbelt")


LEVERRED = M.Mat("terminal", (196, 40, 32), grain=.04, edge=.18, dirt=.4)


# ---------------------------------------------------------------- cargo

def duffel(g, c, L, r, color, axis=(0, 0, 1), strap=(48, 42, 38)):
    """Round canvas bag lying along axis, with a zip on top, end seams and two carrying straps."""
    a, c = np.asarray(axis, float) / np.linalg.norm(axis), np.asarray(c, float)

    def f(q):
        u = (q.P - c) @ a
        o = np.full((len(u), 3), np.nan)
        o[np.abs(np.abs(u) - L * .25) < .42] = strap
        side = np.linalg.norm((q.P - c - u[:, None] * a) * [1, 0, 1], axis=1)
        o[(side < .16) & (q.P[:, 1] > c[1]) & (np.abs(u) < L * .4)] = (196, 170, 96)
        return (1 + .12 * np.sin(u * 2.1 + 1) * (np.abs(u) > L * .3)) * (1 + .22 * (M.vnoise(q.P, 1.5, 5) - .5)), o
    m = M.Mat("duffel", color, pattern=f, grain=.06, mottle=.08, edge=.08, dirt=.3)
    cap = m.but(name="duffelend", pattern=lambda q: np.where(np.abs(np.linalg.norm(q.P - c - ((q.P - c) @ a)[:, None] * a, axis=1) - r * .72) < .12, .6, 1.0))
    g.cyl(c, a, r, L, m, cap=cap, sides=12, name="duffel")
    g.cyl(c, a, r * .82, L + .5, m, cap=cap, sides=12, name="duffelend")
    R = frame_along(a)
    up = np.array([0, 1.0, 0])
    for s in (-1, 1):
        w = R[:, 2] * s * .5
        p = [c + a * (L * .25) * k + up * (r - .1) + w for k in (-1, 1)]
        q = [c + a * (L * .12) * k + up * (r + .8) + w * .5 for k in (-1, 1)]
        g.path([p[0], q[0], q[1], p[1]], .3, M.Mat("strap", strap, grain=.05, edge=.1, dirt=.3), name="duffelstrap")


def bedroll(g, x, y, h, L, r):
    def f(q):
        o = np.full((len(q.P), 3), np.nan)
        o[np.abs(np.abs(q.P[:, 2] - 8 - h) - L * .28) < .35] = (92, 58, 34)
        return 1 + .08 * np.sin(q.P[:, 2] * 2.4), o
    m = M.Mat("bedroll", (96, 112, 78), pattern=f, grain=.06, mottle=.08, edge=.08, dirt=.3)
    end = m.but(name="bedrollend", pattern=lambda q: np.where((np.hypot(q.P[:, 0] - x, q.P[:, 1] - y) / .62) % 1 < .35, .55, 1.08))
    g.cyl(P(x, y, h), "z", r, L, m, cap=end, sides=12, name="bedroll")


def luggage(g):
    """On the mattress: only what the windows show matters."""
    y = BED + .1
    crate(g, -11.6, -4.6, y, y + 4.4, -7.6, -.6, tone=(164, 122, 74), ry=4)
    duffel(g, P(-7.6, y + 2.4, 4.2), 8.4, 2.5, (78, 92, 66), axis=(1, 0, .10))
    duffel(g, P(-6.6, y + 6.1, -3.9), 6.0, 1.7, (150, 66, 40), axis=(1, 0, -.12))
    duffel(g, P(1.2, y + 2.6, -.4), 13.0, 2.7, (52, 74, 104), axis=(.10, 0, 1))
    crate(g, 5.4, 12.6, y, y + 4.6, -7.8, 1.4, tone=(146, 104, 62), ry=-3)
    sack(g, P(9.0, y + 1.9, 5.2), 7.4, 3.7, 6.0)
    bedroll(g, 8.6, y + 6.4, -3.0, 9.6, 1.8)


def cargo(g):
    f = FLOOR + .05
    crate(g, 18.2, 23.4, f, 13.9, .9, 8.0, tone=(172, 130, 80))
    sack(g, P(20.9, f + 1.6, -4.4), 6.8, 3.0, 5.0, ry=90)
    sack(g, P(20.7, f + 4.2, -4.3), 6.2, 2.4, 4.6, color=(190, 164, 118), ry=88)
    y = 15.85
    crock(g, 20.0, y, -6.6, 1.25, 2.6, (150, 90, 56))
    crock(g, 20.4, y, -3.6, 1.0, 2.0, (196, 180, 150))
    crate(g, 18.7, 21.9, y, y + 2.4, 3.2, 7.8, tone=(182, 146, 96), batten=.45)
    g.box(P(19.0, y + 1.9, 3.8), P(21.6, y + 2.75, 7.2), M.Mat("loaves", (178, 112, 52), pattern=lambda c: .86 + .3 * np.abs(np.sin(c.P[:, 2] * 1.8)), grain=.06, edge=.15), name="loaves")
    crock(g, 20.3, y, .6, .8, 1.7, (92, 110, 84))
    for h, w, col in ((-6.8, 1.0, (92, 110, 84)), (-4.6, .8, (176, 140, 70)), (-2.8, .9, (150, 66, 40)), (4.0, 1.0, (120, 84, 56)), (6.4, .9, (86, 96, 124))):
        crock(g, 19.0, 19.9, h, w, 1.7, col)


def crock(g, x, y, h, r, H, color):
    m = M.Mat("crock", color, grain=.05, mottle=.1, edge=.16, dirt=.2)
    g.cyl(P(x, y + H * .42, h), "y", r, H * .84, m, sides=8, name="crock")
    g.cyl(P(x, y + H * .92, h), "y", r * .72, H * .16, M.Mat("cork", (190, 150, 100), grain=.1, edge=.1), sides=8, name="crocklid")


def build():
    v = Vehicle("sleepertrailer")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(25, 7, 0))
    brake = b.group("BrakeOn", P(25, 7, 0))
    load = b.group("Loaded", P(21, FLOOR, 0))
    bed = b.group("BedLoaded", P(0, BED, 0))
    chassis(b)
    shell(b)
    door(b)
    fenders(b)
    bunk(b)
    galley(b, on, brake)
    hatch(v, b)
    axle(v, "RL", AX, WY, 7.7, WH, WR, WW, 3.2)
    drawbar(b)
    cargo(load)
    luggage(bed)
    v.toggle("bedloaded", "BedLoaded")
    finish(v, ["RL"])
    return v, dict(width=1024, density=5.0, dirt=0.5, dirt_height=12.0, isolate=("WheelRL", "WheelRR", "Loaded", "BedLoaded", "Hatch"))
