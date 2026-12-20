"""Cargo trailer: a long steel box on two torsion axles under a laced tarp on hoops, for the UTVs.

Points are P(x, y, h) as in _trailer.py. Axles at x = 8 -/+ 6.2, coupler at x = -32.8 (trailer.length 2.55), wheels 12.1 px out."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle, rot

from ._trailer import (AMBER, BLK, CAGE, DARK, INSIDE, P, ROPE, SUB, TREADPLATE, ZINC, axle, barrel, coupler, crate, finish, jockey, lamps, mudflap,
                       painted, plate, pressed, reflector, sack, turned, wood)

PX = 8 - 16 * 2.55                      # coupler
AXLES, WY, WH, WR, WW = (1.8, 14.2), 5.6, 12.1, 5.6, 4.0
X0, X1 = -13.0, 29.4                    # box, outside
HB = 9.4                                # box, half width
Y0, Y1 = 8.9, 16.6                      # floor, top of the steel sides
BOWS = [X0 + .5 + k * (X1 - X0 - 1.0) / 5 for k in range(6)]
ARCH = [(9.75, 15.9), (9.75, 23.2), (8.5, 25.9), (5.4, 27.4), (0.0, 27.9)]         # the tarp's cross section (h, y)
FLAP = 23.4                             # the rear opening ends here


# ---------------------------------------------------------------- graphics

def _word(c, text, y, px, d=1.0):
    """Lettering on a face looking towards +x (d = 1) or -x (d = -1)."""
    m = M.text_mask(text)
    return M.stamp(m, (0, y + 2.5 * px, 8 + d * m.shape[1] * px / 2), (0, 0, -d), (0, -1, 0), px)(c)


def side_gfx(c):
    """Slanted stripes rising towards the back, in front of and behind the wheels, and the number on the front bay."""
    x, y = c.P[:, 0], c.P[:, 1]
    s = x - .55 * (y - 12)
    g = np.zeros(len(x), int)
    if abs(c.n[2]) < .5:
        return g
    for a, b, k in ((-7.1, -6.3, 3), (-5.7, -2.6, 2), (19.0, 21.9, 2), (22.5, 23.3, 3)):
        g[(s > a) & (s < b)] = k
    return g


def gate_gfx(c):
    g = np.zeros(len(c.P), int)
    if c.n[0] > .8:
        s = np.abs(c.P[:, 2] - 8) - .5 * (c.P[:, 1] - 12)
        g[(s > 5.8) & (s < 7.1)] = 2
        g[(s > 5.2) & (s < 5.55)] = 3
        g[_word(c, "FALX", 12.6, .62)] = 5
    return g


def cloth(c):
    """Woven, with folds pulled towards the eyelets along the lower edge, seams beside the hoops, and creases."""
    x, y = c.P[:, 0], c.P[:, 1]
    k = {"east": (2, 1), "west": (2, 1), "up": (0, 2), "down": (0, 2)}.get("east" if abs(c.n[0]) > .7 else "up" if abs(c.n[1]) > .7 else "", (0, 1))
    u = c.P[:, k[0]]
    fold = 1 - .13 * (.5 + .5 * np.cos(u * 2 * math.pi / LACE)) * (1 - M.smooth(y, 16.5, 21.0))
    weave = np.where(((u / .34) % 1 < .5) ^ ((c.P[:, k[1]] / .34) % 1 < .5), .985, 1.015)
    crease = 1 - .16 * np.abs(M.vnoise(c.P * [.45, 1, .6], 2.4, 31) - .5) * 2
    m = fold * weave * crease
    if abs(c.n[0]) < .7:
        d = np.abs((x - BOWS[0] + .5 * BAY) % BAY - .5 * BAY)
        m = m * np.where(np.abs(d - .75) < .09, .72, np.where(d < .75, 1.05, 1.0))
    return m


BAY = BOWS[1] - BOWS[0]
LACE = BAY / 3


def tarp_gfx(c):
    x, y, h = c.P[:, 0], c.P[:, 1], c.P[:, 2] - 8
    g = np.zeros(len(x), int)
    if abs(c.n[2]) > .8:                    # sides: name between a double line
        g[(y > 17.1) & (y < 17.9)] = 1
        g[(y > 18.15) & (y < 18.45)] = 3
        g[M.lettering("FALX", (8.2, 21.0), .84)(c)] = 1
        s = np.abs(x - 8.2) - .35 * (y - 21)
        g[(np.abs(y - 21) < 2.1) & (((s > 9.2) & (s < 10.6)) | ((s > 11.2) & (s < 11.8)))] = 1
    elif c.n[1] > .8:                       # roof: the name, to be read from behind, two stripes
        a = np.abs(h)
        g[(a > 6.6) & (a < 7.4)] = 1
        m = M.text_mask("FALX")
        g[M.stamp(m, (17.0, 0, 8 + m.shape[1] * .325), (0, 0, -1), (1, 0, 0), .65)(c)] = 1
        m = M.text_mask("42")
        g[M.stamp(m, (22.0, 0, 8 + m.shape[1] * .325), (0, 0, -1), (1, 0, 0), .65)(c)] = 3
    return g


PLAIN = painted("panel", wear=.08)
TOP = painted("flange", wear=.12)
SIDE = painted("side", wear=0, density=6, graphics=side_gfx)
GATE = painted("gatefield", wear=0, density=6, graphics=gate_gfx)
TARP = painted("tarp", "secondary", grain=.035, mottle=.06, edge=.05, wear=0, dirt=.7, reflect=None, pattern=cloth, density=5)
LETTERED = TARP.but(name="tarpname", graphics=tarp_gfx)
UNDER = TARP.but(name="tarpinside", pattern=lambda c: .50 * cloth(c), dirt=.3)


# ---------------------------------------------------------------- chassis and box

def box(b):
    b.box(P(X0 + .4, 8.3, -HB + .3), P(X1 - .4, Y0, HB - .3), wood("floor", (140, 106, 68), 3.1), face_mats={"down": DARK}, name="floor")
    b.box(P(X0, 6.4, 5.2), P(X1, 8.4, 6.6), SUB, sym=True, name="rail")
    for x in (-9.0, -5.6, 8.0, 20.6, 25.0):
        b.box(P(x - .6, 7.2, -HB + .4), P(x + .6, 8.35, HB - .4), SUB, name="cross")
    for x in AXLES:
        b.box(P(x - 6.3, 5.7, -7.1), P(x - 4.9, 7.1, 7.1), ZINC, name="axletube")
        b.box(P(x - 6.8, 5.4, 5.0), P(x - 4.4, 7.2, 6.8), SUB, sym=True, name="axleplate")
    # sides: sill, posts under the hoops, a pressed field in every bay, the flange the tarp is laced over
    b.box(P(X0, 7.9, HB - .8), P(X1, 9.2, HB + .2), TOP, sym=True, name="sill")
    for x in BOWS:
        b.box(P(x - .55, 8.0, HB - .75), P(x + .55, Y1 - .75, HB + .3), TOP, sym=True, name="post")
    b.box(P(X0 + .5, 9.0, HB - .5), P(X1 - .5, Y1, HB - .2), SIDE, face_mats={"north": INSIDE}, sym=True, name="wall")
    for x0, x1 in zip(BOWS[::4], BOWS[1::4]):
        field(b, x0 + .75, x1 - .75, 9.35, 15.3)
    b.box(P(X0 + .2, Y1 - .5, HB - .6), P(X1, Y1 + .1, HB + .05), TOP, sym=True, name="flange")
    # front wall
    b.box(P(X0 + .1, 8.0, -HB + .5), P(X0 + .5, Y1, HB - .5), PLAIN, face_mats={"east": INSIDE}, name="front")
    for h0, h1 in ((-8.5, -5.0), (5.0, 8.5), (-4.6, 4.6)):
        pressed(b, X0 + .1, -1, 9.3, 15.8, h0, h1, PLAIN)


def field(b, x0, x1, y0, y1, d=.42, bev=.7):
    """Pressed field of a side bay, standing out of the wall."""
    z = HB - .2
    V = [P(x0, y0, z), P(x1, y0, z), P(x1, y1, z), P(x0, y1, z)]
    W = [P(x0 + bev, y0 + bev, z + d), P(x1 - bev, y0 + bev, z + d), P(x1 - bev, y1 - bev, z + d), P(x0 + bev, y1 - bev, z + d)]
    F = [(4, 5, 6, 7)] + [(k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4) for k in range(4)]
    K.skin(b, V + W, F, SIDE, out=(0, 0, 1), back=False, rim=False, flat=False, name="field", sym=True, ew=.2)


def tail(b, on, brake):
    b.box(P(X1 - .6, 9.1, -8.5), P(X1 - .1, Y1 - .2, 8.5), PLAIN, face_mats={"west": INSIDE}, name="gate")
    pressed(b, X1 - .1, 1, 9.7, 15.9, -7.9, 7.9, GATE)
    b.tube(P(X1 - .35, Y1 + .1, -8.5), P(X1 - .35, Y1 + .1, 8.5), .5, CAGE, sides=8, name="gaterail")
    for h in (-6.3, 0, 6.3):
        b.cyl(P(X1 + .1, 8.9, h), "z", .45, 1.9, ZINC, sides=8, name="hinge")
        b.box(P(X1 - .1, 9.0, h - .55), P(X1 + .16, 10.1, h + .55), ZINC, name="hingeleaf")
    b.box(P(X1 - .2, 14.0, 7.8), P(X1 + .4, 15.5, 9.7), ZINC, sym=True, name="latch")
    b.beam(P(X1 + .55, 14.75, 9.3), P(X1 + .75, 14.75, 6.9), .55, .55, BLK, sym=True, name="latchbar")
    # rear beam: lamps, number plate, triangles, rubber buffers
    b.box(P(X1 - 1.0, 5.6, -HB - .3), P(X1 + .4, 8.2, HB + .3), SUB, name="rearbeam")
    lamps(b, on, brake, X1 + .4, 6.95, 6.8, w=4.9, t=2.1)
    plate(b, X1 + .4, 6.9, 0)
    b.box(P(X1 - .1, 3.7, 7.5), P(X1 + .2, 5.7, 9.7), BLK, sym=True, name="reflexplate")
    reflector(b, X1 + .2, 4.7, 8.6, .9)
    b.box(P(X1 - .6, 3.8, -4.2), P(X1 + .7, 4.4, 4.2), TREADPLATE, name="step")
    for s in (-1, 1):
        b.box(P(X1 - .3, 4.3, s * 3.6 - .35), P(X1 + .2, 5.7, s * 3.6 + .35), SUB, name="stephanger")


def fenders(b):
    """One long guard over both wheels: flat top, slanted ends, rolled black lip."""
    a, e = AXLES
    top = 14.1
    line = [(a - 6.6, 8.2), (a - 5.9, 10.9), (a - 3.6, 13.3), (a - 1.0, top), (8.0, top), (e + 1.0, top), (e + 3.6, 13.3), (e + 5.9, 10.9), (e + 6.6, 8.2)]
    cen = [(min(max(x, a + 1), e - 1), 8.0) for x, _ in line]
    V = []
    for k, h in ((0, HB - .1), (0, 13.75), (.6, 14.35)):
        for (x, y), (cx, cy) in zip(line, cen):
            d = np.array([cx - x, cy - y])
            d = d / np.linalg.norm(d) * k
            V.append(P(x + d[0], y + d[1], h))

    def gfx(c):
        h = np.abs(c.P[:, 2] - 8)
        return np.where(h > 13.71, 6, np.where((h > 12.2) & (h < 13.1), 2, 0))

    def out(c):
        return (0 if abs(c[0] - 8) < 4 else c[0] - 8, 6.0, 8.0 if c[2] > 21.8 else 0)
    K.skin(b, V, K.grid(3, len(line)), painted("fender", wear=0, density=6, graphics=gfx), out=out, back=BLK, sym=True, name="fender", th=.24, ew=.2, crease=18)
    mudflap(b, e + 6.85, 3.6, 8.2, HB + .8, 13.9)
    for x in (a - 6.3, e + 6.6):
        b.box(P(x - .3, 7.9, HB), P(x + .3, 8.5, 13.2), ZINC, sym=True, name="stay")
    for x in (-9.2, 24.6):
        b.box(P(x - 1.2, 8.15, HB + .18), P(x + 1.2, 8.9, HB + .36), AMBER, sym=True, name="marker", density=8)


# ---------------------------------------------------------------- tarp

def hoop(b, x, r=.34):
    pts = [P(x, Y1 - .6, 9.2), P(x, 23.0, 9.2), P(x, 25.45, 8.05), P(x, 26.9, 5.1), P(x, 27.35, 0)]
    b.path(pts, 2 * r, CAGE, name="hoop", sym=True, skip=("east", "west"))


def tarp(b):
    for x in (*BOWS[1:-1], X1 - .75):
        hoop(b, x)
    # stretched over the hoops, sagging a little between them
    xs = sorted([X0 - .1, *BOWS[1:-1], X1 + .1] + [(p + q) / 2 for p, q in zip(BOWS[:-1], BOWS[1:])])
    prof = ARCH + [(-h, y) for h, y in ARCH[-2::-1]]
    V = []
    for h, y in prof:
        for i, x in enumerate(xs):
            s = .40 * (i % 2)
            edge = y < 16.5
            hh = h * (1 - s / 9.75 * (.35 if edge else 1.0))
            V.append(P(x, y if edge else y - s * max(0, (y - 22) / 6), hh))
    n = len(xs)
    K.skin(b, V, K.grid(len(prof), n), LETTERED, out=lambda c: (0, (c[1] - 20) if c[1] > 23 else 0, c[2] - 8), back=UNDER, name="tarp", th=.22, ew=.34, crease=14)
    half = [(h, y) for h, y in prof]
    # closed front, laced down to the wall
    K.poly(b, [P(X0 - .05, y, h) for h, y in half], TARP.but(name="tarpfront"), out=(-1, 0, 0), along=(0, 0, 1), back=UNDER, name="tarpfront", th=.22)
    # back: the top stays closed, the flap is rolled up under it and strapped
    up = [P(X1 + .02, FLAP, 9.7)] + [P(X1 + .02, y, h) for h, y in half[2:-2]] + [P(X1 + .02, FLAP, -9.7)]
    K.poly(b, up, TARP.but(name="tarpback"), out=(1, 0, 0), along=(0, 0, 1), back=UNDER, name="tarpback", th=.22)
    end = TARP.but(name="flapend", pattern=lambda c: np.where((np.hypot(c.P[:, 0] - X1 - .2, c.P[:, 1] - FLAP) / .5) % 1 < .35, .5, 1.0))
    b.cyl(P(X1 + .25, FLAP, 0), "z", 1.05, 18.6, TARP.but(name="flaproll", pattern=lambda c: cloth(c) * (1 + .08 * np.sin(c.P[:, 2] * 2.6))), cap=end, sides=12, name="flaproll")
    belt = M.Mat("belt", (44, 45, 50), pattern=lambda c: np.where((c.P[:, 1] / .3) % 1 < .5, .88, 1.08), grain=.04, edge=.08, dirt=.4)
    for h in (2.9, 7.6):
        b.ring(P(X1 + .25, FLAP, h), "z", 1.2, .16, .75, belt, sides=12, sym=True, name="strap", skip=("down", "north", "south", "east", "west"))
        b.box(P(X1 + 1.28, FLAP - 2.4, h - .32), P(X1 + 1.42, FLAP + .1, h + .32), belt, rot_=(0, 0, -4), sym=True, name="strapend")
        b.box(P(X1 + 1.3, FLAP - .5, h - .5), P(X1 + 1.55, FLAP + .3, h + .5), M.STEEL, sym=True, name="buckle")
    # edges of the opening, bound and tied to the posts
    b.box(P(X1 - .1, Y1 + .2, 8.75), P(X1 + .16, FLAP, 9.72), TARP.but(name="binding"), sym=True, name="binding")
    for y in (18.2, 20.2, 22.0):
        b.box(P(X1 + .1, y - .16, 8.7), P(X1 + .3, y + .16, 9.86), ROPE, sym=True, name="tie")
    lacing(b)


def lacing(b):
    """Rope zigzag between the eyelets in the hem and the hooks under the flange."""
    n = int(round((X1 - X0 - 1.6) / LACE))
    x = [X0 + .8 + k * (X1 - X0 - 1.6) / n for k in range(n + 1)]
    ye, yh, h = 16.35, 14.75, HB + .62
    for k in range(n + 1):
        b.box(P(x[k] - .25, ye - .25, h - .2), P(x[k] + .25, ye + .25, h + .02), M.BRASS, sym=True, name="eyelet", skip=("north", "east", "west"))
    for k in range(n):
        m = (x[k] + x[k + 1]) / 2
        b.box(P(m - .16, yh - .35, HB + .2), P(m + .16, yh + .05, h + .08), M.DARKMETAL, sym=True, name="hook", skip=("north", "up"))
        b.beam(P(x[k], ye, h), P(m, yh, h - .12), .2, .2, ROPE, sym=True, name="lace", skip=("east", "west", "north", "down"))
        b.beam(P(m, yh, h - .12), P(x[k + 1], ye, h), .2, .2, ROPE, sym=True, name="lace", skip=("east", "west", "north", "down"))
    # the same across the front
    n = 8
    z = [-8.6 + k * 17.2 / n for k in range(n + 1)]
    for k in range(n):
        m = (z[k] + z[k + 1]) / 2
        b.beam(P(X0 - .32, 16.4, z[k]), P(X0 - .42, 15.3, m), .2, .2, ROPE, name="lace", skip=("east", "west"))
        b.beam(P(X0 - .42, 15.3, m), P(X0 - .32, 16.4, z[k + 1]), .2, .2, ROPE, name="lace", skip=("east", "west"))
        b.box(P(X0 - .5, 14.95, m - .16), P(X0 + .1, 15.3, m + .16), M.DARKMETAL, name="hook")


# ---------------------------------------------------------------- drawbar

def drawbar(b, w):
    b.beam(P(-11.6, 7.2, 7.4), P(-25.6, 6.9, 1.0), 1.2, 1.9, SUB, sym=True, name="drawbar", ext=.3)
    b.box(P(X0 - .6, 6.2, -8.0), P(X0 + .6, 8.3, 8.0), SUB, name="headbeam")
    b.box(P(-18.4, 6.3, -4.2), P(-17.2, 7.7, 4.2), SUB, name="crossbar")
    b.box(P(-26.3, 7.7, -1.7), P(-22.4, 8.05, 1.7), SUB, name="gusset")
    coupler(b, PX, -24.2)
    jockey(b, -21.4, 4.15)
    b.box(P(-22.1, 6.4, 2.6), P(-20.7, 7.8, 4.0), M.DARKMETAL, name="clampfoot")
    # tool box of tread plate
    b.box(P(-20.4, 8.1, -5.0), P(-17.0, 11.2, 5.0), TREADPLATE, name="toolbox")
    b.box(P(-20.6, 11.1, -5.2), P(-16.9, 11.8, 5.2), TREADPLATE, name="toollid")
    for h in (-3.2, 3.2):
        b.box(P(-20.85, 10.3, h - .45), P(-20.4, 11.5, h + .45), M.CHROME, name="toollatch")
        b.box(P(-20.2, 7.4, h - .5), P(-17.2, 8.2, h + .5), SUB, name="toolfoot")
    b.box(P(-20.62, 9.2, -1.3), P(-20.4, 9.7, 1.3), BLK, name="toolhandle")
    # spare wheel on a bracket at the front wall, facing forwards
    c = P(-14.9, 14.2, 0)
    turned(w.parts, w.pivot, c, rot(0, -90, 0), b)
    b.box(P(-14.6, 8.2, -1.0), P(-13.2, 12.0, 1.0), SUB, name="sparepost")
    b.box(P(-14.0, 12.0, -2.2), P(X0 + .2, 16.2, 2.2), SUB, name="sparehub")
    b.cyl(P(-16.9, 14.2, 0), "x", .42, 1.0, M.CHROME, sides=8, name="sparenut")
    b.beam(P(-17.2, 15.5, 0), P(-17.2, 12.9, 0), .5, .35, M.STEEL, up=(1, 0, 0), name="sparewing")


def cargo(g):
    """Stacked up to the opening at the back; deeper in only what can be seen over it."""
    f = Y0 + .1
    pine, dark, pale = (172, 130, 80), (146, 104, 62), (190, 164, 118)
    crate(g, 19.6, 27.6, f, 17.4, -8.2, -.2, tone=pine)
    crate(g, 20.6, 26.6, 17.42, 22.4, -7.4, -1.4, tone=dark, ry=-6)
    sack(g, P(24.2, f + 1.8, 4.4), 7.2, 3.6, 7.0)
    sack(g, P(24.0, f + 5.2, 4.2), 7.0, 3.5, 7.0, color=pale, ry=95)
    sack(g, P(24.1, f + 8.4, 4.1), 6.8, 3.3, 6.8, ry=-84)
    sack(g, P(23.6, f + 11.4, 4.0), 6.2, 3.0, 5.4, color=pale, ry=-68)
    barrel(g, 14.6, f, 20.4, -4.2, 3.9)
    crate(g, 10.2, 18.4, f, 20.6, .6, 8.4, tone=(160, 120, 74))


def build():
    v = Vehicle("cargotrailer")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(X1, 7, 0))
    brake = b.group("BrakeOn", P(X1, 7, 0))
    load = b.group("Loaded", P(8, Y0, 0))
    box(b)
    tail(b, on, brake)
    fenders(b)
    tarp(b)
    w = axle(v, "RL1", AXLES[0], WY, 7.7, WH, WR, WW, 3.2)
    axle(v, "RL2", AXLES[1], WY, 7.7, WH, WR, WW, 3.2, share=(list(w.parts), AXLES[0]))
    drawbar(b, w)
    cargo(load)
    finish(v, ["RL1", "RL2"])
    return v, dict(width=1024, density=5.0, dirt=0.5, dirt_height=12.0, isolate=("WheelRL1", "WheelRL2", "WheelRR1", "WheelRR2", "Loaded"))
