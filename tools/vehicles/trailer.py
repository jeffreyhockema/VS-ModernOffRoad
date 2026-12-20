"""Utility trailer: a light open steel box on one torsion axle, for anything with a tow ball.

Points are P(x, y, h) as in _trailer.py. Axle x = 8, coupler at x = -21.6 (trailer.length 1.85), wheels 11.3 px out."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._trailer import (AMBER, BLK, CAGE, DARK, INSIDE, P, SUB, ZINC, axle, barrel, coupler, crate, finish, jockey, lamps, mudflap, net, painted, plate,
                       pressed, reflector, roll, sack, wood)

PX = 8 - 16 * 1.85                      # coupler
AX, WY, WH, WR, WW = 8.0, 5.2, 11.3, 5.2, 3.8
X0, X1 = -5.5, 20.5                     # box, outside
HB = 8.6                                # box, half width
Y0, Y1 = 8.2, 16.4                      # floor, top of the panels


# ---------------------------------------------------------------- graphics

def _word(c, text, y, px, d=1.0):
    """Lettering on a face looking towards +x (d = 1) or -x (d = -1)."""
    m = M.text_mask(text)
    return M.stamp(m, (0, y + 2.5 * px, 8 + d * m.shape[1] * px / 2), (0, 0, -d), (0, -1, 0), px)(c)


def side_stripes(c):
    """Slanted race stripes in front of and behind the wheel."""
    s = c.P[:, 0] - .55 * (c.P[:, 1] - 12)
    g = np.zeros(len(s), int)
    if abs(c.n[2]) > .5:
        for a, b, k in ((-3.6, -.6, 2), (.1, 1.0, 3), (15.4, 16.3, 3), (17.0, 19.4, 2)):
            g[(s > a) & (s < b)] = k
    return g


def side_name(c):
    g = np.zeros(len(c.P), int)
    if abs(c.n[2]) > .5:
        g[(np.abs(c.P[:, 0] - 8 - .3 * (c.P[:, 1] - 14.8)) < 5.0) & (np.abs(c.P[:, 1] - 14.8) < 1.45)] = 6
        g[M.lettering("FALX", (8, 14.8), .44)(c)] = 5
    return g


def front_gfx(c):
    g = np.zeros(len(c.P), int)
    if c.n[0] < -.8:
        g[(np.abs(c.P[:, 2] - 8) < 2.12) & (np.abs(c.P[:, 1] - 12.6) < 1.75)] = 5
        g[_word(c, "42", 12.6, .52, -1)] = 6
    return g


def gate_gfx(c):
    g = np.zeros(len(c.P), int)
    if c.n[0] > .8:
        s = np.abs(c.P[:, 2] - 8) - .5 * (c.P[:, 1] - 12)
        g[(s > 5.4) & (s < 6.6)] = 2
        g[(s > 4.9) & (s < 5.2)] = 3
        g[_word(c, "FALX", 12.4, .56)] = 5
    return g


PLAIN = painted("panel", wear=.08)
TOP = painted("flange", wear=.12)
RIB = painted("rib", wear=0, density=6, graphics=side_stripes)
NAME = painted("sidename", wear=0, density=6, asym=True, graphics=side_name)
FRONT = painted("frontfield", wear=0, density=6, graphics=front_gfx)
GATE = painted("gatefield", wear=0, density=6, graphics=gate_gfx)


# ---------------------------------------------------------------- box

def corrugated(g, x0, x1, n):
    """Pressed side panel between two posts: n upright ribs standing .5 px out."""
    pitch = (x1 - x0) / n
    q = [(x0, 0)] + [(x0 + (k + f) * pitch, o) for k in range(n) for f, o in ((.16, 0), (.32, 1), (.68, 1), (.84, 0))] + [(x1, 0)]
    V = [P(x, y, HB - .45 + .5 * o) for y in (Y0 - .3, Y1) for x, o in q]
    K.skin(g, V, K.grid(2, len(q)), RIB, out=(0, 0, 1), th=.2, ew=.18, back=INSIDE, sym=True, name="rib", rim=False, flat=False)


def box(b):
    # plank floor on cross members and two rails
    b.box(P(X0 + .4, 7.6, -HB + .3), P(X1 - .4, Y0, HB - .3), wood("floor", (146, 110, 70), 2.85), face_mats={"down": DARK}, name="floor")
    for x in (-1.0, 14.6, 19.4):
        b.box(P(x - .6, 6.9, -HB + .4), P(x + .6, 7.7, HB - .4), SUB, name="cross")
    for x in (-1.2, 8.0, 17.2):
        b.box(P(x - .25, Y0 - .05, -HB + .5), P(x + .25, Y0 + .1, HB - .5), ZINC, name="floorstrip")
    b.box(P(X0, 6.3, 5.4), P(X1, 7.7, 6.6), SUB, sym=True, name="rail")
    # sides: sill, posts, two ribbed bays and the name panel over the wheel
    b.box(P(X0, 7.4, HB - .8), P(X1, 8.6, HB + .2), TOP, sym=True, name="sill")
    for x in (X0 + .55, 1.6, 14.4, X1 - .55):
        b.box(P(x - .55, 7.5, HB - .75), P(x + .55, Y1 + .1, HB + .3), TOP, sym=True, name="post")
    corrugated(b, X0 + 1.0, 1.2, 2)
    corrugated(b, 14.8, X1 - 1.0, 2)
    b.box(P(2.0, 8.4, HB - .6), P(14.0, Y1, HB - .25), NAME, face_mats={"north": INSIDE}, sym=True, name="name")
    # top rail all round, satin tube, with corner caps and lashing eyes
    yt, z = Y1 + .3, HB - .2
    b.tube(P(X0 + .3, yt, z), P(X1 - .3, yt, z), .52, CAGE, sides=8, sym=True, name="toprail")
    b.tube(P(X0 + .3, yt, -z), P(X0 + .3, yt, z), .52, CAGE, sides=8, name="toprail")
    for x in (X0 + .3, X1 - .3):
        b.box(P(x - .65, yt - .8, z - .65), P(x + .65, yt + .62, z + .65), BLK, sym=True, name="corner")
    for x in (-2.15, 1.6, 14.4, 17.15):
        b.box(P(x - .45, 15.5, HB + .2), P(x + .45, 15.8, HB + .75), ZINC, sym=True, name="eye")
        for e in (-.32, .32):
            b.box(P(x + e - .13, 15.5, HB + .5), P(x + e + .13, 16.3, HB + .76), ZINC, sym=True, name="eye")
    # front wall: three pressed fields
    b.box(P(X0 + .1, 7.5, -HB + .5), P(X0 + .45, Y1, HB - .5), PLAIN, face_mats={"east": INSIDE}, name="front")
    for h0, h1 in ((-7.6, -3.4), (-2.95, 2.95), (3.4, 7.6)):
        pressed(b, X0 + .1, -1, 9.0, 15.4, h0, h1, FRONT)


def tail(b, on, brake):
    # tailgate, hinged at the sill, latched at the top corners
    b.box(P(X1 - .55, 8.5, -7.7), P(X1 - .1, Y1 - .1, 7.7), PLAIN, face_mats={"west": INSIDE}, name="gate")
    pressed(b, X1 - .1, 1, 9.2, 15.6, -7.2, 7.2, GATE)
    b.tube(P(X1 - .3, Y1 + .25, -7.6), P(X1 - .3, Y1 + .25, 7.6), .48, CAGE, sides=8, name="gaterail")
    for h in (-5.6, 0, 5.6):
        b.cyl(P(X1 + .1, 8.35, h), "z", .42, 1.7, ZINC, sides=8, name="hinge")
        b.box(P(X1 - .1, 8.4, h - .5), P(X1 + .16, 9.5, h + .5), ZINC, name="hingeleaf")
    b.box(P(X1 - .2, 14.0, 7.1), P(X1 + .4, 15.4, 8.9), ZINC, sym=True, name="latch")
    b.beam(P(X1 + .55, 14.7, 8.6), P(X1 + .75, 14.7, 6.4), .5, .5, BLK, sym=True, name="latchbar")
    # rear beam with lamps, number plate, reflectors
    b.box(P(X1 - .9, 5.3, -HB - .2), P(X1 + .3, 7.7, HB + .2), SUB, name="rearbeam")
    lamps(b, on, brake, X1 + .3, 6.5, 6.4)
    plate(b, X1 + .3, 6.5, 0)
    b.box(P(X1 - .1, 3.6, 6.7), P(X1 + .2, 5.4, 8.7), BLK, sym=True, name="reflexplate")
    reflector(b, X1 + .2, 4.5, 7.7, .8)
    for s in (-1, 1):
        b.box(P(X1 - .2, 4.2, s * 3.2 - .3), P(X1 + .2, 5.4, s * 3.2 + .3), SUB, name="stephanger")
    b.box(P(X1 - .6, 3.7, -3.7), P(X1 + .5, 4.3, 3.7), SUB, name="step")


def fender(b):
    """Round guard over the wheel: top with a stripe, rolled black lip, stays to the box."""
    cx, cy, n = AX, 7.15, 9
    an = [math.radians(8 + 164 * k / (n - 1)) for k in range(n)]
    V = [P(cx - r * math.cos(a), cy + r * math.sin(a), h) for r, h in ((6.0, HB - .1), (6.0, 12.9), (5.45, 13.45)) for a in an]

    def gfx(c):
        h = np.abs(c.P[:, 2] - 8)
        return np.where(h > 12.86, 6, np.where((h > 11.4) & (h < 12.3), 2, 0))
    K.skin(b, V, K.grid(3, n), painted("fender", wear=0, density=6, graphics=gfx), out=lambda c: (c[0] - cx, c[1] - cy, 3.0 if c[2] > 20.95 else 0), back=BLK,
           sym=True, name="fender", th=.24, ew=.2, crease=22)
    mudflap(b, 14.05, 3.4, 8.4, HB + .7, 13.1)
    for x in (1.9, 14.1):
        b.box(P(x - .3, 8.1, HB), P(x + .3, 8.6, 12.4), ZINC, sym=True, name="stay")
    for x in (-2.6, 17.4):
        b.box(P(x - 1.1, 7.65, HB + .18), P(x + 1.1, 8.35, HB + .36), AMBER, sym=True, name="marker", density=8)


def drawbar(b):
    b.beam(P(-4.0, 6.9, 6.4), P(-15.2, 6.8, .9), 1.1, 1.5, SUB, sym=True, name="drawbar", ext=.3)
    b.box(P(-10.4, 6.3, -3.2), P(-8.9, 7.5, 3.2), SUB, name="crossbar")
    b.box(P(-15.9, 7.45, -1.5), P(-12.4, 7.75, 1.5), SUB, name="gusset")
    coupler(b, PX, -13.8)
    jockey(b, -9.65, 0)
    b.box(P(X0 - .5, 6.0, -7.0), P(X0 + .5, 7.6, 7.0), SUB, name="headbeam")
    b.box(P(1.7, 5.3, -7.1), P(3.1, 6.7, 7.1), ZINC, name="axletube")
    b.box(P(1.2, 5.0, 5.2), P(3.6, 6.9, 6.8), SUB, sym=True, name="axleplate")


def cargo(g):
    """Crates, sacks, a barrel and a rolled tarp under an orange-edged net."""
    f = Y0 + .1
    pine, dark, pale = (172, 130, 80), (146, 104, 62), (190, 164, 118)
    crate(g, -4.3, 4.3, f, 16.6, -7.5, .9, mark="42", tone=pine)
    crate(g, -3.2, 2.6, 16.62, 21.6, -6.2, -.4, tone=dark, ry=7)
    sack(g, P(-.3, f + 1.6, 4.5), 7.2, 3.2, 5.2)
    sack(g, P(-.5, f + 4.6, 4.3), 6.8, 3.1, 5.0, color=pale, ry=8)
    sack(g, P(-.1, f + 7.5, 4.6), 6.6, 3.0, 4.8, ry=-6)
    barrel(g, 8.6, f, 18.4, -3.9, 3.6)
    crate(g, 5.4, 12.6, f, 14.6, 1.0, 7.6, tone=(160, 120, 74))
    sack(g, P(9.0, 16.0, 4.2), 6.8, 2.8, 5.0, color=pale, ry=-10)
    for y, d in ((1.6, .2), (4.7, -.2)):
        sack(g, P(16.2 + d, f + y, -4.0), 5.6, 3.2, 6.6, color=pale if d < 0 else (176, 148, 102))
        sack(g, P(16.2 - d, f + y, 4.0), 5.6, 3.2, 6.6, color=pale if d > 0 else (176, 148, 102))
    roll(g, 16.4, 16.4, -7.4, 7.4, 2.2)
    items = [(-4.3, 4.3, -7.5, .9, 16.6), (-3.2, 2.6, -6.2, -.4, 21.6), (-3.8, 3.2, 1.9, 7.2, 17.3), (5.6, 11.6, -7, -1, 18.4), (5.6, 12.4, 1.7, 6.7, 17.4), (15.2, 17.6, -7.2, 7.2, 18.5)]
    net(g, np.linspace(X0 + .1, X1 - .1, 10), np.linspace(-HB - .35, HB + .35, 8), 16.95, items)


def build():
    v = Vehicle("trailer")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(X1, 6.5, 0))
    brake = b.group("BrakeOn", P(X1, 6.5, 0))
    load = b.group("Loaded", P(8, Y0, 0))
    box(b)
    tail(b, on, brake)
    fender(b)
    drawbar(b)
    cargo(load)
    axle(v, "RL", AX, WY, 7.7, WH, WR, WW, 3.0)
    finish(v, ["RL"])
    return v, dict(width=1024, density=5.0, dirt=0.5, dirt_height=12.0, isolate=("WheelRL", "WheelRR", "Loaded"))
