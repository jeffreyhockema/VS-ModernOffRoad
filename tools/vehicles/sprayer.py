"""Water tank with a spray boom: a long round tank on two wheels, behind it a boom of two wings that fold down over three blocks.

Axle x = 8, coupler at 8 - 16 * 2.0. `lower` unfolds the wings."""
import math

import numpy as np

from vkit import mats as M
from vkit.shape import Vehicle

from ._farm import BODY, IRON, P, RIM, SUB, bx, close, hoses, paint, shaft, tail_lamps, tongue, wheels

PX = 8 - 16 * 2.0
R, H = 8.0, 13.0
TY, TR, X0, X1 = 20.4, 9.2, -7.0, 23.0
BX, BY, BH = 31.0, 12.6, 6.6
FOLD = 80


def tank_gfx(c):
    x, y, h = c.P[:, 0], c.P[:, 1], c.P[:, 2] - 8
    g = np.zeros(len(x), int)
    g[np.abs(y - TY) < 3.0] = 2
    if abs(c.n[2]) > .8:
        o = 1 if c.n[2] > 0 else -1
        m = M.text_mask("FALX 42")
        g[M.stamp(m, (8 - o * m.shape[1] * .5 / 2, TY + 2.5 * .5, 0), (o, 0, 0), (0, -1, 0), .5)(c)] = 6
    return g


def build():
    v = Vehicle("sprayer")
    b = v.group("Body", (8, 0, 8))
    on, brake = b.group("LightsOn", P(28, 12, 0)), b.group("BrakeOn", P(28, 12, 0))
    tongue(b, PX, -8.0, stand=PX + 10.5)
    for s in (-1, 1):
        b.beam(P(-9.6, 7.2, s * .8), P(-3.0, 9.4, s * 5.6), 1.4, 1.6, BODY, name="strut", ext=.5)
        bx(b, -4.0, 30.0, 8.6, 10.6, s * 5.6 - .9, s * 5.6 + .9, BODY, name="rail")
    bx(b, 6.6, 9.4, 6.6, 9.4, -10.6, 10.6, IRON, name="axle")
    # tank with dished ends, straps, dome, sight glass
    tank = paint("tank", graphics=tank_gfx, asym=True, density=5, seamless=True)
    b.cyl(P((X0 + X1) / 2, TY, 0), "x", TR, X1 - X0, tank, cap=BODY, sides=20, name="tank")
    for x, d in ((X0, -1), (X1, 1)):
        b.cyl(P(x + d * .6, TY, 0), "x", TR * .86, 1.4, BODY, sides=20, name="dish")
        b.cyl(P(x + d * 1.3, TY, 0), "x", TR * .60, 1.2, BODY, sides=16, name="dish")
    for x in (-3.0, 19.0):
        b.ring(P(x, TY, 0), "x", TR + .35, .4, 1.4, SUB, sides=20, name="strap")
        bx(b, x - 1.4, x + 1.4, 10.2, 13.4, -7.4, 7.4, SUB, name="saddle")
    b.cyl(P(8, TY + TR + .6, 0), "y", 3.4, 2.4, BODY, sides=16, name="dome")
    b.cyl(P(8, TY + TR + 2.0, 0), "y", 3.8, .7, SUB, sides=16, name="domelid")
    b.beam(P(6.0, TY + TR + 2.7, 0), P(10.0, TY + TR + 2.7, 0), .5, .5, M.STEEL, name="lidgrip")
    b.tube(P(X0 - 2.4, 13.6, 4.0), P(X0 - 2.4, 27.0, 4.0), .45, M.Mat("sightglass", (150, 200, 224), edge=.1, dirt=.1, pattern=lambda c: np.where(c.P[:, 1] < 22, 1.0, 1.35)), sides=8, name="sightglass")
    for y in (13.6, 27.0):
        bx(b, X0 - 2.9, X0 - .6, y - .5, y + .5, 3.5, 4.5, M.BRASS, name="sightcock")
    # pump on the shaft, suction hose rolled up on its hook, pipe back to the boom
    shaft(b, PX + .8, -5.4, y=9.6)
    bx(b, -5.6, -1.4, 7.8, 11.6, -2.6, 2.6, IRON, name="pump")
    HOSE = M.RUBBER.but(name="suction", color=(38, 92, 60), dirt=.5)
    b.ring(P(12.0, 16.0, -TR - 1.6), "z", 4.6, 1.2, 1.4, HOSE, sides=16, name="hosecoil")
    b.ring(P(12.0, 16.0, -TR - .5), "z", 4.2, 1.2, 1.2, HOSE, sides=16, name="hosecoil")
    bx(b, 11.4, 12.6, 18.4, 19.4, -TR - 2.6, -TR + .4, M.STEEL, name="hosehook")
    b.path([P(-2.0, 11.0, 2.2), P(3.0, 11.6, 3.4), P(24.0, 11.6, 3.4), P(BX - .6, 11.8, 1.0)], .8, M.RUBBER, name="pressurehose")
    hoses(b, PX, -4.0, 10.6, -1.8)
    # middle of the boom on a mast
    for s in (-1, 1):
        b.beam(P(29.4, 9.6, s * 5.6), P(29.4, 19.0, s * 5.6), 1.2, 1.2, BODY, up=(1, 0, 0), name="mast")
    bx(b, 28.8, 30.0, 18.4, 19.6, -6.2, 6.2, BODY, name="mastbar")
    noz = paint("nozzle", "accent", dirt=.3)

    def pipe(g, h0, h1, hs):
        g.tube(P(BX, BY, h0), P(BX, BY, h1), .5, M.STEEL, sides=8, name="boompipe")
        for h in hs:
            bx(g, BX - .4, BX + .4, BY - 1.5, BY - .3, h - .4, h + .4, M.BRASS, name="nozzleneck")
            g.cyl(P(BX, BY - 1.9, h), "y", .55, .8, noz, sides=8, name="nozzle")
    pipe(b, -BH, BH, (-4.5, 0, 4.5))
    bx(b, 29.6, 31.4, 14.0, 15.4, -BH, BH, SUB, name="boommid")
    g = b.group("BoomL", P(BX, 14.0, BH))
    b.cyl(P(BX, 14.0, BH), "x", 1.0, 2.4, M.STEEL, sides=8, sym=True, name="hinge")
    g.beam(P(BX, 14.7, BH), P(BX, 14.7, 24.0), 1.2, 1.2, BODY, name="wing")
    g.beam(P(BX, 17.4, BH + .6), P(BX, 15.0, 22.0), .8, .8, BODY, name="wingstay")
    for h in (9.0, 14.0, 19.0):
        g.beam(P(BX, BY, h), P(BX, 14.6, h), .5, .5, SUB, up=(1, 0, 0), name="hanger")
    pipe(g, BH + .4, 24.0, (9.0, 13.5, 18.0, 22.5))
    bx(g, BX - .8, BX + .8, 13.8, 15.8, 23.6, 24.6, paint("wingtip", "accent"), name="wingtip")
    b.mirror(g, lambda n: n.replace("BoomL", "BoomR") if "BoomL" in n else n + "R")
    # shells over the wheels
    for s in (-1, 1):
        prev = None
        for k in range(6):
            a = math.radians(25 + 26 * k)
            p = P(8 + 9.2 * math.cos(a), R + 9.2 * math.sin(a), s * (H + .6))
            if prev is not None:
                b.beam(prev, p, 4.6, .4, BODY, name="wheelguard", ext=.3)
            prev = p
    bx(b, 28.4, 29.0, 7.6, 10.2, -9.4, 9.4, SUB, name="lampbar")
    tail_lamps(b, on, brake, 29.6, 9.8, 8.4)
    names = wheels(v, 8.0, R, H, 4.2, 4.6, n=12, kind="farm")
    v.anim("lower", 11, {0: {"BoomL": dict(rot=(-FOLD, 0, 0)), "BoomR": dict(rot=(FOLD, 0, 0))}, 10: {"BoomL": dict(rot=(0, 0, 0)), "BoomR": dict(rot=(0, 0, 0))}})
    close(v, names)
    return v, dict(width=1024, density=4.0, dirt=.55, dirt_height=11.0, isolate=tuple(names) + ("BoomL", "BoomR"))
