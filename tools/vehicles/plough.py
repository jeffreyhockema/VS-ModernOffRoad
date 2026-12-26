"""Plough: six shares one behind the other on a slanted beam, carried by two wheels beside the strip it turns (three blocks wide).

Axle x = 8, coupler at 8 - 16 * 2.2. The frame `Tool` goes down with the animation `lower` until the shares are in the ground."""
import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BODY, IRON, P, RIM, SUB, TOOL, bx, close, hoses, paint, tail_lamps, tongue, wheels

PX = 8 - 16 * 2.2
R, H = 6.4, 19.0                                   # wheels: radius, track / 2 of the entity json
UP = 5.2                                           # so far above the ground the points hang when it is raised
N = 6
SHINE = M.STEEL.but(name="share", color=(206, 208, 210), grain=.04, mottle=.05, wear=0, edge=.1, dirt=1.0, reflect="weak",
                    pattern=lambda c: .9 + .2 * M.vnoise(c.P * [.25, 1, .6], .7, 5))


def share(g, x, h):
    """Leg, share point, and the curved mouldboard that throws the furrow to the right (-z)."""
    y = UP - 3.0                                   # drawn raised: point at UP - 3 above the wheel line
    g.beam(P(x + 2.4, 13.6, h), P(x + .8, y + 1.0, h + .3), .9, 1.8, IRON, up=(1, 0, 0), name="leg")
    g.beam(P(x - 3.0, y, h + 1.6), P(x + 3.4, y + .5, h - 1.6), 2.0, .5, TOOL, name="point")
    rows, cols = 5, 4
    V = []
    for i in range(rows):
        t = i / (rows - 1)
        for j in range(cols):
            u = j / (cols - 1)
            V.append(P(x - 2.8 + 7.4 * u + 1.2 * t * t, y + .4 + 6.0 * t * (1 - .18 * u), h + 1.7 - 4.2 * u - 2.6 * t * t * (.35 + .65 * u)))
    K.skin(g, V, K.grid(rows, cols), SHINE, out=(-1, .2, -1), back=IRON, name="mould", th=.3, ew=.25, crease=30, flat=False)
    g.beam(P(x + 1.2, y + .7, h + 2.0), P(x + 6.6, y + .7, h + 2.0), .4, 1.4, IRON, name="landside")


def build():
    v = Vehicle("plough")
    b = v.group("Body", (8, 0, 8))
    on, brake = b.group("LightsOn", P(24, 16, 0)), b.group("BrakeOn", P(24, 16, 0))
    tongue(b, PX, -9.0, stand=PX + 11)
    # fixed frame: from the tongue a cross beam to the wheel legs
    b.beam(P(-10.0, 7.2, 0), P(-2.0, 11.6, 0), 2.2, 2.0, BODY, name="neck", ext=.6)
    bx(b, -3.4, -.6, 10.6, 13.2, -20.6, 20.6, BODY, name="crossbeam")
    for s in (-1, 1):
        b.beam(P(-10.0, 7.4, s * .8), P(-2.4, 11.8, s * 13), 1.2, 1.4, BODY, name="strut", ext=.3)
        b.beam(P(-2.0, 11.6, s * 21.2), P(8.0, R, s * 21.2), 1.4, 2.0, BODY, name="wheelleg", ext=.8)
        b.cyl(P(8.0, R, s * 20.8), "z", .8, 2.4, M.STEEL, sides=8, name="stub")
        b.beam(P(-2.0, 11.8, s * 18.6), P(-2.0, 11.8, s * 21.8), 2.6, 2.4, SUB, name="legclamp")
    b.beam(P(-6.0, 9.6, 0), P(-2.6, 19.6, 0), 1.4, 1.4, BODY, up=(1, 0, 0), name="mast", ext=.3)
    b.beam(P(-2.6, 19.4, 0), P(-1.2, 12.8, 0), 1.2, 1.4, BODY, up=(1, 0, 0), name="maststay", ext=.3)
    bx(b, -3.8, -1.2, 18.6, 20.4, -1.4, 1.4, SUB, name="masthead")
    b.tube(P(-1.4, 19.4, 1.6), P(2.4, 15.4, 1.6), .7, M.CHROME, sides=8, name="ram")
    hoses(b, PX, -4.6, 15.0, -1.4)
    # what goes down: the slanted beam with its six shares and coulters
    g = b.group("Tool", P(0, 14, 0))
    a, e = P(1.0, 14.6, 20.6), P(20.0, 14.6, -20.6)
    g.beam(a, e, 2.4, 2.4, BODY, name="mainbeam", ext=1.6)
    bx(g, -3.6, 3.0, 13.6, 15.6, 4.0, 6.0, BODY, name="arm")
    bx(g, -3.6, 10.6, 13.6, 15.6, -6.0, -4.0, BODY, name="arm")
    for s in (5.0, -5.0):
        bx(g, -4.4, .4, 13.2, 16.0, s - 1.5, s + 1.5, SUB, name="armclamp")
    for k in range(N):
        t = (k + .5) / N
        q = a + (e - a) * t
        share(g, q[0], q[2] - 8)
        bx(g, q[0] - 1.6, q[0] + 1.6, 13.0, 16.2, q[2] - 8 - .9, q[2] - 8 + .9, SUB, name="legclamp")
    g.beam(P(-1.8, 15.6, 0), P(-1.8, 19.8, 0), 1.0, 1.0, SUB, up=(1, 0, 0), name="ramlug")
    bx(b, -2.6, -1.4, 13.0, 19.6, 15.0, 16.2, SUB, sym=True, name="lamppost")
    tail_lamps(b, on, brake, -.9, 18.8, 15.6)
    names = wheels(v, 8.0, R, H, 3.4, 3.7, kind="rib")
    # raised at 0; at the end the points are 4 px in the ground and the mouldboards half covered
    v.anim("lower", 11, {0: {"Tool": dict(off=(0, 0, 0))}, 10: {"Tool": dict(off=(0, -(UP - 3.0) - 4.2, 0))}})
    close(v, names)
    return v, dict(width=1024, density=4.0, dirt=.7, dirt_height=12.0, isolate=tuple(names) + ("Tool",))
