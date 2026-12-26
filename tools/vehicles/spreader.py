"""Fertiliser spreader: a round hopper on a light frame, two discs behind it that throw the grains over three blocks.

Axle x = 8, coupler at 8 - 16 * 1.9. `lower` opens the slide over the discs, `reel` spins them (against each other)."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BODY, DARK, IRON, P, SUB, bx, close, hoses, paint, shaft, tail_lamps, tongue, wheels

PX = 8 - 16 * 1.9
R, H = 7.2, 13.0
CX = 6.0
DX, DY, DH = 21.0, 9.4, 5.6
HEAP = M.Mat("fertiliser", (222, 216, 200), grain=.16, mottle=.10, edge=0, dirt=.1, pattern=lambda c: .84 + .34 * M.vnoise(c.P, .5, 3))


def band(c):
    y = c.P[:, 1]
    g = np.where((y > 23.4) & (y < 26.6), 2, 0)
    a = np.arctan2(c.P[:, 2] - 8, c.P[:, 0] - CX)
    return np.where((y > 22.5) & (y < 23.0), 3, g) + 0 * a.astype(int)


def build():
    v = Vehicle("spreader")
    b = v.group("Body", (8, 0, 8))
    on, brake, load = b.group("LightsOn", P(24, 14, 0)), b.group("BrakeOn", P(24, 14, 0)), b.group("Loaded", P(CX, 26, 0))
    tongue(b, PX, -6.0, stand=PX + 9.5)
    for s in (-1, 1):
        b.beam(P(-8.0, 7.0, s * .8), P(-1.0, 8.2, s * 8.0), 1.4, 1.6, BODY, name="strut", ext=.5)
        bx(b, -2.0, 25.0, 7.4, 9.2, s * 8 - .9, s * 8 + .9, BODY, name="rail")
    bx(b, 6.6, 9.4, 5.8, 8.6, -10.4, 10.4, IRON, name="axle")
    bx(b, -2.0, -.4, 7.4, 9.2, -8, 8, BODY, name="crossbar")
    bx(b, 23.6, 25.2, 7.2, 9.2, -8.9, 8.9, BODY, name="crossbar")
    # hopper: twelve-sided funnel with a rolled rim on four legs
    n = 12
    an = [2 * math.pi * (k + .5) / n for k in range(n)]
    lv = ((11.4, 4.4), (19.6, 12.6), (29.0, 14.4))
    V = [P(CX + r * math.cos(a), y, r * math.sin(a)) for y, r in lv for a in an]
    F = [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for j in range(2) for k in range(n)]
    K.skin(b, V, F, paint("hopper", graphics=band, density=5), out=lambda c: (c[0] - CX, -.4, c[2] - 8), back=paint("hopperin", wear=.25), name="hopper", th=.35, crease=24, flat=False)
    q = V[2 * n:]
    for k in range(n):
        b.tube(q[k], q[(k + 1) % n], .55, SUB, sides=8, name="rim", ext=.2)
    for sx, sz in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        b.beam(P(CX + sx * 6.4, 9.0, sz * 7.8), P(CX + sx * 8.4, 20.0, sz * 9.4), 1.0, 1.0, SUB, up=(1, 0, 0), name="leg", ext=.4)
    ring = [(26.4, 13.6)]
    W = [P(CX + r * math.cos(a), y, r * math.sin(a)) for y, r in ring for a in an] + [P(CX + .6, 31.4, .4)]
    K.skin(load, W, [(k, (k + 1) % n, n) for k in range(n)], HEAP, out=(0, 1, 0), back=False, name="heap", rim=False, flat=False)
    # trough to the discs, gearbox under it, slide that opens
    b.beam(P(CX + 1.0, 11.4, 0), P(DX - 1.0, 12.0, 0), 9.0, 2.2, BODY, name="trough")
    bx(b, DX - 5.0, DX + 3.4, 5.8, 8.0, -7.6, 7.6, IRON, name="gearbox")
    shaft(b, PX + .8, DX - 5.0, y=7.0)
    g = b.group("Tool", P(DX, 13, 0))
    bx(g, DX - 6.4, DX + 1.6, 13.2, 13.7, -4.6, 4.6, M.STEEL, name="slide")
    g.beam(P(DX - 5.0, 13.6, 5.2), P(DX - 7.0, 17.4, 5.2), .5, .6, paint("lever", "accent"), up=(1, 0, 0), name="slidelever")
    for s, t in ((1, "L"), (-1, "R")):
        r = b.group("Disc" + t, P(DX, DY, s * DH))
        r.cyl(P(DX, DY, s * DH), "y", 4.6, .4, M.STEEL, sides=16, name="spindisc")
        r.cyl(P(DX, DY + .5, s * DH), "y", 1.2, 1.0, M.DARKMETAL, sides=8, name="spinhub")
        for a in (0, 90):
            r.box(P(DX - 4.4, DY + .2, s * DH - .2), P(DX + 4.4, DY + 1.3, s * DH + .2), paint("vane", "accent"), rot_=(0, a, 0), name="vane")
        b.tube(P(DX, 7.8, s * DH), P(DX, DY, s * DH), .55, M.STEEL, sides=8, name="spindle")
    # splash guard behind, lamps
    b.beam(P(25.4, 10.6, -14.5), P(25.4, 10.6, 14.5), .4, 4.4, BODY, name="guard")
    for s in (-1, 1):
        b.beam(P(25.4, 10.6, s * 14.4), P(18.6, 10.6, s * 15.6), .4, 4.4, BODY, name="guardside")
        # shells over the wheels
        prev = None
        for k in range(6):
            a = math.radians(25 + 26 * k)
            p = P(8 + 8.4 * math.cos(a), R + 8.4 * math.sin(a), s * H)
            if prev is not None:
                b.beam(prev, p, 5.0, .4, BODY, name="wheelguard", ext=.3)
            prev = p
        b.beam(P(8, 10, s * 9), P(8, R + 8.0, s * 11.2), 1.0, .6, SUB, up=(1, 0, 0), name="guardstay")
    hoses(b, PX, -3.0, 10.0, -1.8)
    tail_lamps(b, on, brake, 25.8, 11.6, 12.6)
    names = wheels(v, 8.0, R, H, 4.0, 4.2, n=12, kind="farm")
    v.anim("lower", 11, {0: {"Tool": dict(off=(0, 0, 0))}, 10: {"Tool": dict(off=(-4.0, 0, 0))}})
    v.anim("reel", 36, {0: {"DiscL": dict(rot=(0, 0, 0)), "DiscR": dict(rot=(0, 0, 0))}, 35: {"DiscL": dict(rot=(0, 360, 0)), "DiscR": dict(rot=(0, -360, 0))}})
    close(v, names, loaded=True)
    return v, dict(width=1024, density=4.0, dirt=.55, dirt_height=11.0, isolate=tuple(names) + ("DiscL", "DiscR", "Loaded"))
