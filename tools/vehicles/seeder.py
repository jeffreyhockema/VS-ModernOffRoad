"""Seed drill: a long open seed box between two high wheels, under it a row of discs with their seed tubes.

Axle x = 8, coupler at 8 - 16 * 2.0. `lower` presses the discs down, `reel` rolls them."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BODY, DARK, IRON, P, RIM, SUB, bx, close, disc_cut, hoses, paint, tail_lamps, tongue, wheels
from ._trailer import wood

PX = 8 - 16 * 2.0
R, H = 9.6, 27.0
DX, DR, DY = 16.0, 3.4, 5.4                        # discs: x, radius, height of their axle while raised
DROP = 3.0
STEEL = M.STEEL.but(name="discsteel", color=(176, 176, 176), dirt=1.0, reflect="weak")
GRAIN = M.Mat("seed", (206, 172, 98), grain=.16, mottle=.12, edge=0, dirt=.1, pattern=lambda c: .82 + .4 * M.vnoise(c.P, .45, 3))
HOSE = M.RUBBER.but(name="seedtube", color=(44, 44, 46), pattern=lambda c: np.where((c.P[:, 1] / .8) % 1 < .3, .7, 1.05), dirt=.7)



def lettering_front(c):
    y = c.P[:, 1]
    g = np.where((y > 18.6) & (y < 22.4), 2, 0)
    if c.n[0] < -.5:
        m = M.text_mask("FALX 42")
        g[M.stamp(m, (0, 20.5 + 2.5 * .42, 8 - m.shape[1] * .42 / 2), (0, 0, 1), (0, -1, 0), .42)(c)] = 6
    return g


def build():
    v = Vehicle("seeder")
    b = v.group("Body", (8, 0, 8))
    on, brake, load = b.group("LightsOn", P(16, 20, 0)), b.group("BrakeOn", P(16, 20, 0)), b.group("Loaded", P(8, 20, 0))
    tongue(b, PX, -8.0, stand=PX + 11)
    for s in (-1, 1):
        b.beam(P(-10.0, 7.2, s * .8), P(4.0, 10.6, s * 15.0), 1.3, 1.6, BODY, name="strut", ext=.4)
    b.beam(P(-10.0, 7.2, 0), P(4.0, 10.8, 0), 2.0, 1.8, BODY, name="neck", ext=.4)
    bx(b, 6.6, 9.4, 8.4, 11.4, -24.2, 24.2, BODY, name="axlebeam")
    b.cyl(P(8, R, 24.6), "z", 1.0, 2.6, M.STEEL, sides=8, sym=True, name="stub")
    # the box: front and rear wall lean outwards, open on top, ends with a rolled lip
    w = 23.4
    V = [P(x, y, h) for h in (w, -w) for x, y in ((3.0, 11.6), (.6, 25.0), (15.4, 25.0), (13.0, 11.6))]
    face = paint("boxface", graphics=lettering_front, asym=True, density=5)
    K.skin(b, V, [(0, 1, 5, 4)], face, out=(-1, 0, 0), back=DARK, along=(0, 0, 1), name="boxfront", th=.5)
    K.skin(b, V, [(2, 3, 7, 6)], paint("boxback"), out=(1, 0, 0), back=DARK, along=(0, 0, 1), name="boxback", th=.5)
    for s, q in ((1, (0, 1, 2, 3)), (-1, (4, 5, 6, 7))):
        K.skin(b, V, [q], BODY, out=(0, 0, s), back=DARK, name="boxend", th=.5)
    bx(b, 3.0, 13.0, 11.2, 11.8, -w, w, DARK, name="boxfloor")
    for x in (.5, 15.5):
        b.tube(P(x, 25.1, -w - .3), P(x, 25.1, w + .3), .55, M.CHROME, sides=8, name="lip")
    for s in (-1, 1):
        b.beam(P(.5, 25.1, s * w), P(15.5, 25.1, s * w), .9, .9, SUB, name="endlip")
    for h in (-11.7, 0, 11.7):
        bx(b, 3.2, 12.8, 12.0, 23.6, h - .25, h + .25, DARK, name="divider")
    K.skin(load, [P(1.6, 21.6, w - .6), P(1.6, 21.6, 1 - w), P(8, 23.6, 1 - w), P(8, 23.6, w - .6), P(14.4, 21.6, 1 - w), P(14.4, 21.6, w - .6)], [(0, 1, 2, 3), (3, 2, 4, 5)], GRAIN,
           out=(0, 1, 0), back=False, along=(0, 0, 1), name="seed", rim=False)
    # foot board behind, rail
    bx(b, 18.6, 22.4, 11.6, 12.3, -20, 20, wood("board", (150, 116, 74), 1.9, axis=0, along=2), name="footboard")
    for h in (-16, 0, 16):
        b.beam(P(9.0, 9.4, h), P(20.4, 11.4, h), .9, .9, SUB, name="boardstay")
    b.path([P(14.6, 13.0, 19.0), P(17.6, 13.0, 19.0), P(17.6, 29.0, 19.0), P(17.6, 29.0, 0)], .7, SUB, round_=True, sym=True, name="rail")
    hoses(b, PX, 2.0, 11.6, -2.4)
    # chain case of the feed shaft beside the left wheel
    b.beam(P(8, R, 24.2), P(8.0, 14.6, 24.2), .7, 3.0, IRON, up=(1, 0, 0), name="chaincase", ext=1.0)
    b.tube(P(8, 12.6, -w), P(8, 12.6, w), .5, M.STEEL, sides=8, name="feedshaft")
    # discs on a bar that goes down
    g = b.group("Tool", P(DX, 10, 0))
    bx(g, 12.0, 13.6, 8.2, 9.8, -23.0, 23.0, BODY, name="discbar")
    n = 12
    hs = [(k - (n - 1) / 2) * 3.95 for k in range(n)]
    for h in hs:
        g.beam(P(13.0, 9.0, h + .6), P(DX, DY, h + .6), .5, 1.2, IRON, name="discarm", ext=.4)
        g.path([P(8.0, 12.0 + DROP, h - .5), P(9.6, 9.8, h - .5), P(14.0, 6.4, h - .5), P(DX - .6, 3.2, h - .3)], .95, HOSE, name="seedtube")
    r = g.group("Reel", P(DX, DY, 0))
    for h in hs:
        disc_cut(r, P(DX, DY, h), DR, -1, -.14, .14, STEEL.but(name="disc", pattern=lambda q: np.where((np.arctan2(q.P[:, 1] - DY, q.P[:, 0] - DX) * 4 / math.pi) % 2 < .35, .72, 1.03)), density=6)
        r.cyl(P(DX, DY, h), "z", .8, 1.0, M.DARKMETAL, sides=8, name="dischub")
    for x, a in ((22.4, .2), ):
        tail_lamps(b, on, brake, x + .3, 12.0 + 1.4, 17.6)
        bx(b, x - .4, x + .1, 11.4, 14.4, 16.4, 18.8, SUB, sym=True, name="lampplate")
    names = wheels(v, 8.0, R, H, 3.0, 6.6, n=14, kind="farm")
    v.anim("lower", 11, {0: {"Tool": dict(off=(0, 0, 0))}, 10: {"Tool": dict(off=(0, -DROP, 0))}})
    v.spin("reel", ["Reel"])
    close(v, names, loaded=True)
    return v, dict(width=1024, density=4.0, dirt=.55, dirt_height=11.0, isolate=tuple(names) + ("Reel", "Loaded"))
