"""Mower with a hay cage: a deck of three knives as wide as three blocks, a blower behind it that fills the wire cage over the axle.

Axle x = 8, coupler at 8 - 16 * 2.7. `lower` lets the deck down, `reel` turns the pulleys of the knives."""
import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BODY, DARK, IRON, P, RIM, SUB, bx, close, hoses, paint, shaft, tail_lamps, tongue, wheels
from ._trailer import wood

PX = 8 - 16 * 2.7
R, H = 7.2, 13.0
DX, DROP = -8.0, 2.6                               # middle of the deck, how far it goes down
X0, X1, W, Y0, Y1 = 0.6, 30.0, 16.4, 12.0, 33.0    # cage


def wire(c):
    """Welded mesh: only the wires are there."""
    i = {"up": (0, 2), "down": (0, 2), "east": (2, 1), "west": (2, 1)}.get(c.face, (0, 1))
    return ((c.P[:, i[0]] / 2.6) % 1 < .13) | ((c.P[:, i[1]] / 2.6) % 1 < .13)


WIRE = M.Mat("wire", (150, 153, 156), alpha=wire, grain=.05, edge=0, dirt=.7, density=6)
HAY = M.Mat("hay", (186, 172, 98), grain=.20, mottle=.16, edge=.10, dirt=.1,
            pattern=lambda c: .74 + .5 * M.vnoise(c.P * [.35, 1.4, .35], .7, 8))


def deck_gfx(c):
    x, h = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    return np.where((h > 19.0) & (h < 21.0), 2, 0) if abs(c.n[1]) > .5 else np.zeros(len(x), int)


def build():
    v = Vehicle("mower")
    b = v.group("Body", (8, 0, 8))
    on, brake, load = b.group("LightsOn", P(31, 14, 0)), b.group("BrakeOn", P(31, 14, 0)), b.group("Loaded", P(15, 13, 0))
    tongue(b, PX, -18.0, stand=PX + 11)
    for s in (-1, 1):
        b.beam(P(-20.0, 7.2, s * .8), P(0.0, 10.4, s * 9.0), 1.6, 1.8, BODY, name="strut", ext=.6)
        bx(b, -1.0, X1, 9.6, 11.6, s * 9 - 1, s * 9 + 1, BODY, name="rail")
    bx(b, 6.6, 9.4, 6.0, 9.8, -10.6, 10.6, IRON, name="axle")
    # floor, posts and wire walls of the cage
    bx(b, X0, X1, 11.6, Y0, -W, W, wood("floor", (150, 116, 74), 2.7), name="floor", face_mats={"down": DARK})
    for x in (X0 + .5, (X0 + X1) / 2, X1 - .5):
        bx(b, x - .5, x + .5, 11.4, Y1, W - .5, W + .5, SUB, sym=True, name="post")
    for y in (Y1, 22.4):
        for s in (-1, 1):
            b.beam(P(X0, y, s * W), P(X1, y, s * W), .8, .8, SUB, name="rail")
        for x in (X0 + .5, X1 - .5):
            b.beam(P(x, y, -W), P(x, y, W), .8, .8, SUB, name="rail")
    kw = dict(skip=("up", "down"), name="wire")
    for s in (-1, 1):
        for p in bx(b, X0 + 1, X1 - 1, Y0, Y1 - .4, s * W - .06, s * W + .06, WIRE, skip=("up", "down", "east", "west"), name="wire"):
            p.occ = [((0, 0, 0), (.01, .01, .01))]
    for x in (X0 + .5, X1 - .5):
        for p in bx(b, x - .06, x + .06, Y0, Y1 - .4, -W + .5, W - .5, WIRE, skip=("up", "down", "north", "south"), name="wire"):
            p.occ = [((0, 0, 0), (.01, .01, .01))]
    bx(b, X1 - .1, X1 + .4, 13.0, 16.4, -9.0, 9.0, BODY, name="gateplate")
    # hay: a heap that bulges over the rim
    rows = [(-W + .7, 26), (-9, 33.4), (0, 35.0), (9, 33.0), (W - .7, 26)]
    cols = [(X0 + 1.2, -5.5), (X0 + 7, 0), (15.4, .8), (X1 - 7, .2), (X1 - 1.2, -6)]
    V = [P(x, y + d, h) for h, y in rows for x, d in cols]
    K.skin(load, V, K.grid(5, 5), HAY, out=(0, 1, 0), back=False, name="hay", rim=False, crease=40, flat=False)
    bx(load, X0 + 1.2, X1 - 1.2, Y0, 26.0, -W + .7, W - .7, HAY, name="haybody", skip=("up", "down"))
    # blower: from the deck up through a bent chute over the front of the cage
    b.cyl(P(-1.0, 13.0, 0), "z", 4.4, 5.0, BODY, sides=16, name="blower")
    b.cyl(P(-1.0, 13.0, 0), "z", 1.4, 5.8, IRON, sides=8, name="blowerhub")
    b.beam(P(-3.8, 15.0, 0), P(-4.4, 34.0, 0), 4.2, 3.4, BODY, up=(1, 0, 0), name="chute")
    b.beam(P(-4.6, 33.8, 0), P(-1.4, 38.2, 0), 4.2, 3.4, BODY, up=(1, 0, 0), name="chute", ext=.7)
    b.beam(P(-1.6, 38.4, 0), P(5.6, 37.6, 0), 4.2, 3.0, BODY, name="chute", ext=.4)
    b.beam(P(5.4, 38.4, 0), P(9.0, 36.2, 0), 4.4, .4, RIM, name="chuteflap")
    for s in (-1, 1):
        b.beam(P(X0 + .4, Y1, s * 5.0), P(-3.8, 32.6, s * 1.6), .7, .7, SUB, name="chutestay")
    shaft(b, PX + .8, -12.6, y=10.6)
    hoses(b, PX, -8.0, 13.4, -1.8)
    # the deck: folded sheet on two skids, three belt pulleys, discharge to the blower
    g = b.group("Tool", P(DX, 8, 0))
    y = 7.4
    g.box(P(DX - 7.6, y - .5, -23.4), P(DX + 6.4, y, 23.4), paint("deck", graphics=deck_gfx, density=5), name="deck", face_mats={"down": DARK})
    for x0, x1 in ((DX - 8.0, DX - 7.4), (DX + 6.2, DX + 6.8)):
        bx(g, x0, x1, y - 3.6, y + .2, -23.8, 23.8, BODY, name="apron")
    for s in (-1, 1):
        bx(g, DX - 8.0, DX + 6.8, y - 3.6, y + .3, s * 23.6 - .3, s * 23.6 + .3, BODY, name="apronend")
        g.beam(P(DX - 9.0, y - 3.0, s * 23.6), P(DX + 7.0, y - 4.0, s * 23.6), 1.2, .5, M.STEEL, name="skid")
        g.beam(P(DX + 5.0, y + .4, s * 8.6), P(1.0, 10.8, s * 9.0), 1.0, 1.0, IRON, name="deckarm")
    for k in range(16):
        h = (k - 7.5) * 3.0
        bx(g, DX - 8.3, DX - 8.0, y - 5.0, y - 1.2, h - 1.35, h + 1.35, M.RUBBER, name="curtain")
    bx(g, DX - 3.0, DX + 3.0, y, y + 4.4, -3.0, 3.0, IRON, name="deckgear")
    r = []
    for t, h in (("A", -15.0), ("B", 15.0)):
        p = P(DX, y + 1.1, h)
        q = g.group("Pulley" + t, p)
        q.cyl(p, "y", 3.0, 1.0, RIM, sides=16, name="pulley")
        q.box(p - [2.6, -.4, .4], p + [2.6, .8, .4], IRON, name="pulleybar")
        q.box(p - [.4, -.4, 2.6], p + [.4, .8, 2.6], IRON, name="pulleybar")
        q.cyl(p + [0, .8, 0], "y", .8, .8, M.STEEL, sides=8, name="pulleynut")
        r.append(q.name)
        for e in (-1, 1):
            g.beam(P(DX + e * 2.6, y + 1.1, h), P(DX + e * 2.2, y + 1.1, np.sign(h) * 2.8), .5, .8, M.RUBBER, name="belt")
    bx(b, X1 + .2, X1 + .7, 11.0, 15.0, 11.4, 14.4, SUB, sym=True, name="lampplate")
    tail_lamps(b, on, brake, X1 + 1.2, 13.8, 12.9)
    names = wheels(v, 8.0, R, H, 4.0, 4.2, n=12, kind="farm")
    v.anim("lower", 11, {0: {"Tool": dict(off=(0, 0, 0))}, 10: {"Tool": dict(off=(0, -DROP, 0))}})
    v.anim("reel", 36, {0: {q: dict(rot=(0, 0, 0)) for q in r}, 35: {q: dict(rot=(0, 360, 0)) for q in r}})
    close(v, names, loaded=True)
    return v, dict(width=1024, density=4.0, dirt=.55, dirt_height=11.0, isolate=tuple(names) + tuple(r) + ("Loaded",))
