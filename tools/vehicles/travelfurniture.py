"""Furniture of the travel trailer as block shapes: 1960s camper, honey maple and cream laminate, brushed aluminium, teal upholstery.

    python tools/vehicles/travelfurniture.py [names]      writes shapes/block/travel/*.json and textures/block/travel/*.png

Every piece fills one cell (0..16 px). In here its front looks to -X and its back is flush at x = 16, points are P(x, y, h) with h
from the middle to the piece's left (+Z); _blockbake.emit() turns that to front = north (-Z). Counter tops end at y = 14."""
import math
import os
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    __package__ = "vehicles"
    import vehicles  # noqa: F401
from vkit import mats as M  # noqa: E402
from vkit.shape import Vehicle  # noqa: E402

from ._blockbake import emit  # noqa: E402

W = 8.0                 # half width of the cabinets: runs of them close without a gap


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


def same(parts):
    """The parts share the first one's texture: slabs of a drum, bars of a grate."""
    for p in parts[1:]:
        p.src = parts[0]
    return parts


def drum(b, c, r, length, mat, **kw):
    """Upright turned part, look the same all round."""
    cap = kw.pop("cap", None) or mat
    if cap.pattern is None or cap is mat:
        own = cap.pattern

        def turned(q):
            d = np.hypot(q.P[:, 0] - c[0], q.P[:, 2] - c[2])
            m = np.where(d > r - .34, 1 + mat.edge, 1.0) * np.where((d < r - .34) & (d > r - .64), .92, 1.0)
            return m if own is None or abs(q.n[1]) > .5 else own(q)
        cap = cap.but(name=cap.name + "cap", pattern=turned, edge=0)
    return same(b.cyl(c, "y", r, length, mat, cap=cap, **kw))


# ---------------------------------------------------------------- pattern helpers

def rrect(c, inset, r):
    """Signed distance to a rounded rectangle lying `inset` px inside the face (negative inside)."""
    a = np.abs(c.st - np.array(c.size) / 2) - (np.array(c.size) / 2 - inset - r)
    return np.hypot(*np.maximum(a, 0).T) + np.minimum(a.max(1), 0) - r


def seg(q, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.hypot(*(q - a - t[:, None] * (b - a)).T)


def paint(c, *layers):
    """Colour overlay for a pattern: (mask, colour) pairs on a transparent ground."""
    o = np.full((len(c.P), 3), np.nan)
    for mask, col in layers:
        o[mask] = col
    return o


def _grain(c, along):
    q = c.P.copy()
    q[:, along] *= .09
    rings = np.abs((M.vnoise(q, 1.7, 9) * 5 + M.vnoise(q, .9, 3) * .8) % 1 - .5) * 2
    return 1 + .17 * (M.vnoise(q, .42, 4) - .5) + .16 * (rings - .5) + .12 * (M.vnoise(c.P * .5, 2.6, 6) - .5)


HONEY = (222, 172, 112)


def maple(name="maple", along=1, color=HONEY, groove=None, r=1.1, **kw):
    """Honey maple plywood; groove: distance of a routed line from the edge of the panel."""
    def f(c):
        m = _grain(c, along)
        if groove is not None and min(c.size) > 2 * groove + 1:
            d = rrect(c, groove, r)
            m = np.where(np.abs(d) < .15, m * .60, np.where(np.abs(d + .28) < .14, m * 1.13 + .02, m))
        return m
    return M.Mat(name, color, pattern=f, **dict(dict(grain=.022, mottle=.05, edge=.13, dirt=.3), **kw))


SIDE = maple("mapleside", density=2.7)
BACK = M.Mat("mapleback", (206, 158, 101), pattern=lambda c: .5 + .5 * _grain(c, 1), grain=.02, edge=.06, dirt=.3, density=1.0)
FRAME = maple("mapleframe", color=(206, 154, 95), density=2)
TOPBAND = maple("mapleh", 2)
STILE = maple("stile", 1)
DOOR = maple("mapledoor", 1, groove=.95)
DRAWER = maple("mapledrawer", 2, groove=.72, r=.8)
SHADOW = M.Mat("shadow", (44, 34, 27), grain=.05, edge=0, density=1)
KICK = M.Mat("kick", (38, 36, 36), grain=.05, edge=.05, density=2)

TEAL, CREAM, GOLD = (47, 111, 115), (238, 229, 206), (212, 164, 74)


STAMPS = [[[ch == "x" for ch in row] for row in t.split()] for t in (
    ".xx.... xxx.... xx..... xxx.... .xxxxxx ..xxxx.", ".x... xx... x.... xx... .xxxx", "..x.. .xx.. xx... .xx.. ..xx.")]
STREWN = [(5, 6, 0, 0), (38, 2, 0, 1), (22, 22, 1, 2), (50, 27, 0, 3), (4, 38, 1, 1), (33, 43, 0, 2), (53, 52, 1, 0), (16, 54, 2, 0), (20, 6, 2, 1), (40, 26, 2, 3), (17, 40, 2, 2),
          (52, 12, 1, 3), (2, 24, 2, 0), (43, 57, 2, 1)]
INKS = [(92, 152, 153), (216, 172, 92), (186, 178, 158)]


def _boomerang(c):
    """Sixties laminate, drawn on a 64 x 64 grid over the 16 px of a cell: runs on from cell to cell."""
    im = np.full((64, 64, 3), np.nan)
    for x, y, k, turn in STREWN:
        t = np.rot90(np.array(STAMPS[k]), turn)
        i, j = np.nonzero(t)
        im[(y + i) % 64, (x + j) % 64] = INKS[k]
    g = np.floor(c.P * 4 + 1e-6).astype(int) % 64
    return np.ones(len(g)), im[g[:, 2], g[:, 0]] if abs(c.n[1]) > .5 else np.full((len(g), 3), np.nan)


LAMINATE = M.Mat("laminate", CREAM, pattern=_boomerang, grain=.012, mottle=.02, edge=.05, dirt=.2, density=4.0)
CREAMLAM = M.Mat("creamlam", CREAM, grain=.012, mottle=.02, edge=.07, dirt=.2)
ALU = M.Mat("aluedge", (193, 196, 200), pattern=M.brushed(2, .05), grain=.025, edge=.16, dirt=.3, reflect="weak")
CHROME = M.Mat("chromes", (211, 215, 222), pattern=lambda c: 1.05 - (.24 * np.exp(-((c.st[:, 1] / max(c.size[1], .1) - .62) / .16) ** 2) if abs(c.n[1]) < .5 else 0 * c.st[:, 1]),
               grain=.02, edge=.18, dirt=.1, reflect="medium")
CHROMEP = M.Mat("chromeplain", (206, 210, 217), grain=.02, edge=.2, dirt=.1, reflect="medium")
STAIN = M.Mat("stainless", (176, 180, 186), pattern=M.brushed(2, .07), grain=.02, edge=.12, dirt=.2, reflect="weak")


def _ribbed(c):
    """Grooved aluminium edging round the tops."""
    m = M.brushed(2, .04)(c)
    if abs(c.n[1]) < .8:
        m = m * np.where(np.abs((c.P[:, 1] * 2.6) % 1 - .5) < .22, .80, 1.05)
    return m


EDGING = ALU.but(name="edging", pattern=_ribbed)


def enamel(name, color, **kw):
    return M.Mat(name, color, grain=.010, mottle=.02, edge=.13, dirt=.3, **kw)


CREAMEN = enamel("creamenamel", (240, 232, 212))
TEALEN = enamel("tealenamel", (56, 128, 131))
BLACKEN = enamel("blackenamel", (36, 37, 41))
BAKELITE = M.Mat("bakelite", (34, 33, 35), grain=.04, edge=.25)


def word(text, y, h, px):
    """f(ctx) -> bool: lettering on a front (looking to -x), centred on (y, h)."""
    m = M.text_mask(text)
    return M.stamp(m, (0, y + 2.5 * px, 8 + h - m.shape[1] * px / 2), (0, 0, 1), (0, -1, 0), px)


# ---------------------------------------------------------------- cabinet parts

FLAT = ("east", "north", "south", "up", "down")                 # only the front shows


def carcass(b, y0=1.5, y1=13.2, front=FRAME, side=SIDE, x=1.6):
    b.box(P(3.0, 0, -W + .3), P(15.9, y0 + .1, W - .3), KICK, name="kick", skip=("east", "up", "down"))
    b.box(P(x, y0, -W), P(16, y1, W), side, face_mats={"west": front, "east": BACK, "down": BACK, "up": SHADOW.but(name="lid", density=.6)}, name="carcass")


def top(b, mat=LAMINATE, y=14.0):
    """Counter top with a rounded, grooved aluminium nosing and a low upstand at the wall."""
    b.box(P(.85, y - .8, -W), P(15.4, y, W), mat, face_mats={"down": SHADOW, "north": ALU, "south": ALU}, name="top", skip=("west", "east"))
    nosing(b, y)
    upstand(b, y)


def nosing(b, y):
    same(b.tube(P(.85, y - .5, -W), P(.85, y - .5, W), .5, EDGING, sides=8, name="nosing"))


def upstand(b, y, mat=CREAMLAM):
    b.box(P(15.3, y - .8, -W), P(16, y + 1.1, W), mat, face_mats={"east": BACK, "up": ALU}, name="upstand", skip=("down",))
    b.box(P(15.15, y + .95, -W), P(16, y + 1.3, W), ALU, name="upstandcap", skip=("down",))


def door(b, x, y0, y1, h0, h1, mat=DOOR, th=.62, name="door"):
    """Overlaid door with a dark gap round it, on a carcass front at x."""
    b.box(P(x - .06, y0 - .16, h0 - .16), P(x + .05, y1 + .16, h1 + .16), SHADOW, name="gap", skip=FLAT)
    return b.box(P(x - th, y0, h0), P(x, y1, h1), mat, name=name, skip=("east",), face_mats={f: FRAME for f in ("north", "south", "up", "down")} if mat in (DOOR, DRAWER) else {})


def pull(b, x, p, q, r=.27, out=.62):
    """Bar handle from p to q (y, h), standing `out` px off the front at x."""
    (y0, h0), (y1, h1) = p, q
    same(b.tube(P(x - out, y0, h0), P(x - out, y1, h1), r, CHROMEP, sides=8, name="pull"))
    d = np.array([y1 - y0, h1 - h0]) / math.hypot(y1 - y0, h1 - h0) * .35
    for y, h in ((y0 + d[0], h0 + d[1]), (y1 - d[0], h1 - d[1])):
        b.box(P(x - out, y - .22, h - .22), P(x, y + .22, h + .22), CHROMEP, name="pullfoot", skip=("east", "west"))


def catch(b, x, y, h):
    """Push button latch."""
    b.box(P(x - .16, y - .62, h - .5), P(x, y + .62, h + .5), CHROMEP, name="catch", skip=("east",))
    b.cyl(P(x - .28, y, h), "x", .30, .3, BAKELITE, sides=8, name="button")


def hinge(b, x, y, h):
    b.box(P(x - .14, y - .55, h - .42), P(x + .3, y + .55, h + .42), CHROMEP, name="hinge", skip=("east",))
    b.tube(P(x - .2, y - .6, h), P(x - .2, y + .6, h), .16, CHROMEP, sides=4, name="hingepin")


# ---------------------------------------------------------------- the cabinets

def drawers():
    v = Vehicle("drawers")
    b = v.group("body", P(8, 0))
    carcass(b)
    top(b)
    for y0, y1 in ((1.9, 5.5), (6.0, 9.2), (9.7, 12.75)):
        door(b, 1.6, y0, y1, -7.3, 7.3, DRAWER, name="drawer")
        y = (y0 + y1) / 2
        b.box(P(.80, y - .55, -2.2), P(1.0, y + .75, 2.2), CHROMEP, name="cupplate", skip=("east",))
        b.box(P(.2, y + .2, -1.9), P(.85, y + .65, 1.9), CHROME, name="cup", skip=("east",))
        b.box(P(.2, y - .35, -1.9), P(.42, y + .25, 1.9), CHROME, name="cuplip")
        for h in (-1.9, 1.72):
            b.box(P(.3, y - .3, h), P(.85, y + .25, h + .18), CHROME, name="cupend", skip=("east",))
    return [("drawers", v, None, (0, 0, 0))]


def counter():
    v = Vehicle("counter")
    b = v.group("body", P(8, 0))
    carcass(b, y1=9.5)
    b.box(P(1.6, 9.4, -W), P(2.4, 13.3, W), FRAME, name="rail", skip=("east", "down"))              # open box round the bowl
    for s in (-1, 1):
        h0, h1 = sorted((s * W, s * (W - .8)))
        b.box(P(2.3, 9.4, h0), P(16, 13.3, h1), SIDE, name="cheek", skip=("east", "down", "west", "south" if s < 0 else "north"))
    b.box(P(15.4, 9.4, -W), P(16, 13.3, W), BACK, name="backtop", skip=("west", "down"))
    x0, x1, hh, y = 3.4, 12.0, 5.4, 14.0                                                            # the bowl
    for lo, hi in ((P(.85, 13.2, -W), P(x0, y, W)), (P(x1, 13.2, -W), P(15.4, y, W)), (P(x0, 13.2, -W), P(x1, y, -hh)), (P(x0, 13.2, hh), P(x1, y, W))):
        b.box(lo, hi, LAMINATE, face_mats={"down": SHADOW, "north": ALU, "south": ALU, "east": STAIN, "west": STAIN}, name="top")
    nosing(b, y)
    upstand(b, y)
    bowl = STAIN.but(name="bowl", edge=.05, density=2.4)
    b.box(P(x0 - .2, 10.2, -hh - .2), P(x1 + .2, 10.5, hh + .2), bowl, name="bowlfloor", skip=("down", "north", "south", "east", "west"))
    for lo, hi, f in ((P(x0 - .2, 10.4, -hh), P(x0, y, hh), "east"), (P(x1, 10.4, -hh), P(x1 + .2, y, hh), "west"),
                      (P(x0, 10.4, -hh - .2), P(x1, y, -hh), "south"), (P(x0, 10.4, hh), P(x1, y, hh + .2), "north")):
        b.box(lo, hi, bowl, name="bowlwall", skip=[g for g in ("north", "south", "east", "west", "up", "down") if g != f])
    r = .55
    for lo, hi in ((P(x0 - r, y - .05, -hh - r), P(x0, y + .22, hh + r)), (P(x1, y - .05, -hh - r), P(x1 + r, y + .22, hh + r)),
                   (P(x0, y - .05, -hh - r), P(x1, y + .22, -hh)), (P(x0, y - .05, hh), P(x1, y + .22, hh + r))):
        b.box(lo, hi, CHROMEP, name="rim", skip=("down",))
    drain = CHROMEP.but(name="drain", pattern=lambda c: np.where(np.hypot(c.P[:, 0] - 7.7, c.P[:, 2] - 8) < .55, .35, 1.0))
    drum(b, P(7.7, 10.52, 0), .95, .16, CHROMEP, cap=drain, sides=8, name="drain")
    # mixer tap: two cross knobs and a swivelling spout
    b.box(P(12.9, y - .02, -2.3), P(14.5, y + .45, 2.3), CHROMEP, name="tapbase", skip=("down",))
    drum(b, P(13.7, y + .9, 0), .55, 1.2, CHROMEP, sides=8, name="tappost")
    b.beam(P(13.9, y + 1.75, 0), P(8.5, y + 1.95, 0), .62, .55, CHROME, name="spout")
    b.box(P(8.25, y + .95, -.36), P(8.95, y + 2.2, .36), CHROMEP, name="nozzle")
    for h, col in ((-1.65, (178, 42, 36)), (1.65, (44, 92, 168))):
        drum(b, P(13.7, y + .65, h), .28, .5, CHROMEP, sides=4, name="tapstem", caps=False)
        b.box(P(13.0, y + .85, h - .19), P(14.4, y + 1.2, h + .19), CHROMEP, name="cross")
        b.box(P(13.51, y + .86, h - .7), P(13.89, y + 1.19, h + .7), CHROMEP, name="cross")
        b.box(P(13.5, y + 1.15, h - .2), P(13.9, y + 1.3, h + .2), enamel("dot", col), name="dot", skip=("down",))
    for s in (-1, 1):
        h0, h1 = sorted((s * .12, s * 7.3))
        door(b, 1.6, 1.9, 12.7, h0, h1)
        catch(b, .98, 10.9, s * 1.5)
        for q in (3.4, 11.2):
            hinge(b, 1.15, q, s * 7.42)
    return [("counter", v, None, (0, 0, 0))]


def _louvre(c):
    return np.where((c.P[:, 1] / .62) % 1 < .38, .30, 1.08)


GRILLE = STAIN.but(name="grille", pattern=_louvre)


def badge(b, x0, x1, y, h, mat, ink, m=2):
    """Name plate: one font pixel is one texel, m texels of margin."""
    f, w, t = word("FALX", y, h, .2), (15 + 2 * m) / 10, (5 + 2 * min(m, 1)) / 10
    b.box(P(x0, y - t, h - w), P(x1, y + t, h + w), mat.but(edge=0, name="badge", pattern=lambda c: (np.ones(len(c.P)), paint(c, (f(c), ink)))), name="badge", skip=("east",), density=5.0)


def icebox():
    v = Vehicle("icebox")
    b = v.group("body", P(8, 0))
    carcass(b)
    top(b)
    b.box(P(1.42, 1.62, -7.0), P(1.65, 2.75, 7.0), GRILLE, name="grille", skip=("east",))
    y0, y1, h = 3.15, 12.75, 7.25
    b.box(P(1.35, y0 - .2, -h - .2), P(1.65, y1 + .2, h + .2), CHROMEP.but(name="doorframe", edge=.1), name="doorframe", skip=("east",))
    b.box(P(1.0, y0, -h), P(1.45, y1, h), BLACKEN.but(name="gasket"), name="gasket", skip=("east", "west"))

    def face(c):
        """Pressed door: a raised field with rounded corners."""
        d, t = rrect(c, 1.0, 1.3), c.st[:, 1] / c.size[1]
        return 1 + .22 * (np.abs(d) < .15) * np.where(t < .5, 1, -1.6) + .05 * (1 - t)
    for k, (x, e) in enumerate(((1.0, 0.0), (.72, .38), (.52, .95))):                               # stepped edge: reads as a rounded, padded door
        b.box(P(x, y0 + e, -h + e), P(1.36, y1 - e, h - e), TEALEN.but(name=f"doorskin{k}", pattern=face if k == 2 else None, density=None if k == 2 else 2.4), name="door", skip=("east",))
    # name plate, strap hinges on one side, the big lever latch on the other
    badge(b, .32, .50, 10.6, 0, CHROMEP, (26, 52, 56), 3)
    b.box(P(.40, 9.75, -2.3), P(.55, 11.45, 2.3), CHROMEP, name="badgeback", skip=("east",))
    for q in (4.9, 10.9):
        b.box(P(.36, q - .55, -7.1), P(.95, q + .55, -4.6), CHROMEP, name="strap", skip=("east",))
        b.tube(P(.62, q - .85, -7.25), P(.62, q + .85, -7.25), .42, CHROMEP, sides=8, name="barrel")
    b.box(P(.3, 6.2, 4.9), P(.75, 9.4, 7.0), CHROMEP, name="latchplate", skip=("east",))
    b.box(P(-.02, 8.0, 5.3), P(.4, 9.1, 7.5), CHROMEP, name="latchhead")
    b.box(P(-.25, 5.0, 5.5), P(.15, 8.9, 6.35), CHROME, name="lever")
    b.box(P(1.0, 7.9, 7.2), P(1.6, 9.2, 7.85), CHROMEP, name="striker", skip=("east",))
    return [("icebox", v, None, (0, 0, 0))]


def _slat(c):
    m = _grain(c, 2)
    return m * (1.10 - .45 * M.smooth(c.st[:, 1] / c.size[1], .45, 1.0)) if c.face == "west" else m


def pantry():
    v = Vehicle("pantry")
    b = v.group("body", P(8, 0))
    b.box(P(1.6, 0, -W), P(16, 16, W), SIDE, face_mats={"west": FRAME, "east": BACK, "down": BACK, "up": BACK}, name="carcass")
    b.box(P(1.3, 0, -W), P(1.65, .5, W), EDGING, name="band", skip=("east", "down"))
    b.box(P(1.3, 15.5, -W), P(1.65, 16, W), EDGING, name="band", skip=("east", "up"))
    slat = maple("slat", 2).but(pattern=_slat, edge=.10)
    first = None
    y0, y1, t, x0 = .8, 15.2, 1.05, .98
    for s in (-1, 1):
        h0, h1 = sorted((s * .1, s * 7.45))
        b.box(P(1.5, y0 - .14, h0 - .14), P(1.65, y1 + .14, h1 + .14), SHADOW, name="gap", skip=FLAT)
        for lo, hi, m in ((P(x0, y0, h0), P(1.6, y1, h0 + t), STILE), (P(x0, y0, h1 - t), P(1.6, y1, h1), STILE),
                          (P(x0 + .02, y0, h0 + t), P(1.6, y0 + t, h1 - t), TOPBAND), (P(x0 + .02, y1 - t, h0 + t), P(1.6, y1, h1 - t), TOPBAND),
                          (P(x0 + .02, 7.5, h0 + t), P(1.6, 8.5, h1 - t), TOPBAND)):
            b.box(lo, hi, m, name="frame", skip=("east",))
        L = (7.5 - y0 - t) / 5
        for a in (y0 + t, 8.5):
            for k in range(5):
                y = a + (k + .5) * L
                p = b.box(P(1.12, y - .58, h0 + t - .05), P(1.32, y + .62, h1 - t + .05), slat, rot_=(0, 0, 24), name="slat", skip=("east", "north", "south", "down"))[0]
                if first is None:
                    first = p
                else:
                    p.src = first
        catch(b, x0, 8.0, s * .62)
    return [("pantry", v, None, (0, 0, 0))]


def _star(cy, ch, R):
    """Atomic starburst with long and short rays."""
    def f(c):
        y, h = c.P[:, 1] - cy, c.P[:, 2] - 8 - ch
        r, a = np.hypot(y, h), np.arctan2(y, h)
        k = np.round(a / (math.pi / 8))
        off = np.abs(a - k * math.pi / 8) * r
        L = np.where(k % 4 == 0, R * 1.35, np.where(k % 2 == 0, R * .85, R * .6))
        ray = (off < .24 * (1.25 - r / L)) & (r < L)
        tip = (np.hypot(y - np.sin(k * math.pi / 8) * L, h - np.cos(k * math.pi / 8) * L) < .24) & (k % 2 != 0)
        return np.where(np.abs(rrect(c, .34, .5)) < .12, .84, 1.0), paint(c, (ray & (k % 2 == 0), TEAL), (ray & (k % 2 != 0), GOLD), (tip, GOLD), (r < .42, GOLD))
    return f


def cupboard():
    v = Vehicle("cupboard")
    b = v.group("body", P(8, 0))
    x = 6.9
    b.box(P(x, 5.3, -W), P(16, 16, W), SIDE, face_mats={"west": FRAME, "east": BACK, "up": BACK, "down": maple("bottom", 2, density=2.7)}, name="carcass")
    same(b.tube(P(x - .1, 5.5, -W), P(x - .1, 5.5, W), .5, EDGING, sides=8, name="nosing"))
    b.box(P(x - .4, 15.4, -W), P(x + .05, 16, W), ALU, name="cornice", skip=("east",))
    y0, y1, t = 6.35, 15.05, .8
    for s in (-1, 1):
        h0, h1 = sorted((s * .12, s * 7.4))
        b.box(P(x - .06, y0 - .16, h0 - .16), P(x + .05, y1 + .16, h1 + .16), SHADOW, name="gap", skip=FLAT)
        for lo, hi, mt in ((P(x - .7, y0, h0), P(x, y1, h0 + t), STILE), (P(x - .7, y0, h1 - t), P(x, y1, h1), STILE),
                           (P(x - .69, y0, h0 + t), P(x, y0 + t, h1 - t), TOPBAND), (P(x - .69, y1 - t, h0 + t), P(x, y1, h1 - t), TOPBAND)):
            b.box(lo, hi, mt, name="frame", skip=("east",))
        b.box(P(x - .42, y0 + t, h0 + t), P(x - .1, y1 - t, h1 - t), CREAMLAM.but(name="panel", pattern=_star(10.7, (h0 + h1) / 2, 2.05), density=5.0), name="panel", skip=FLAT)
        catch(b, x - .7, 7.1, s * .62)
    return [("cupboard", v, None, (0, 0, 0))]


# ---------------------------------------------------------------- stove

def _window(c):
    """Oven window, dark: a rack behind the glass and a glint."""
    y, h = c.P[:, 1], c.P[:, 2] - 8
    o = np.full((len(y), 3), (30.0, 28, 30))
    o[(y < 6.0) & (np.abs((h / .9) % 1 - .5) < .1) & (y > 5.6)] = (62, 60, 62)
    o[np.abs(y - 6.0) < .13] = (78, 76, 78)
    g = h * .55 + y
    o[(np.abs(g - 7.4) < .26) | (np.abs(g - 6.6) < .12)] += (62, 70, 78)
    return o


def _fire(c):
    y, h = c.P[:, 1] - 4.5, c.P[:, 2] - 8
    q = np.stack([h, 0 * h, 0 * h], 1)
    t = y / (.8 + M.vnoise(q, 1.1, 3) * 1.6 + M.vnoise(q, .5, 8) * .8)                              # 0 at the embers, 1 at the tips of the flames
    stops = np.array([0, .35, .8, 1.1, 2.2])
    cols = np.array([(255, 238, 160), (255, 192, 70), (246, 120, 26), (184, 62, 20), (112, 38, 18)], float)
    o = np.stack([np.interp(t, stops, cols[:, k]) for k in range(3)], 1)
    o[np.abs(c.P[:, 1] - 6.0) < .13] = (84, 32, 16)
    return o


GRATE = 14.4                            # where a pot stands
KNOBS = (-6.15, -3.85, 3.85, 6.15)


def _dials(c):
    """Tick marks round the knobs on the brushed panel."""
    o = np.full((len(c.P), 3), np.nan)
    for h in KNOBS:
        y, z = c.P[:, 1] - 12.0, c.P[:, 2] - 8 - h
        r, a = np.hypot(y, z), np.arctan2(y, z)
        o[(np.abs(r - .96) < .13) & ((a / (2 * math.pi) * 12) % 1 < .5)] = (66, 66, 70)
    return M.brushed(2, .06)(c), o


def _stove(lit):
    v = Vehicle("stove")
    b = v.group("body", P(8, 0))
    carcass(b, front=CREAMEN.but(name="stovefront", density=1.5), side=CREAMEN.but(name="stoveside", density=2), y1=12.7)
    # hob: rim, black well, two burners under a flat grate
    b.box(P(1.9, 12.6, -7.1), P(14.4, 13.0, 7.1), BLACKEN.but(name="well", density=2.5), name="well", skip=("down", "north", "south", "east", "west"))
    for lo, hi in ((P(.85, 12.6, -W), P(2.0, 14, W)), (P(14.3, 12.6, -W), P(15.4, 14, W)), (P(2.0, 12.6, -W), P(14.3, 14, -7.0)), (P(2.0, 12.6, 7.0), P(14.3, 14, W))):
        b.box(lo, hi, STAIN, name="rim", skip=("down",))
    nosing(b, 14)
    upstand(b, 14, CREAMEN)
    b.box(P(15.2, 12.6, -W), P(16, 13.3, W), CREAMEN, face_mats={"east": BACK}, name="backstrip", skip=("down", "up", "west"))
    iron = M.Mat("iron", (52, 53, 58), grain=.06, edge=.20, dirt=.1)
    same([b.box(P(2.3, 13.75, h - .28), P(14.0, GRATE, h + .28), iron, name="grate")[0] for h in (-1.3, -6.5, -3.9, 1.3, 3.9, 6.5)])
    same([b.box(P(x - .28, 13.7, -6.7), P(x + .28, GRATE - .02, 6.7), iron, name="gratebar")[0] for x in (8.15, 2.6, 13.7)])
    for h in (-6.4, 6.4):
        for x in (2.6, 13.7):
            b.box(P(x - .3, 12.95, h - .3), P(x + .3, 13.8, h + .3), iron, name="gratefoot", skip=("up", "down"))

    def plate(c):
        q = np.hypot(c.P[:, 0] - c.part.c[0], c.P[:, 2] - c.part.c[2])
        if lit:
            return np.ones(len(q)), paint(c, (q > .7, (255, 196, 84)), (q > 1.25, (240, 112, 28)))
        return np.where(np.abs(q - 1.0) < .2, .6, 1.05)
    burner = BAKELITE.but(name="burner", pattern=plate, **(dict(glow=200, ao=0, dirt=0) if lit else {}))
    flame = M.Mat("flame", (255, 170, 60), glow=255, ao=0, dirt=0, edge=0, pattern=lambda c: np.where((c.P[:, 1] < 13.65)[:, None], (255, 228, 146), (250, 136, 38)).astype(float))
    for h in (-3.6, 3.6):
        drum(b, P(8.15, 13.1, h), 2.3, .34, CHROMEP, sides=12, name="drip")
        drum(b, P(8.15, 13.35, h), 1.75, .5, burner, sides=12, name="burner")
        if lit:
            b.radial(P(8.15, 13.4, h), "y", 12, lambda g, h=h: g.box(P(8.15 - 2.2, 13.25, h - .20), P(8.15 - 1.8, 14.1, h + .20), flame, name="flame", skip=("down",)))
    # control panel
    b.box(P(1.0, 10.95, -W), P(1.65, 13.0, W), STAIN.but(name="panel", pattern=_dials), name="panel", skip=("east",))
    for h in KNOBS:
        b.cyl(P(.55, 12.0, h), "x", .70, .95, BAKELITE, sides=8, name="knob")
        b.box(P(-.10, 11.4, h - .15), P(.2, 12.6, h + .15), CREAMLAM, name="pointer", skip=("east",))
    badge(b, .74, 1.05, 12.0, 0, TEALEN, (250, 244, 228), 2)
    b.box(P(.85, 11.15, -2.1), P(1.05, 12.85, 2.1), CHROMEP, name="badgeback", skip=("east",))
    # oven door with its window
    y0, y1, h = 3.1, 10.55, 7.3
    b.box(P(1.5, y0 - .2, -h - .2), P(1.65, y1 + .2, h + .2), SHADOW, name="gap", skip=FLAT)
    b.box(P(1.05, y0, -h), P(1.6, y1, h), CREAMEN.but(name="doorrim", density=2), name="door", skip=("east",))
    b.box(P(.85, y0 + .4, -h + .4), P(1.1, y1 - .4, h - .4), CREAMEN.but(name="doorfield"), name="door", skip=("east",))
    wy0, wy1, wh = 4.4, 7.9, 4.7
    for lo, hi in ((P(.62, wy0 - .4, -wh - .4), P(.9, wy0, wh + .4)), (P(.62, wy1, -wh - .4), P(.9, wy1 + .4, wh + .4)), (P(.62, wy0, -wh - .4), P(.9, wy1, -wh)), (P(.62, wy0, wh), P(.9, wy1, wh + .4))):
        b.box(lo, hi, CHROMEP, name="windowframe", skip=("east",))
    glass = M.Mat("ovenglass", (40, 38, 40), pattern=_window, grain=0, mottle=0, edge=0, ao=.5, dirt=0)
    if lit:
        glass = M.Mat("ovenfire", (240, 120, 30), pattern=_fire, grain=0, mottle=0, edge=0, ao=0, dirt=0, glow=230)
    b.box(P(.76, wy0, -wh), P(.9, wy1, wh), glass, name="window", skip=FLAT)
    pull(b, .85, (9.35, -5.7), (9.35, 5.7), r=.32, out=.62)

    def weave(c):                                                                                   # tea towel over the handle
        y = c.P[:, 1]
        return 1 - .10 * (np.abs((c.P[:, 2] / 1.05) % 1 - .5) < .10), paint(c, ((np.abs(y - 6.2) < .22) | (np.abs(y - 6.9) < .13) | (np.abs(y - 5.55) < .13), TEAL))
    towel = M.Mat("towel", (240, 234, 218), pattern=weave, grain=.04, mottle=.05, edge=.06, dirt=.1)
    b.box(P(-.28, 5.1, 1.6), P(-.12, 9.72, 4.5), towel, name="towel")
    b.box(P(-.28, 9.70, 1.6), P(.66, 9.86, 4.5), towel, name="toweltop")
    b.box(P(.54, 6.4, 1.6), P(.66, 9.72, 4.5), towel, name="towelback", skip=("east",))
    b.box(P(1.35, 1.6, -7.2), P(1.65, 2.75, 7.2), GRILLE, name="grille", skip=("east",))
    return v


def stove():
    cold, hot = _stove(False), _stove(True)
    lit = ("window_", "burner", "flame")
    return [("stove", cold, None, (0, 0, 0)), ("stove-lit", [(cold, lambda n, c: not n.startswith(lit)), (hot, lambda n, c: n.startswith(lit))], None, (0, 0, 0))]


# ---------------------------------------------------------------- soft furnishings

def _cloth(c):
    w, v = (((c.P[:, k] + c.P[:, 2]) / .5) % 1 < .5 for k in (0, 1))
    return np.where(w ^ v, .965, 1.03)


VINYL = M.Mat("teal", TEAL, pattern=_cloth, grain=.03, mottle=.09, edge=.12, dirt=.1)
PIPING = M.Mat("piping", (240, 231, 208), grain=.02, edge=.05, dirt=.1)


def bench():
    v = Vehicle("bench")
    b = v.group("body", P(8, 0))
    b.box(P(3.2, 0, -W + .3), P(15.9, 1.1, W - .3), KICK, name="kick", skip=("east", "up", "down"))
    b.box(P(2.4, 1.0, -W), P(16, 5.0, W), SIDE, face_mats={"west": FRAME, "east": BACK, "down": BACK, "up": SHADOW}, name="base")
    b.box(P(1.9, 4.6, -W), P(2.6, 5.1, W), EDGING, name="edge", skip=("east",))
    door(b, 2.4, 1.45, 4.3, -7.1, 7.1, DRAWER, th=.5, name="flap")
    for h in (-3.6, 3.6):
        b.cyl(P(1.84, 2.9, h), "x", .52, .16, CHROMEP, sides=8, name="fingerring")
        b.cyl(P(1.80, 2.9, h), "x", .30, .16, BLACKEN, sides=8, name="fingerhole")

    def seat(c):                                                                                    # stitched channels running front to back
        return _cloth(c) * (1.10 - .34 * M.smooth(np.abs((c.P[:, 2] / 4) % 1 - .5) * 4, 1.45, 2.0))
    w = 7.9
    b.box(P(1.75, 5.1, -w + .35), P(14.3, 7.5, w - .35), VINYL, face_mats={"up": VINYL.but(name="under", density=1.5)}, name="seat", skip=("down", "east"))     # three stepped layers make a soft edge
    b.box(P(2.1, 5.45, -w), P(14.3, 7.15, w), VINYL, face_mats={"up": VINYL.but(name="under", density=1.5)}, name="seat", skip=("down", "east"))
    b.box(P(2.2, 7.3, -w + .5), P(12.6, 8.0, w - .5), VINYL.but(name="seattop", pattern=seat, edge=.05), name="seattop", skip=("down", "east"))
    for y in (5.35, 7.42):
        b.box(P(1.6, y - .17, -w + .25), P(1.95, y + .17, w - .25), PIPING, name="piping", skip=("east",))
        b.box(P(1.95, y - .17, w - .4), P(12.6, y + .17, w - .02), PIPING, name="piping", sym=True, skip=("east",))
    # back rest: four padded rolls between a teal welt and a cream head band, leaning back a little
    b.box(P(14.2, 5.0, -W + .02), P(16, 15.9, W - .02), SIDE, face_mats={"east": BACK, "up": EDGING, "west": VINYL.but(name="behind", density=2)}, name="backboard", skip=("down",))
    b.box(P(12.9, 7.6, -7.6), P(14.4, 14.6, 7.6), VINYL.but(name="behind", density=2), name="core", skip=("east", "down"))
    tilt = dict(rot_=(0, 0, -4), pivot=P(13.6, 8, 0))
    n0 = None
    for k in range(4):
        h = -7.9 + 3.95 * k
        ps = [b.box(P(12.35, 7.7, h + .06), P(14.6, 13.1, h + 3.89), VINYL, name="roll", skip=("east", "down"), **tilt)[0],
              b.box(P(11.95, 7.8, h + .55), P(13.0, 12.85, h + 3.4), VINYL, name="roll", skip=("east", "down"), **tilt)[0]]
        if n0 is None:
            n0 = ps
        else:
            for p, q in zip(ps, n0):
                p.src = q
    cream = M.Mat("creamvinyl", (236, 226, 202), pattern=_cloth, grain=.025, mottle=.05, edge=.10, dirt=.1)
    b.box(P(12.2, 13.35, -7.88), P(14.7, 15.2, 7.88), cream, face_mats={"up": cream.but(name="creamunder", density=2)}, name="headroll", skip=("east",), **tilt)
    b.box(P(12.5, 15.0, -7.6), P(14.7, 15.6, 7.6), cream, name="headroll", skip=("east", "down"), **tilt)
    b.box(P(12.05, 13.05, -7.9), P(14.6, 13.4, 7.9), VINYL.but(name="tealwelt", color=(36, 88, 92)), name="welt", skip=("east",), **tilt)
    return [("bench", v, None, (0, 0, 0))]


def table():
    v = Vehicle("table")
    b = v.group("body", P(8, 0))
    y, t, a, r = 13.0, 1.0, 7.75, 2.6
    fm = {"up": LAMINATE.but(edge=0), "down": maple("under", 2, density=1.6)}
    corners = []
    b.box(P(8 - a, y - t, -a + r), P(8 + a, y, a - r), EDGING, face_mats=fm, name="top", skip=("north", "south"))
    for s in (-1, 1):
        h0, h1 = sorted((s * a, s * (a - r)))
        b.box(P(8 - a + r, y - t, h0), P(8 + a - r, y, h1), EDGING, face_mats=fm, name="top", skip=("east", "west", "south" if s < 0 else "north"))
        for x in (8 - a + r, 8 + a - r):
            corners += drum(b, P(x, y - t / 2, s * (a - r)), r, t - .02, EDGING, cap=CREAMLAM.but(edge=0, pattern=lambda c: np.ones(len(c.P))), sides=12, name="corner")
    for p in same(corners):
        p.face_mats["west"] = fm["down"]                                                            # the lower end of the drum
    # stem: chrome tube with collars on a stepped foot
    soft = ALU.but(name="footalu", density=2.5)
    drum(b, P(8, 6.6, 0), .95, 10.6, CHROMEP.but(name="stem", density=2.5), sides=12, name="stem", caps=False)
    drum(b, P(8, 11.6, 0), 2.6, .8, soft, sides=12, name="flange")
    drum(b, P(8, 10.9, 0), 1.6, .8, CHROMEP, sides=8, name="collar")
    drum(b, P(8, 5.2, 0), 1.25, 1.0, BAKELITE, sides=8, name="clamp")
    b.beam(P(8, 5.2, 1.0), P(8, 5.6, 2.9), .5, .4, CHROMEP, name="clamplever")
    b.cyl(P(8, 5.65, 3.0), "z", .42, .8, BAKELITE, sides=8, name="clampknob")
    for rr, y0, y1 in ((4.4, 0, .55), (3.6, .5, 1.0), (1.9, .95, 1.6)):
        drum(b, P(8, (y0 + y1) / 2, 0), rr, y1 - y0, soft, sides=16 if rr > 2 else 12, name="foot")
    return [("table", v, None, (0, 0, 0))]


# ---------------------------------------------------------------- bed

def _quilt(c):
    """Patchwork of pinwheels in 8 px blocks, so that it runs on over the two halves of the bed."""
    a, b = (c.P[:, 0], c.P[:, 2]) if abs(c.n[1]) > .5 else (c.P[:, 0], c.P[:, 1] - 9) if abs(c.n[2]) > .5 else (c.P[:, 2], c.P[:, 1] - 9)
    i, j = np.floor(a / 4), np.floor(b / 4)
    u, w = a / 4 - i, b / 4 - j
    odd = (np.floor(a / 8) + np.floor(b / 8)) % 2 > 0
    q = ((i % 2) + 2 * (j % 2)).astype(int)                                                         # quarter of the block, each cut along a diagonal
    tri = np.where((q == 0) | (q == 3), u > w, u + w > 1) ^ (q >= 2)
    o = np.zeros((len(a), 3))
    o[:] = (240, 232, 212)
    o[tri & ~odd] = TEAL
    o[tri & odd] = (126, 172, 170)
    o[~tri & odd] = (34, 84, 90)
    o[np.hypot((a / 8) % 1 - .5, (b / 8) % 1 - .5) * 8 < .62] = (214, 168, 86)
    e = np.minimum(np.minimum(u, 1 - u), np.minimum(w, 1 - w)) * 4
    return np.where(e < .13, .80, .88 + .16 * M.smooth(e, 0, 1.2))[:, None] * o


QUILT = M.Mat("quilt", (240, 232, 212), pattern=_quilt, grain=.03, mottle=.03, edge=.05, dirt=.05)
BIND = M.Mat("binding", (36, 88, 92), pattern=_cloth, grain=.03, edge=.08, dirt=.1)
SHEET = M.Mat("sheet", (240, 236, 226), grain=.02, mottle=.06, edge=.06, dirt=.05)
TICK = M.Mat("ticking", (234, 226, 206), pattern=lambda c: (np.where(np.abs(c.P[:, 1] - 6.9) < .12, .75, 1.0), paint(c, (np.abs((c.P[:, 0] / 1.6) % 1 - .5) < .09, (122, 162, 160)))),
             grain=.025, edge=.07, dirt=.1)


def bed():
    """Both halves in one model: head x = 0..16, feet x = 16..32, cut at x = 16."""
    v = Vehicle("bed")
    b = v.group("body", P(8, 0))
    w = 7.95
    bedside, front = maple("bedside", 0, density=2.7), maple("beddrawer", 0, groove=.6, r=.7)
    for x0, x1 in ((.0, 16.0), (16.0, 32.0)):
        m = (x0 + x1) / 2
        b.box(P(x0, 0, -w + 1.6), P(x1, 1.3, w - 1.6), KICK, name="kick", skip=("up", "down"))
        b.box(P(x0, 1.2, -w + .55), P(x1, 5.2, w - .55), bedside, face_mats={"east": SIDE, "west": SIDE, "down": BACK}, name="base", skip=("up",))
        b.box(P(x0, 4.7, -w + .2), P(x1, 5.2, w - .2), EDGING, face_mats={"down": BACK, "up": BACK}, name="edge")
        # a drawer with a cup pull on each long side
        b.box(P(m - 7.0, 1.55, w - .57), P(m + 7.0, 4.4, w - .50), SHADOW, name="gap", skip=("north", "up", "down", "east", "west"), sym=True)
        b.box(P(m - 6.85, 1.7, w - .6), P(m + 6.85, 4.25, w - .12), front, name="drawer", skip=("north",), sym=True)
        b.box(P(m - 1.9, 2.75, w - .14), P(m + 1.9, 3.55, w + .02), CHROMEP, name="cupplate", skip=("north",), sym=True)
        b.box(P(m - 1.7, 3.05, w), P(m + 1.7, 3.45, w + .28), CHROME, name="cup", skip=("north",), sym=True)
        b.box(P(x0, 5.2, -w + .25), P(x1, 8.5, w - .25), TICK, face_mats={"east": BACK, "west": BACK, "up": SHEET.but(name="undersheet", density=1.5)}, name="mattress", skip=("down",))
    q0 = 9.4
    for x0, x1 in ((q0, 16.0), (16.0, 31.7)):
        b.box(P(x0, 5.9, -w), P(x1, 8.7, w), QUILT, face_mats={"up": QUILT.but(name="quiltunder", density=2)}, name="quilt", skip=("down",))
        b.box(P(x0, 8.5, -w + .4), P(x1 - (.4 if x1 > 20 else 0), 9.0, w - .4), QUILT, name="quilttop", skip=("down",))
        b.box(P(x0, 5.55, w - .22), P(x1, 6.0, w + .04), BIND, name="binding", skip=("north",), sym=True)
    b.box(P(31.45, 5.55, -w), P(31.74, 6.0, w), BIND, name="binding", skip=("west",))
    b.box(P(q0 - 1.9, 6.2, -w - .02), P(q0 + .5, 8.85, w + .02), SHEET, name="fold", skip=("down",))
    b.box(P(q0 - 1.7, 8.7, -w + .35), P(q0 + .35, 9.22, w - .35), SHEET, name="foldtop", skip=("down",))
    # pillow: stepped, piped in teal; a small square cushion against it
    pil = SHEET.but(name="pillow", color=(244, 240, 230))
    b.box(P(1.6, 8.4, -6.0), P(7.0, 9.7, 6.0), pil, name="pillow", skip=("down",))
    b.box(P(2.1, 8.4, -5.5), P(6.5, 10.15, 5.5), pil, name="pillow", skip=("down",))
    b.box(P(1.45, 8.95, -6.15), P(7.15, 9.25, 6.15), VINYL, name="pillowpiping")

    def cushion(c):
        s, t = c.st[:, 0] - c.size[0] / 2, c.st[:, 1] - c.size[1] / 2
        k = np.abs(s) + np.abs(t)
        return _cloth(c), paint(c, (np.abs(k - 1.25) < .26, CREAM), (k < .45, GOLD)) if min(c.size) > 2 else paint(c)
    cu = P(2.9, 11.2, -2.2)
    for e, d in ((0, .55), (.35, .85)):
        b.box(cu - [d, 2.0 - e, 2.0 - e], cu + [d, 2.0 - e, 2.0 - e], VINYL.but(name="cushion", pattern=cushion), rot_=(0, 0, 24), name="cushion")
    # head board: padded teal panel in a maple frame
    b.box(P(0, 5.0, -w), P(.9, 14.2, w), SIDE, face_mats={"east": FRAME, "west": BACK, "up": TOPBAND}, name="headboard", skip=("down",))
    b.box(P(0, 13.8, -w), P(1.15, 14.4, w), EDGING, name="headcap")
    first = None
    for k in range(4):
        h = -7.2 + 3.6 * k
        p = b.box(P(.8, 8.6, h + .06), P(1.5, 13.4, h + 3.54), VINYL, name="headpad", skip=("west", "down"))[0]
        p.src, first = first, first or p
    # foot end: a low maple rail
    b.box(P(31.6, 1.2, -w + .3), P(32, 5.4, w - .3), maple("footboard", 2, groove=.6), name="footboard", skip=("west",))
    return [("bed-head", v, lambda n, c: c[0] < 16, (0, 0, 0)), ("bed-feet", v, lambda n, c: c[0] > 16, (-16, 0, 0)), ("bed-inventory", v, None, (0, 0, 0))]


# ---------------------------------------------------------------- lamp

def _lamp(lit):
    v = Vehicle("lamp")
    b = v.group("body", P(8, 0))
    drum(b, P(8, 15.72, 0), 2.3, .56, ALU, sides=12, name="rose")
    drum(b, P(8, 15.2, 0), 1.5, .6, CHROMEP, sides=12, name="rose")
    drum(b, P(8, 14.4, 0), .38, 1.4, CHROMEP, sides=8, name="stem", caps=False)
    # spun shade in teal, cream inside, over an opal globe
    inside = CREAMLAM.but(name="shadein", color=(250, 236, 196) if lit else (226, 218, 198), **(dict(glow=150, ao=0) if lit else {}))
    for r, y0, y1 in ((1.0, 13.3, 14.2), (1.9, 12.75, 13.45), (2.75, 12.15, 12.9), (3.5, 11.5, 12.3)):
        for p in drum(b, P(8, (y0 + y1) / 2, 0), r, y1 - y0, TEALEN, sides=16 if r > 1.5 else 12, name="shade"):
            if r > 3:
                p.face_mats["west"] = inside                                                        # the lower end
    b.ring(P(8, 11.42, 0), "y", 3.72, .34, .36, CHROMEP, sides=16, name="rim")
    glass = M.Mat("opal", (255, 241, 204) if lit else (232, 230, 220), pattern=lambda c: 1.0 + (.0 if lit else .05) * (c.P[:, 1] - 11.0), grain=.008, mottle=0, edge=0, dirt=0,
                  **(dict(glow=255, ao=0) if lit else {}))
    for r, y0, y1 in ((1.45, 11.1, 11.7), (1.95, 9.75, 11.2), (1.45, 9.35, 9.85), (.8, 9.12, 9.45)):
        drum(b, P(8, (y0 + y1) / 2, 0), r, y1 - y0, glass, sides=12, name="globe")
    return v


def lamp():
    return [("lamp", _lamp(False), None, (0, 0, 0)), ("lamp-lit", _lamp(True), None, (0, 0, 0))]


ALL = dict(stove=stove, counter=counter, drawers=drawers, icebox=icebox, cupboard=cupboard, pantry=pantry, bed=bed, bench=bench, table=table, lamp=lamp)

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "-v"]
    for n in names or ALL:
        emit("travel", n, ALL[n](), verbose="-v" in sys.argv, **(dict(sizes=((256, 128),)) if n == "bed" else {}))
