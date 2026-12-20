"""What the two trailers (trailer.py, cargotrailer.py) share: wheels, torsion axle, coupler, jockey wheel, lamps, cargo.

Points are P(x, y, h), h = distance from the centre plane towards the left (+Z). x = 8 is the axle line; the coupler sits over
the tow ball at x = 8 - 16 * trailer.length (entity json), y = 6."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Group, arm_angle, rot

TRAVEL = 2.0                            # = vehicle.suspension.rear of both
ARM = (-5.6, .8)                        # torsion arm: pivot relative to the axle


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


def painted(name, slot="primary", **kw):
    return M.PAINT.but(name=name, paint=slot, **kw)


# ---------------------------------------------------------------- materials

BLK = M.PLASTIC_BLACK
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(27, 28, 31), edge=0.10)
SUB = M.FRAME.but(name="subframe", color=(58, 60, 66), wear=.08)
CAGE = M.Mat("cage", (142, 147, 156), grain=0.025, mottle=0.03, edge=0.12, reflect="medium", dirt=.8)          # satin tubes, as on the UTVs
ZINC = M.Mat("zinc", (158, 163, 168), grain=0.04, mottle=0.10, edge=0.16, dirt=.7, reflect="weak")
LEVER = M.Mat("lever", (196, 40, 32), grain=.04, edge=.18, wear=.1, dirt=.5)
CANVAS = M.Mat("canvas", (138, 124, 90), grain=0.07, mottle=0.10, edge=0.12, dirt=0.6)
ROPE = M.Mat("rope", (206, 190, 150), pattern=lambda c: np.where((c.P.sum(1) / .45) % 1 < .4, .72, 1.08), grain=.05, edge=.06, dirt=.5)


def wood(name, color=(150, 112, 68), width=2.9, axis=2, along=0, joint=9.3, **kw):
    """Planks `width` px wide side by side along world axis `axis`, the grain running along axis `along`."""
    def f(c):
        u = c.P[:, axis] / width + .13
        n = np.floor(u)
        e = np.abs(u - n - .5)
        q = c.P.copy()
        q[:, along] *= .13
        g = 1 + .34 * (M.vnoise(q + n[:, None] * 5.3, .55, 4) - .5)
        tone = 1 + .26 * ((np.sin(n * 12.99) * 43758.5) % 1 - .5)
        nail = (np.abs((c.P[:, along] / joint) % 1 - .5) < .02) & (np.abs(e - .22) < .05)
        return np.where(e > .5 - .13 / width, .38, np.where(nail, .45, g * tone))
    return M.Mat(name, color, pattern=f, grain=.05, mottle=.10, edge=.10, dirt=.6, **kw)


def _chequer(c):
    """Tread plate: small raised lozenges, alternately turned."""
    i = {"up": (0, 2), "down": (0, 2), "east": (2, 1), "west": (2, 1)}.get(c.face, (0, 1))
    a, b = c.P[:, i[0]] / 1.0, c.P[:, i[1]] / 1.0
    k = (np.floor(a) + np.floor(b)) % 2
    u, w = a % 1 - .5, b % 1 - .5
    d, e = np.where(k < 1, np.abs(u), np.abs(w)), np.where(k < 1, np.abs(w), np.abs(u))
    return np.where((d < .13) & (e < .38), 1.13, np.where((d < .25) & (e < .5), .93, 1.0))


TREADPLATE = M.ALU.but(name="treadplate", color=(150, 153, 158), pattern=_chequer, density=8, dirt=.5)


def _scuffed(c):
    return .80 + .30 * (M.vnoise(c.P * [.12, 1, .12], .6, 14) - .5)


INSIDE = painted("inside", wear=.35, pattern=_scuffed, reflect=None, dirt=.8)       # inside of the panels: plain, rubbed by the cargo


# ---------------------------------------------------------------- wheels and axle (left side, mirrored by finish())

def disc_cut(g, c, r1, r0, z0, z1, mat, holes=0, hr=0, hs=0, density=7, skip=()):
    """Flat ring cut out of one square; holes: number of round holes of radius hs on the circle hr."""
    cx, cy, cz = c

    def cut(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        r = np.hypot(x, y)
        ok = (r < r1) & (r > r0)
        if holes:
            a = (np.arctan2(y, x) / (2 * math.pi) * holes) % 1 - .5
            ok &= np.hypot(a * 2 * math.pi * hr / holes, r - hr) > hs
        return ok
    p = g.box((cx - r1, cy - r1, cz + z0), (cx + r1, cy + r1, cz + z1), mat.but(alpha=cut, edge=0), name="plate", density=density,
              skip=("up", "down", "east", "west") + tuple(skip))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    return p


def wheel(g, c, R, w, rim, lugs=12):
    """Trailer wheel: all-terrain tyre on a steel disc wheel with round holes and a painted edge, outside = +z."""
    cx, cy, cz = c
    body = R - .5

    def wall(q):
        r, a = np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy), np.arctan2(q.P[:, 1] - cy, q.P[:, 0] - cx) / (2 * math.pi)
        m = 1 - .25 * (np.abs(r - rim - .45) < .10)
        return np.where((np.abs(r - rim - .95) < .22) & ((a * 3) % 1 < .4) & ((a * 54) % 1 < .6), 1.6, m)
    side = M.RUBBER.but(name="sidewall", pattern=wall, dirt=.9, color=(38, 38, 41), edge=.12)
    tread = M.TREAD.but(name="lug", dirt=1.2, color=(43, 43, 46), edge=.2)
    flat = ("down", "north", "south", "east", "west")
    g.ring(c, "z", body, 1.2, w * .80, M.TREAD.but(name="groove", color=(25, 25, 27), dirt=1.3), sides=14, name="carcass", skip=flat)
    disc_cut(g, c, body - .04, rim + .6, -w * .40, w * .40, side)
    g.ring(c, "z", body - .34, body - .34 - rim, w * .96, side, sides=14, name="wall", skip=flat)
    disc_cut(g, c, body - .42, rim - .05, -w * .48, w * .48, side)
    pitch = 2 * math.pi * R / lugs

    def lug(h):
        for s, o in ((-1, 0), (1, .5)):
            x, y = cx + pitch * o, cx + pitch * (.5 - o)
            h.box((x - pitch * .30, cy + body - .3, cz + s * w * .13 - w * .13), (x + pitch * .30, cy + R, cz + s * w * .13 + w * .13), tread, rot_=(0, s * 18, 0),
                  name="lug", skip=("down",))
            h.box((y - pitch * .32, cy + body - .85, cz + s * w * .40 - w * .12), (y + pitch * .32, cy + R - .12, cz + s * w * .40 + w * .12), tread,
                  rot_=(s * 10, 0, 0), name="shoulder", skip=("down", "south" if s < 0 else "north"))
    g.radial(c, "z", lugs, lug)
    # steel wheel: barrel, painted outer edge, disc with holes over a dark well, hub with nuts and a cap
    for p in g.ring(c, "z", rim + .04, .26, w * .94, ZINC, sides=14, name="barrel", skip=("up", "north", "south", "east", "west")):
        p.face_mats["down"] = M.DARKMETAL
    disc_cut(g, c, rim + .10, rim - .42, -w * .5, w * .5, painted("rimedge", wear=0, dirt=.5), skip=("north",))
    zf = w * .26

    def relief(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        r = np.hypot(x, y)
        a = (np.arctan2(y, x) / (2 * math.pi) * 8) % 1 - .5
        d = np.hypot(a * 2 * math.pi * rim * .66 / 8, r - rim * .66)
        return 1.04 - .22 * M.smooth(r, rim * .8, rim) + .20 * ((d > .46) & (d < .62)) - .25 * (np.abs(r - rim * .40) < .08)
    face = M.ALU.but(name="disc", color=(196, 198, 202), pattern=relief, dirt=.5)
    disc_cut(g, c, rim - .02, -1, zf - .1, zf + .1, face, holes=8, hr=rim * .66, hs=.46, density=8, skip=("north",))
    disc_cut(g, c, rim - .05, -1, zf - 1.1, zf - .9, M.BLACKMETAL.but(name="well", color=(24, 24, 27)), density=4)
    g.cyl((cx, cy, cz + zf + .25), "z", rim * .36, .5, ZINC, sides=8, name="hub")
    g.cyl((cx, cy, cz + zf + .62), "z", rim * .20, .5, M.DARKMETAL, sides=8, name="cap")
    g.radial(c, "z", 5, lambda h: h.box((cx - .15, cy + rim * .36, cz + zf), (cx + .15, cy + rim * .36 + .30, cz + zf + .34), M.CHROME, name="nut", skip=("north", "down")))


def turned(parts, c0, c1, R, g):
    """Copies of parts turned by R about c0 and moved to c1, sharing the textures: the spare wheel."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    for p in parts:
        q = p.copy(p.name + "s")
        q.c, q.R = c1 + R @ (p.c - c0), R @ p.R
        g.parts.append(q)


def axle(v, tag, x, wy, h0, wh, R, w, rim, share=None):
    """Left torsion arm, group Arm<tag> (arm, stub axle, drum at height wy, the arm h0 from the centre), with its child
    Wheel<tag> wh from the centre. share: (finished parts of another wheel, their x)."""
    a = v.group("Arm" + tag, P(x + ARM[0], wy + ARM[1], h0))
    e, p, hub = P(x, wy, h0), P(x + ARM[0], wy + ARM[1], h0), wh - w / 2
    a.beam(p, e, 1.0, 1.15, SUB, name="arm", ext=.35)
    a.cyl(p, "z", .85, 1.15, ZINC, sides=8, name="pivot")
    a.tube(e - [0, 0, .5], P(x, wy, hub + .9), .42, M.STEEL, sides=4, name="stub")
    a.cyl(P(x, wy, hub + .25), "z", 1.9, .9, M.DARKMETAL, sides=8, name="drum")
    k = a.group("Wheel" + tag, P(x, wy, wh))
    if share:
        k.instance(share[0], (x - share[1], 0, 0))
    else:
        wheel(k, P(x, wy, wh), R, w, rim)
    return k


JOCKEY_UP = 2.9


def finish(v, tags):
    """Mirrors the left wheels and writes the animations. tags: ['RL'] or ['RL1', 'RL2'], the right ones become RR..."""
    for r in [g for g in v.roots if g.name.startswith("ArmRL")]:
        v.mirror(r, lambda n: n.replace("RL", "RR"))

    def pose(side):
        return lambda d: {"Arm" + t.replace("RL", side): dict(rot=(0, 0, arm_angle(ARM, (0, 0), d))) for t in tags}
    v.susp("susprl", TRAVEL, pose("RL"))
    v.susp("susprr", TRAVEL, pose("RR"))
    v.spin("wheelspinrear", ["Wheel" + t.replace("RL", s) for s in ("RL", "RR") for t in tags])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    v.toggle("loaded", "Loaded")
    # parked: 1 = the jockey wheel on the ground, 0 = wound up into its tube (so that it never just vanishes)
    v.anim("parked", 2, {0: {"Parked": dict(off=(0, JOCKEY_UP, 0))}, 1: {"Parked": dict(off=(0, 0, 0))}})


# ---------------------------------------------------------------- drawbar

def coupler(b, px, apex):
    """Ball coupler centred on (px, 6): socket, neck, latch lever; the tongue runs back to x = apex. Chains, cable, plug."""
    b.cyl(P(px, 6.5, 0), "y", 1.22, 1.5, ZINC, sides=12, name="socket")
    b.cyl(P(px, 7.4, 0), "y", .85, .5, ZINC, sides=8, name="dome")
    b.box(P(px + .5, 6.0, -.85), P(px + 4.6, 7.5, .85), ZINC, name="neck")
    b.box(P(px + .9, 5.8, -1.0), P(px + 3.0, 6.6, 1.0), ZINC, name="jaw")
    b.beam(P(px + 1.1, 7.75, 0), P(px + 4.0, 8.75, 0), .8, .35, LEVER, name="latch")
    b.box(P(px + 1.0, 7.3, -.5), P(px + 1.9, 8.0, .5), M.DARKMETAL, name="latchfoot")
    b.box(P(px + 3.9, 5.9, -1.05), P(apex, 7.7, 1.05), SUB, name="tongue")
    for x in (px + 4.6, px + 5.9):
        b.box(P(x - .2, 6.5, 1.0), P(x + .2, 6.9, 1.25), M.STEEL, sym=True, name="bolt")
    # safety chains from the tongue to their hooks beside the coupler
    a, e = P(px + 6.6, 6.1, 1.2), P(px + .3, 5.7, 1.75)
    n = 9
    q = [a + (e - a) * (k / n) - [0, 2.3 * (1 - (2 * k / n - 1) ** 2), 0] for k in range(n + 1)]
    for k, (s, t) in enumerate(zip(q[:-1], q[1:])):
        b.beam(s, t, .62 if k % 2 else .2, .2 if k % 2 else .62, ZINC, name="link", sym=True, ext=.1)
    b.box(e - [.35, .35, .12], e + [.15, .55, .12], LEVER, sym=True, name="hook")
    # light cable: a loop off the tongue to the plug in its holder
    b.path([P(apex + .6, 7.7, -.7), P(px + 8.0, 8.9, -1.0), P(px + 6.6, 9.7, -.9), P(px + 5.3, 9.5, -.6), P(px + 5.1, 8.9, -.5)], .32, M.RUBBER, name="cable")
    b.box(P(px + 4.75, 7.6, -.85), P(px + 5.45, 8.2, -.15), BLK, name="plugholder")
    b.cyl(P(px + 5.1, 8.55, -.5), "y", .42, .8, M.Mat("plug", (44, 92, 170), grain=.04, edge=.16, dirt=.4), cap=BLK, sides=8, name="plug")


def jockey(b, x, h):
    """Jockey wheel: the clamped outer tube with its crank stays, group Parked is the part that winds down to the ground."""
    b.tube(P(x, 5.3, h), P(x, 10.0, h), .68, ZINC, sides=8, name="jockeytube")
    b.cyl(P(x, 10.2, h), "y", .85, .5, BLK, sides=8, name="jockeycap")
    b.tube(P(x, 10.4, h), P(x, 10.9, h), .25, M.STEEL, sides=4, name="crankpin")
    b.beam(P(x, 10.9, h), P(x + 1.9, 11.1, h), .45, .3, M.STEEL, name="crank", ext=.1)
    b.tube(P(x + 1.8, 11.1, h), P(x + 1.8, 12.2, h), .32, BLK, sides=4, name="crankgrip")
    b.cyl(P(x, 7.1, h), "y", 1.0, 1.3, M.DARKMETAL, sides=8, name="clamp")
    b.beam(P(x + .6, 7.1, h), P(x + 1.9, 7.5, h), .3, .35, LEVER, name="clamplever")
    g = b.group("Parked", P(x, 5, h))
    g.tube(P(x, 2.4, h), P(x, 6.6, h), .48, M.CHROME, sides=8, name="inner")
    g.box(P(x - .55, 2.45, h - .85), P(x + .55, 2.8, h + .85), M.DARKMETAL, name="fork")
    for s in (-.72, .72):
        g.box(P(x - .35, 1.1, h + s - .1), P(x + .35, 2.7, h + s + .1), M.DARKMETAL, name="fork")
    g.cyl(P(x, 1.35, h), "z", 1.35, 1.0, M.RUBBER, sides=12, name="roller")
    g.cyl(P(x, 1.35, h), "z", .72, 1.1, ZINC, sides=8, name="rollerhub")
    g.cyl(P(x, 1.35, h), "z", .25, 1.9, M.STEEL, sides=8, name="pin")


# ---------------------------------------------------------------- panels and rear end

def pressed(b, x, s, y0, y1, h0, h1, mat, d=.42, bev=.7, sym=False):
    """Raised field of an end panel whose outside is at x, looking towards s (-1 front, +1 rear)."""
    V = [P(x, y0, h0), P(x, y0, h1), P(x, y1, h1), P(x, y1, h0)]
    W = [P(x + s * d, y0 + bev, h0 + bev), P(x + s * d, y0 + bev, h1 - bev), P(x + s * d, y1 - bev, h1 - bev), P(x + s * d, y1 - bev, h0 + bev)]
    F = [(4, 5, 6, 7)] + [(k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4) for k in range(4)]
    K.skin(b, V + W, F, mat, out=(s, 0, 0), along=(0, 0, 1), back=False, rim=False, flat=False, name="field", sym=sym, ew=.2)


def _cells(n):
    def f(c):
        s, t = c.st[:, 0] / c.size[0] * n, c.st[:, 1] / c.size[1] * max(1, round(n * c.size[1] / c.size[0]))
        return 1.08 - .42 * M.smooth(np.hypot((s % 1) - .5, (t % 1) - .5), .22, .6)
    return f


def lamps(b, on, brake, x, y, h, w=4.4, t=2.0):
    """Tail lamp cluster on a face looking backwards (+x), centred on y, h; from outside: running light, brake, indicator."""
    b.box(P(x - .2, y - t / 2, h - w / 2), P(x + .42, y + t / 2, h + w / 2), BLK, sym=True, name="lampbox")
    z, i, e = h + w / 2 - .22, .24, .5
    parts = ((w * .42, M.TAIL.but(name="tailred", color=(188, 28, 24), ao=.2, pattern=_cells(3))), (w * .28, M.TAIL.but(name="stopred", color=(160, 24, 22), ao=.2, pattern=_cells(2))),
             (w * .20, M.INDICATOR.but(pattern=_cells(2), ao=.2)))
    for k, (d, m) in enumerate(parts):
        b.box(P(x + .3, y - t / 2 + i, z - d), P(x + e, y + t / 2 - i, z), m, sym=True, name="lens", density=7)
        for j, grp, l in ((0, on, M.TAIL_ON.but(pattern=_cells(3))), (1, brake, M.BRAKE_ON.but(pattern=_cells(2)))):
            if j == k:
                grp.box(P(x + .4, y - t / 2 + i, z - d), P(x + e + .08, y + t / 2 - i, z), l, sym=True, name="lenson", density=7)
        z -= d + .11


def _triangle(c):
    s, t = (c.P[:, 2] - c.part.c[2]) / c.part.h[2], (c.P[:, 1] - c.part.c[1]) / c.part.h[1]
    return 2 * np.abs(s) < 1 - t


def _prisms(ax):
    return lambda c: np.where(((c.P[:, 1] / .4) % 1 < .5) ^ ((c.P[:, ax] / .4) % 1 < .5), .82, 1.14)


REFLEX = M.Mat("reflex", (206, 34, 28), pattern=_prisms(2), grain=.02, edge=.1, dirt=.3, ao=.3)
AMBER = REFLEX.but(name="amber", color=(240, 146, 30), pattern=_prisms(0))


def reflector(b, x, y, h, r=1.0):
    """Red triangle, the mark of a trailer."""
    p = b.box(P(x, y - r, h - r * 1.1), P(x + .16, y + r, h + r * 1.1), REFLEX.but(alpha=_triangle), name="triangle", density=9, skip=("up", "down", "north", "south", "west"))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    b.parts.append(p.mirrored(p.name + "M"))


def plate(b, x, y, h, text="FX-42"):
    """Number plate looking backwards, with its lamp."""
    px = .30
    m = M.text_mask(text)
    f = M.stamp(m, (0, y + 2.5 * px, 8 + h + m.shape[1] * px / 2), (0, 0, -1), (0, -1, 0), px)

    def face(c):
        o = np.full((len(c.P), 3), np.nan)
        if c.n[0] > .9:
            s, t = c.st[:, 0], c.st[:, 1]
            o[np.minimum(np.minimum(s, c.size[0] - s), np.minimum(t, c.size[1] - t)) < .14] = (60, 62, 68)
            o[f(c)] = (28, 29, 34)
        return o
    w = m.shape[1] * px / 2 + .55
    b.box(P(x, y - 1.1, h - w), P(x + .2, y + 1.1, h + w), M.WHITE.but(name="plate", pattern=face, asym=True, dirt=.4), name="numberplate", density=10)
    b.box(P(x - .1, y + 1.15, h - .9), P(x + .6, y + 1.5, h + .9), BLK, name="platelamp")


def mudflap(b, x, y0, y1, h0, h1):
    def f(c):
        h = np.abs(c.P[:, 2] - 8)
        return np.where((h - h0 < .35) | (h1 - h < .35) | (c.P[:, 1] - y0 < .35), 1.35, 1.0)
    b.box(P(x - .13, y0, h0), P(x + .13, y1, h1), M.RUBBER.but(name="flap", pattern=f, dirt=1.2), rot_=(0, 0, 4), sym=True, name="mudflap")
    b.box(P(x - .22, y1 - .5, h0 + .1), P(x + .22, y1 + .1, h1 - .1), ZINC, sym=True, name="flapclamp")


# ---------------------------------------------------------------- cargo

def crate(g, x0, x1, y0, y1, h0, h1, tone=(168, 128, 80), batten=.8, mark=None, ry=0.0):
    """Wooden crate: planked sides set back between corner posts and rails. mark: stencilled on the long sides."""
    n0 = len(g.parts)
    t, e = batten, .22
    m, top, end = (wood("crate" + n, tone, 1.9, a, b, density=5) for n, a, b in (("", 1, 0), ("top", 2, 0), ("end", 1, 2)))
    if mark:
        base = m.pattern
        f = M.lettering(mark, ((x0 + x1) / 2, (y0 + y1) / 2), .3)

        def marked(c):
            o = np.full((len(c.P), 3), np.nan)
            o[f(c)] = (52, 40, 30)
            return base(c), o
        m = m.but(pattern=marked, asym=True)
    g.box(P(x0 + e, y0, h0 + e), P(x1 - e, y1 - e, h1 - e), m, face_mats={"up": top, "east": end, "west": end}, name="crate", skip=("down",))
    bx, by, bz = (wood("batten" + "xyz"[k], tuple(int(f * .9) for f in tone), 9, (k + 1) % 3, k) for k in range(3))
    for h in (h0, h1 - t):
        for x in (x0, x1 - t):
            g.box(P(x, y0, h), P(x + t, y1, h + t), by, name="post", skip=("down",))
        for y in (y0 + .02, y1 - t - .02):
            g.box(P(x0 + t, y, h + .06), P(x1 - t, y + t, h + t - .06), bx, name="rail", skip=("east", "west"))
    for x in (x0, x1 - t):
        for y in (y0 + .02, y1 - t - .02):
            g.box(P(x + .06, y, h0 + t), P(x + t - .06, y + t, h1 - t), bz, name="railz", skip=("north", "south"))
    if ry:
        c, R = P((x0 + x1) / 2, 0, (h0 + h1) / 2), rot(0, ry, 0)
        for p in g.parts[n0:]:
            p.c, p.R = c + R @ (p.c - c), R @ p.R


def _burlap(c):
    k = {"up": (0, 2), "down": (0, 2), "east": (2, 1), "west": (2, 1)}.get(c.face, (0, 1))
    w = ((c.P[:, k[0]] / .5) % 1 < .5) ^ ((c.P[:, k[1]] / .5) % 1 < .5)
    return np.where(w, .90, 1.06) * (1 + .3 * (M.vnoise(c.P, 1.6, 6) - .5))


def sack(g, c, L, H, W, color=(176, 148, 102), ry=0.0, rz=0.0):
    """Full sack lying along x: three boxes make the pillow, the tied end is at +x."""
    m = M.Mat("sack", color, pattern=_burlap, grain=.05, mottle=.10, edge=.08, dirt=.4)
    c, R, e = np.asarray(c, float), rot(0, ry, rz), .6
    q = Group("s", c)
    l, h, w = L / 2, H / 2, W / 2
    for d in ((l, h - e, w - e), (l - e, h, w - e), (l - e, h - e, w)):
        q.box(c - d, c + d, m)
    q.box(c + [l - .1, -.30, -.6], c + [l + .35, .40, .6], ROPE)
    q.box(c + [l + .3, -.4, -.75], c + [l + .85, .5, .75], m)
    for p in q.parts:
        p.name = g._name("sack")
        p.c, p.R = c + R @ (p.c - c), R @ p.R
        g.parts.append(p)


def barrel(g, x, y0, y1, h, r):
    st = wood("stave", (142, 96, 54), 1.6, 0, 1, density=5)
    lid = wood("lid", (156, 112, 66), 1.7, 2, 0)
    hoop = M.DARKMETAL.but(name="hoop", color=(78, 80, 86), dirt=.5)
    L = y1 - y0
    for a, b_, k in ((0, .24, .92), (.22, .78, 1.0), (.76, 1 - 1.1 / L, .92)):
        g.cyl(P(x, y0 + L * (a + b_) / 2, h), "y", r * k, L * (b_ - a), st, caps=k == 1, sides=12, name="stave")
    g.cyl(P(x, y1 - .85, h), "y", r * .84, .4, lid, sides=12, name="lid")
    g.ring(P(x, y1 - .5, h), "y", r * .93, .45, 1.0, st, sides=12, name="chime", skip=("north", "south"))
    for f, k in ((.07, .95), (.24, 1.02), (.74, 1.02), (.85, .95)):
        g.cyl(P(x, y0 + L * f, h), "y", r * k, .65, hoop, caps=False, sides=12, name="hoop")


def roll(g, x, y, h0, h1, r, mat=CANVAS, strap=(176, 38, 34)):
    """Rolled tarp across the trailer with two straps."""
    mid, s = 8 + (h0 + h1) / 2, (h1 - h0) * .28

    def f(c):
        o = np.full((len(c.P), 3), np.nan)
        d = np.abs(np.abs(c.P[:, 2] - mid) - s)
        o[d < .55] = (70, 60, 40)
        o[d < .40] = strap
        return 1 + .10 * np.sin(c.P[:, 2] * 2.2), o
    end = mat.but(name="rollend", pattern=lambda c: np.where((np.hypot(c.P[:, 0] - x, c.P[:, 1] - y) / .6) % 1 < .35, .55, 1.05))
    g.cyl(P(x, y, (h0 + h1) / 2), "z", r, h1 - h0, mat.but(name="roll", pattern=f), cap=end, sides=12, name="tarproll")


def net(g, xs, hs, rail, items, rope=.26):
    """Cargo net over items [(x0, x1, h0, h1, top)], tied down at height `rail` all round: the heights of the knots are
    relaxed like a membrane resting on the cargo."""
    mx, mh = (xs[1] - xs[0]) * .62, (hs[1] - hs[0]) * .62
    ob = np.full((len(xs), len(hs)), -1.0)
    for x0, x1, h0, h1, t in items:
        for i, x in enumerate(xs):
            for j, h in enumerate(hs):
                if x0 - mx < x < x1 + mx and h0 - mh < h < h1 + mh:
                    ob[i, j] = max(ob[i, j], t + .2)
    edge = np.zeros_like(ob, bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    u = np.where(edge, rail, np.maximum(ob, rail))
    for _ in range(300):
        m = u.copy()
        m[1:-1, 1:-1] = np.maximum(ob[1:-1, 1:-1], (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]) / 4)
        u = np.where(edge, rail, m)
    blk = M.Mat("net", (36, 37, 42), grain=.06, edge=.10, dirt=.3)
    rim = M.Mat("netrim", (226, 112, 26), grain=.05, edge=.10, dirt=.3)
    k = [[P(x, u[i, j], h) for j, h in enumerate(hs)] for i, x in enumerate(xs)]
    for i in range(len(xs)):
        for j in range(len(hs)):
            for a, b in ((1, 0), (0, 1)):
                if i + a < len(xs) and j + b < len(hs):
                    out = (a and j in (0, len(hs) - 1)) or (b and i in (0, len(xs) - 1))
                    w = rope * (1.5 if out else 1)
                    g.beam(k[i][j], k[i + a][j + b], w, w, rim if out else blk, name="net", ext=.08, skip=("east", "west"))
