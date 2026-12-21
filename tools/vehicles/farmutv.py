"""Utility side-by-side: the farm workhorse. Upright square cab (ROPS frame, flat steel roof, full windscreen, bench seat), square
bonnet with round halogen lamps behind a brush guard with winch, big steel dump bed, double A-arms all round, upright exhaust stack.

All points are written as P(x, y, h): h = distance from the centre plane towards the vehicle's left (+Z); `sym=True` adds the
right-hand twin. Axles at x = -11.2 and 26.4, ride height y = 6.4, wheels 10.4 px out."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Part, rot, Vehicle

TRAVEL_F, TRAVEL_R = 3.5, 3.0          # = vehicle.suspension in assets/modernvehicles/entities/farmutv.json
FX, RX, WY, WH, WR = -11.2, 26.4, 6.4, 10.4, 6.4
LOCK = 20
DRIVER = 6.16                          # seat centre, h
HAND = (-.25, 16.1)                    # the hands of the sitidle2 pose, x / y (riderPos x 0.3, y 0.2)
BX0, BX1, BH, FLOOR = 17.6, 38.0, 13.0, 16.6      # dump bed: front, rear, half width, top of the floor
TOW = 39.4                             # ball centre = vehicle.tow.x
STACK = (16.5, -12.3)                  # exhaust stack, x / h


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


def mir(p):
    return np.array([p[0], p[1], 16.0 - p[2]])


# ---------------------------------------------------------------- materials

def _frame(c):
    """Distance from the face's border, px."""
    s, t = c.st[:, 0], c.st[:, 1]
    return np.minimum(np.minimum(s, c.size[0] - s), np.minimum(t, c.size[1] - t))


def over(*layers):
    """pattern: colour layers [(mask(ctx), (r, g, b))] painted over the base."""
    def f(c):
        o = np.full((len(c.P), 3), np.nan)
        for hit, col in layers:
            o[hit(c)] = col
        return np.ones(len(c.P)), o
    return f


def paint(name, slot="primary", **kw):
    """Matte work paint."""
    return M.PAINT.but(**{**dict(name=name, paint=slot, graphics=None, reflect=None, grain=.028, mottle=.05, edge=.13, wear=.05, dirt=1.15), **kw})


def _scuffed(c):
    """Load space: long scratches down to bare steel."""
    a = M.vnoise(c.P * [.09, 1, 1], .55, 31) * .6 + M.fbm(c.P, 5, 12) * .5
    return np.where(a > .66, 1.28, np.where(a < .43, .80, 1.0))


BODY = paint("body")
TWO = paint("two", "secondary")
GRILLE = paint("grillebar", "secondary", wear=.02)
BLK = M.PLASTIC_BLACK
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(27, 28, 31), edge=.10)
ROPS = M.Mat("rops", (64, 67, 74), grain=.035, mottle=.04, edge=.20, wear=.06, wear_color=(132, 132, 134), dirt=.8)        # square-section cab frame
GUARD = M.Mat("guard", (48, 50, 55), grain=.05, mottle=.05, edge=.22, wear=.16, wear_color=(140, 136, 130), dirt=1.0)
SUB = M.FRAME.but(name="subframe", color=(54, 56, 62), wear=.05)
ARM = M.Mat("arm", (92, 95, 102), grain=.05, edge=.2, wear=.10, dirt=.9)
BEDIN = M.Mat("bedin", (104, 106, 110), pattern=_scuffed, grain=.05, mottle=.09, edge=.14, wear=.08, wear_color=(158, 158, 160), dirt=.8)
CHEQ = M.ALU.but(name="chequer", color=(150, 152, 155), reflect="mild", dirt=.9,
                 pattern=lambda c: np.where(((np.floor(c.st[:, 0] / .55) + np.floor(c.st[:, 1] / .55)) % 2 < 1) & ((c.st[:, 0] / .55) % 1 > .3) & ((c.st[:, 1] / .55) % 1 > .3), 1.16, .86))
WHEEL = M.Mat("steelwheel", (188, 187, 178), grain=.04, mottle=.06, edge=.14, wear=.08, wear_color=(120, 84, 58), dirt=1.0)
VINYL = M.SEAT.but(name="vinyl", pattern=M.stitched(.8, .45, (176, 150, 112)), color=(104, 68, 42), mottle=.09, edge=.12)
VINYLD = VINYL.but(name="vinyldark", color=(80, 52, 33))
PIPING = VINYLD.but(name="piping", pattern=None)
RED = M.Mat("redcan", (172, 36, 28), grain=.04, edge=.2, wear=.12, dirt=.7)
YELLOW = M.Mat("workyellow", (218, 166, 38), grain=.04, edge=.2, wear=.05, dirt=.7)
WOOD = M.Mat("ash", (178, 138, 88), pattern=M.brushed(0, .12), grain=.05, edge=.14, dirt=.5)
PLANK = M.Mat("plank", (150, 112, 70), pattern=lambda c: M.brushed(0 if abs(c.n[0]) < .5 else 2, .16)(c), grain=.06, mottle=.10, edge=.2, dirt=.4)
BORE = M.BLACKMETAL.but(name="bore", color=(13, 13, 15), edge=0, wear=0, dirt=0)
MAT_ = M.RUBBER.but(name="floormat", color=(44, 44, 47), pattern=lambda c: np.where((c.P[:, 0] / .7) % 1 < .35, .7, 1.1), dirt=1.2)
BELT = M.Mat("belt", (34, 35, 39), pattern=lambda c: np.where((c.st.min(1) / .25) % 1 < .5, .85, 1.1), grain=.04, edge=.06, dirt=.4)
HAZARD = M.Mat("hazard", (222, 172, 34), pattern=lambda c: np.where(((np.abs(c.P[:, 2] - 8) + c.P[:, 1]) / 2.0) % 1 < .5, 1.0, .16), grain=.04, edge=.12, wear=.10, dirt=1.0)


# ---------------------------------------------------------------- lettering

def east(text, y, px, h=0.0):
    """Text on a panel that looks backwards, centred on h, its top at y."""
    m = M.text_mask(text)
    return M.stamp(m, (0, y, 8 + h + m.shape[1] * px / 2), (0, 0, -1), (0, -1, 0), px)


def west(text, y, px, h=0.0):
    m = M.text_mask(text)
    return M.stamp(m, (0, y, 8 + h - m.shape[1] * px / 2), (0, 0, 1), (0, -1, 0), px)


def slot(hit, k):
    """graphics: colour slot k where hit(ctx)."""
    return lambda c: np.where(hit(c), k, 0)


# ---------------------------------------------------------------- small modelling helpers

def bx(g, x0, x1, y0, y1, h0, h1, mat, **kw):
    """Axis-aligned box in x, y, h."""
    return g.box(P(x0, y0, h0), P(x1, y1, h1), mat, **kw)


def plate(g, a, b, c, t, mat, out=(0, 1, 0), under=BLK, name="plate", sym=False, **kw):
    """Sheet whose outer surface runs from a to b (its length) and sideways as far as c; t thick behind that surface.
    out: roughly where the outer side looks. under: material of the hidden side."""
    a, b, c, out = (np.asarray(q, float) for q in (a, b, c, out))
    L = np.linalg.norm(b - a)
    x = (b - a) / L
    w = (c - a) - ((c - a) @ x) * x
    W = np.linalg.norm(w)
    w /= W
    n = np.cross(w, x)
    if n @ out < 0:
        n = -n
    cen = a + x * L / 2 + w * W / 2 - n * t / 2
    return g._add([Part(g._name(name), cen, (L / 2, t / 2, W / 2), np.stack([x, n, np.cross(x, n)], 1), mat, face_mats={"down": under}, **kw)], sym)


def bars(g, pts, w, mat, name="bar", sym=False, h=None, ext=None):
    """Square-section tube through points with closed corners."""
    for a, b in zip(pts[:-1], pts[1:]):
        g.beam(a, b, w, h or w, mat, name=name, sym=sym, ext=w / 2 if ext is None else ext)


def link_group(v, name, a, b):
    """Joint at a whose own y axis points to b; its x axis stays near the world's, which keeps the angles well behaved."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = (b - a) / np.linalg.norm(b - a)
    x = np.array([1.0, 0, 0]) - y[0] * y
    x /= np.linalg.norm(x)
    g = v.group(name, a)
    g.R = np.stack([x, y, np.cross(x, y)], 1)
    return g


def link_pose(g, a, b, a1, b1):
    return C.shock_pose(g, b, a, b1, a1)


def disc(g, c, axis, r, t, mat, r0=-1.0, **kw):
    """Round plate cut out of one square: the two faces across `axis` ('x' or 'z'), t apart."""
    k = "xyz".index(axis)
    c, h = np.asarray(c, float), np.full(3, float(r))
    h[k] = t / 2
    cut = mat.alpha

    def a(q):
        # a mirrored twin borrows this texture, so the test only ever sees this disc
        d = q.P - c
        d[:, k] = 0
        n = np.linalg.norm(d, axis=1)
        ok = (n < r) & (n > r0)
        return ok & cut(q) if cut else ok
    skip = ("up", "down") + (("north", "south") if axis == "x" else ("east", "west"))
    ps = g.box(c - h, c + h, mat.but(alpha=a, edge=0), skip=skip, **kw)
    for p in ps:
        p.occ = [((0, 0, 0), (.01, .01, .01))]
    return ps


# ---------------------------------------------------------------- wheels: pressed steel, tractor-style mud tyres

def wheel(g, c, width=4.4, o=1):
    """o = 1: the outside is towards +z."""
    cx, cy, cz = c
    side = M.RUBBER.but(name="sidewall", dirt=.9, color=(38, 38, 41), edge=.2,
                        pattern=lambda q: 1 - .24 * (np.abs(np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy) - 4.5) < .13))
    tread = M.TREAD.but(name="lug", dirt=1.7, color=(44, 43, 44), edge=.2)
    g.ring(c, "z", 5.7, 2.1, width * .76, M.TREAD.but(name="groove", color=(25, 24, 25), dirt=1.8), sides=14, name="carcass", skip=("down", "east", "west", "north", "south"))
    disc(g, c, "z", 5.6, width * .76, M.RUBBER, 3.6, name="carcassface", density=5)
    for p in g.ring(c, "z", 5.25, 1.6, width * .95, side, sides=14, name="sidewall", skip=("east", "west", "north", "south")):
        p.face_mats["down"] = M.BLACKMETAL
    disc(g, c, "z", 5.15, width * .95, side, 3.62, name="sidewallface", density=5)
    n = 11

    def lugs(q):
        # chevrons: long bars from the middle to the shoulder, left and right half a pitch apart, with a foot over the edge
        for s in (-1, 1):
            Rk = rot(0, 0, (s + 1) * 90 / n)
            for lo, hi, r in (((-.55, 5.4, .05), (.55, WR, 1.9), (0, 27)), ((0, 4.75, 1.55), (1.2, WR - .28, 2.32), (9, 12))):
                lo, hi = np.array(lo), np.array(hi)
                q._add([Part(q._name("lug"), np.array(c) + Rk @ ((lo + hi) / 2 * [1, 1, s]), (hi - lo) / 2, Rk @ rot(r[0] * s, r[1] * s, 0), tread,
                             skip=("down", "south" if s < 0 else "north"))], False)
    g.radial(c, "z", n, lugs)
    # rim: rolled edge, dished disc with hand holes, hub cap, five nuts
    zf = cz + o * 1.05
    disc(g, (cx, cy, zf - o * .7), "z", 3.6, .2, M.BLACKMETAL, name="barrelback")
    g.ring((cx, cy, cz + o * 2.0), "z", 3.95, .5, .5, WHEEL, sides=14, name="rimedge", skip=("down", "north", "south", "east", "west"))
    disc(g, (cx, cy, cz + o * 2.0), "z", 3.86, .5, WHEEL, 3.3, name="rimlip", density=9)
    g.ring((cx, cy, cz + o * 1.5), "z", 3.75, .36, 1.2, WHEEL.but(name="barrel", color=(140, 139, 132)), sides=14, name="barrel", skip=("up", "north", "south", "east", "west"))

    def holes(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        a = (np.arctan2(y, x) / (2 * math.pi) * 8) % 1 - .5
        return np.hypot(a * 2 * math.pi * 2.62 / 8, np.hypot(x, y) - 2.62) > .55

    def rings(q):
        r = np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy)
        return 1 - .18 * (np.abs(r - 1.85) < .14) - .12 * (r > 3.2) + .08 * ((r > 2.0) & (r < 2.2))
    disc(g, (cx, cy, zf), "z", 3.6, .3, WHEEL.but(name="disc", pattern=rings, alpha=holes), name="disc", density=9)
    g.cyl((cx, cy, zf + o * .25), "z", 1.8, .5, WHEEL, sides=8, name="hat")
    g.cyl((cx, cy, zf + o * .75), "z", .78, .8, M.STEEL, sides=8, name="hubcap")
    g.radial(c, "z", 5, lambda q: q.box((cx - .22, cy + 1.08, zf + o * .6 - .22), (cx + .22, cy + 1.52, zf + o * .6 + .22), M.DARKMETAL, name="nut", skip=("down",)))


# ---------------------------------------------------------------- suspension (left side, mirrored)

def coilover(v, tag, top, low, r, wire, turns, perch):
    """Shock<tag> turns about the top mount (body); its child Spring<tag> also squashes (shaft, coil, lower perch)."""
    d = (low - top) / np.linalg.norm(low - top)
    L = np.linalg.norm(low - top)
    g = link_group(v, "Shock" + tag, top, low)
    g.cyl(top, "x", r * .45, r * 1.7, M.DARKMETAL, sides=8, name="eye")
    g.tube(top + d * .3, top + d * L * .56, r * .56, M.DARKMETAL, sides=8, name="body")
    g.cyl(top + d * (perch - .25), d, r * 1.04, .5, M.DARKMETAL, sides=8, caps=False, name="collar")
    s = g.group("Spring" + tag, top + d * perch)
    s.R = g.R
    s.tube(top + d * L * .45, low - d * .2, r * .27, M.CHROME, sides=4, name="shaft")
    s.cyl(low - d * .75, d, r * 1.02, .42, M.DARKMETAL, sides=8, name="perch")
    s.coil(top + d * (perch + .1), low - d * .95, r * .88, wire, turns, YELLOW, segs=6, name="coil")


def arms(v, t, x, lo, up, foot):
    """Lower and upper A-arm of the corner t at axle x; foot = (x offset, h) of the shock's lower mount."""
    (lo_in, lo_out), (up_in, up_out) = lo, up
    g = link_group(v, "ArmLow" + t, lo_in, lo_out)
    for s in (-1, 1):
        a = lo_in + [s * 3.2, 0, 0]
        bars(g, [a, lo_out + [s * .5, .05, -.5]], .85, ARM, name="leg", ext=0)
        g.box(a - [.55, .5, .55], a + [.55, .5, .55], M.DARKMETAL, name="bush", skip=("up",))
    m = lo_in + (lo_out - lo_in) * .58
    g.beam(m - [1.6, 0, 0], m + [1.6, 0, 0], .9, .5, ARM, name="web")
    y = lo_in[1] + (lo_out[1] - lo_in[1]) * (foot[1] - (lo_in[2] - 8)) / (lo_out[2] - lo_in[2])
    bx(g, x + foot[0] - .7, x + foot[0] + .7, y - .3, y + .9, foot[1] - .6, foot[1] + .6, ARM, name="shockmount")
    g.box(lo_out - .5, lo_out + .5, M.STEEL, name="balljoint")
    g = link_group(v, "ArmUp" + t, up_in, up_out)
    for s in (-1, 1):
        a = up_in + [s * 2.3, 0, 0]
        bars(g, [a, up_out + [s * .4, 0, -.4]], .65, ARM, name="leg", ext=0)
        g.box(a - .45, a + .45, M.DARKMETAL, name="bush", skip=("down",))
    g.box(up_out - .42, up_out + .42, M.STEEL, name="balljoint")


def shaft(g, a, b):
    """Half shaft with rubber boots at both ends."""
    d = (b - a) / np.linalg.norm(b - a)
    g.tube(a, b, .38, M.DARKMETAL, sides=4, name="shaft")
    for q, r in ((a + d * .6, .85), (b - d * .6, .75)):
        g.cyl(q, d, r, 1.1, M.RUBBER.but(name="boot", pattern=lambda c: np.where((c.st[:, 0] / .37) % 1 < .4, .6, 1.2)), sides=8, caps=False, name="boot")


def front_corner(v):
    """The left front wheel with everything that moves; returns the joints' end points."""
    t = "FL"
    hub = P(FX, WY, WH)
    lo, up = (P(FX, 5.6, 2.4), P(FX, 4.8, 8.6)), (P(FX, 9.2, 3.1), P(FX, 8.3, 8.5))
    arms(v, t, FX, lo, up, (1.3, 6.1))
    s = v.group("Susp" + t, hub)
    kp = P(FX, WY, 8.7)
    k = s.group("Steer" + t, kp)
    bx(k, FX - .55, FX + .55, 4.4, 8.7, 8.2, 8.95, M.CASTALU, name="upright")
    k.cyl(P(FX, WY, 8.9), "z", 1.7, 1.1, M.CASTALU, sides=12, name="drum")
    k.beam(P(FX, 5.5, 8.4), P(FX + 2.5, 5.5, 8.0), .6, .6, M.CASTALU, name="steerarm")
    wheel(k.group("Wheel" + t, hub), tuple(hub))
    tie = P(FX + 2.2, 7.0, 2.6), P(FX + 2.5, 5.55, 8.0)
    g = link_group(v, "Tie" + t, *tie)
    g.tube(tie[0], tie[1], .25, M.STEEL, sides=4, name="tie")
    g.cyl(tie[0] + (tie[1] - tie[0]) * .16, tie[1] - tie[0], .52, 1.6, M.RUBBER, sides=8, caps=False, name="gaiter")
    g.box(tie[1] - .38, tie[1] + .38, M.STEEL, name="rodend")
    cv = P(FX - .3, 7.1, 2.2), P(FX - .05, WY, 8.4)
    shaft(link_group(v, "Cv" + t, *cv), *cv)
    top, low = P(FX + 1.5, 15.9, 5.5), P(FX + 1.3, 5.6, 6.1)
    coilover(v, t, top, low, 1.3, .52, 4, 1.2)
    return dict(lo=lo, up=up, tie=tie, cv=cv, shock=(top, low), kp=kp, perch=1.2)


def rear_corner(v):
    t = "RL"
    hub = P(RX, WY, WH)
    lo, up = (P(RX, 5.6, 2.4), P(RX, 4.8, 8.6)), (P(RX, 9.2, 3.1), P(RX, 8.3, 8.5))
    arms(v, t, RX, lo, up, (-1.6, 6.3))
    # parallel arms: the half shaft swings like the lower one, so it rides on it
    shaft(v.find("ArmLow" + t), P(RX + .3, 7.0, 2.2), P(RX, WY, 8.4))
    s = v.group("Susp" + t, hub)
    bx(s, RX - .6, RX + .6, 4.4, 8.7, 8.2, 8.95, M.CASTALU, name="upright")
    s.cyl(P(RX, WY, 8.9), "z", 1.8, 1.1, M.CASTALU, sides=12, name="drum")
    wheel(s.group("Wheel" + t, hub), tuple(hub))
    top, low = P(RX - 1.8, 14.9, 5.9), P(RX - 1.6, 5.6, 6.3)
    coilover(v, t, top, low, 1.35, .54, 3.5, 1.2)
    return dict(lo=lo, up=up, shock=(top, low), perch=1.2)


def pose(v, side, pts, travel):
    """Wheel travel d of one corner: arms, shock and links follow."""
    m = (lambda p: p) if side[1] == "L" else mir

    def f(d):
        z = -.5 * (d / travel) ** 2                # the wheel follows the arms' arc a little
        mv = np.array([0, d, z])
        out = {"Susp" + side: dict(off=(0, d, z if side[1] == "L" else -z))}
        for key, nm in (("lo", "ArmLow"), ("up", "ArmUp"), ("tie", "Tie"), ("cv", "Cv")):
            if key in pts:
                a, b = pts[key]
                out[nm + side] = link_pose(v.find(nm + side), m(a), m(b), m(a), m(b + mv))
        top, low = pts["shock"]
        a, b = pts["lo"]                           # the shock's foot rides on the lower arm
        low1 = low + mv * (low[2] - a[2]) / (b[2] - a[2])
        L0, L1, pe = np.linalg.norm(low - top), np.linalg.norm(low1 - top), pts["perch"]
        out["Shock" + side] = dict(rot=link_pose(v.find("Shock" + side), m(top), m(low), m(top), m(low1))["rot"])
        out["Spring" + side] = dict(stretch=(1, (L1 - pe) / (L0 - pe), 1))
        return out
    return f


def steer_anim(v, pts):
    """Knuckles, steering wheel and tie rods; the rack slides sideways under the tie rods."""
    keys = {}
    for f in range(0, 21, 2):
        s = (f - 10) / 10
        R = rot(0, LOCK * s, 0)
        e = {"SteerFL": dict(rot=(0, LOCK * s, 0)), "SteerFR": dict(rot=(0, LOCK * s, 0)), "SteeringWheel": dict(rot=(0, 0, 130 * s))}
        for side, m in (("FL", lambda p: p), ("FR", mir)):
            a, b, k = m(pts["tie"][0]), m(pts["tie"][1]), m(pts["kp"])
            b1 = k + R @ (b - k)
            e["Tie" + side] = link_pose(v.find("Tie" + side), a, b, a + np.array([0, 0, b1[2] - b[2]]), b1)
        keys[f] = e
    v.anim("steer", 21, keys)


# ---------------------------------------------------------------- chassis

def chassis(b):
    # ladder frame
    bx(b, -19.2, 37.0, 7.1, 8.5, 2.0, 3.1, SUB, sym=True, name="rail")
    for x in (-18.4, -5.0, 9.0, 19.6, 33.2):
        bx(b, x - .5, x + .5, 7.2, 8.4, -2.1, 2.1, SUB, name="crossmember")
    bx(b, -3.4, 15.4, 5.0, 5.45, -12.2, 12.2, SUB, name="floor", face_mats={"up": MAT_})
    for x in (FX, RX):
        for s in (-1, 1):                                       # arm brackets on the rails
            bx(b, x + s * 3.2 - .9, x + s * 3.2 + .9, 5.2, 7.2, 1.7, 2.6, SUB, sym=True, name="armtab", skip=("up",))
            bx(b, x + s * 2.3 - .6, x + s * 2.3 + .6, 8.4, 9.6, 2.3, 2.8, SUB, sym=True, name="armtab", skip=("up",))
        bx(b, x - 1.9, x + 1.9, 5.3, 8.6, -1.6, 1.6, M.CASTALU, name="diff")
    plate(b, P(-16.0, 5.0, -2.6), P(-18.8, 6.8, -2.6), P(-16.0, 5.0, 2.6), .3, M.ALU, out=(-1, -1, 0), name="skid")
    plate(b, P(-16.1, 5.0, -2.6), P(-3.4, 5.0, -2.6), P(-16.1, 5.0, 2.6), .3, M.ALU, out=(0, -1, 0), name="skid")
    # shock towers
    for x in (FX - 2.2, FX + 4.4):
        bars(b, [P(x, 8.3, 2.7), P(x * .5 + FX * .5, 16.0, 4.5)], .7, SUB, sym=True, name="tower", ext=0)
    bx(b, FX - 1.6, FX + 3.0, 15.5, 16.4, 3.9, 4.8, SUB, sym=True, name="towertop")
    for x in (FX + .3, FX + 2.5):
        bx(b, x, x + .22, 15.2, 16.6, 4.7, 6.2, SUB, sym=True, name="shocktab", skip=("down",))
    b.tube(P(FX + 2.2, 7.0, -2.6), P(FX + 2.2, 7.0, 2.6), .5, M.ALU, sides=4, name="rack")
    b.tube(P(FX + 1.9, 6.6, 0), P(RX - 1.9, 6.6, 0), .45, M.STEEL, sides=8, name="propshaft")
    for x in (RX - 4.0, RX + .4):
        bars(b, [P(x, 8.3, 2.7), P(x, 14.9, 4.8)], .7, SUB, sym=True, name="tower", ext=0)
    bx(b, RX - 4.5, RX + 2.2, 14.2, 15.1, 4.2, 5.1, SUB, sym=True, name="towertop")
    for x in (RX - 3.1, RX - .75):
        bx(b, x, x + .22, 14.2, 15.5, 5.0, 6.6, SUB, sym=True, name="shocktab", skip=("down",))


# ---------------------------------------------------------------- nose

def _lens(cy, ch, r, on=False):
    """Round fluted halogen lens."""
    def f(c):
        y, z = c.P[:, 1] - cy, np.abs(c.P[:, 2] - 8) - ch
        q = np.hypot(y, z) / r
        a = 1.06 - .42 * M.smooth(q, .35, 1.0) - .10 * ((z / .42) % 1 < .3) - .08 * (np.abs(y) < .14)
        a = np.where(q < .26, 1.16, a)
        return .64 + .42 * a if on else a
    return f


def flap(b, x, y0, y1, h0, h1, text=None):
    """Rubber mud flap with a steel clamp on top."""
    m = M.RUBBER.but(name="flap", dirt=1.5, color=(40, 40, 43))
    if text:
        hit = [east(text, y0 + 3.1, .27, s * (h0 + h1) / 2) for s in (1, -1)]
        m = m.but(name="flaptext", asym=True, pattern=over((lambda c: (hit[0](c) | hit[1](c)) & (c.n[0] > .5), (204, 204, 198))))
    bx(b, x, x + .28, y0, y1, h0, h1, m, sym=True, name="mudflap", density=7 if text else None)
    bx(b, x - .1, x + .42, y1 - .6, y1 + .1, h0 - .1, h1 + .1, M.STEEL, sym=True, name="flapclamp")


def nose(b, on):
    # bonnet: flat with a pressed centre, square shoulders falling straight to the fenders
    V = []
    for x, y in ((-4.2, 20.2), (-12.0, 19.75), (-18.5, 19.2), (-19.45, 18.3)):
        half = [(7.7, 17.0), (7.6, y - .75), (6.9, y), (4.3, y), (3.6, y + .38 * (x > -19))]
        V += [P(x, yy, h) for h, yy in half] + [P(x, yy, -h) for h, yy in half[::-1]]
    hood = paint("hood", asym=True, graphics=slot(M.lettering("FALX", (-9.3, 18.2), .3), 2))
    K.skin(b, V, K.grid(4, 10), hood, out=lambda c: (-.3 if c[0] < -18.6 else 0, .6, (c[2] - 8) * .12), back=DARK, name="hood", density=6, crease=10)
    for x in (-16.6, -5.6):                                     # rubber bonnet latches
        bx(b, x - .35, x + .35, 17.2, 19.0, 7.6, 7.95, M.RUBBER, sym=True, name="latch")
        bx(b, x - .6, x + .6, 18.5, 18.9, 7.7, 8.15, M.RUBBER, sym=True, name="latchT")
    for k in range(5):                                          # louvres
        x = -14.9 + k * 1.15
        y = 19.75 + (x + 12) * .06
        plate(b, P(x, y + .05, 4.8), P(x + .8, y + .35, 4.8), P(x, y + .05, 6.5), .3, paint("louvre"), under=DARK, sym=True, name="louvre", skip=("down", "west"))
    # flat fenders with a square cut-out, black rubber lip
    o, yt = 13.1, 17.2
    V = [p for x in (-3.8, -18.6) for p in (P(x, yt, 7.5), P(x, yt, 12.5), P(x, yt - .6, o), P(x, 16.0, o))]
    V += [P(-19.3, yt - .7, 7.5), P(-19.3, yt - .7, 12.4), P(-19.3, yt - .9, 12.9), P(-19.3, 16.0, o - .05)]
    K.skin(b, V, K.grid(3, 4), BODY, out=lambda c: (-.4 if c[0] < -18.6 else 0, 1, .6), back=DARK, sym=True, name="fender", crease=10)
    for q in ([(-19.35, 16.1), (-15.6, 16.1), (-18.25, 12.6), (-19.35, 12.6)], [(-19.35, 12.7), (-18.25, 12.7), (-18.45, 10.4), (-19.35, 10.4)],
              [(-3.7, 16.1), (-6.9, 16.1), (-4.35, 12.6), (-3.7, 12.6)], [(-3.7, 12.7), (-4.35, 12.7), (-4.2, 5.4), (-3.7, 5.4)]):
        K.poly(b, [P(x, y, o) for x, y in q], BODY, out=(0, 0, 1), back=DARK, sym=True, rim=False, name="fenderside")
    lip = [P(-18.5, 10.4, 13.3), P(-18.3, 12.6, 13.3), P(-15.6, 15.95, 13.3), P(-6.9, 15.95, 13.3), P(-4.3, 12.6, 13.3), P(-4.2, 6.2, 13.3)]
    bars(b, lip, 1.2, BLK, name="archlip", sym=True, h=.5, ext=.2)
    bx(b, -19.0, -4.0, 16.45, 16.7, 5.2, 12.9, DARK, sym=True, name="fenderliner")
    # wheel wells: closed fore and aft, open in the middle where the shock works in front of the engine bay
    bx(b, -18.4, -14.2, 9.6, 17.2, 5.1, 5.45, DARK, sym=True, name="innerwell")
    bx(b, -6.6, -4.0, 9.6, 17.2, 5.1, 5.45, DARK, sym=True, name="innerwell")
    bx(b, -18.7, -4.0, 9.8, 18.4, -3.5, 3.5, DARK, name="enginebay")
    bx(b, -19.15, -18.5, 16.0, 16.62, 12.2, 12.88, BODY, sym=True, name="fendercorner")
    # face: lamp panels, header with the name, grille of plain bars
    cy, ch, r = 13.5, 10.25, 2.15
    bx(b, -19.45, -18.75, 10.4, 16.5, 7.4, 13.0, BODY, sym=True, name="lamppanel", face_mats={"east": DARK, "down": DARK})
    bx(b, -19.55, -19.4, 10.9, 16.1, 7.85, 12.65, paint("lampplate", "secondary"), sym=True, name="lampplate")
    b.cyl(P(-19.75, cy, ch), "x", r + .42, .8, M.BLACKMETAL, sides=12, sym=True, name="bezel")
    b.cyl(P(-19.95, cy, ch), "x", r + .2, .6, M.CHROME, sides=12, sym=True, name="lamprim")
    for s in (-1, 1):
        disc(b, P(-20.15, cy, s * ch), "x", r, .3, M.LAMP.but(name="halogen", pattern=_lens(cy, ch, r)), name="lens", density=7)
        disc(on, P(-20.3, cy, s * ch), "x", r, .14, M.LAMP_ON.but(name="halogenon", pattern=_lens(cy, ch, r, True)), name="lenson", density=7)
    for h in (8.45, 12.05):
        bx(b, -19.75, -19.5, 10.95, 11.6, h - .5, h + .5, M.INDICATOR, sym=True, name="indicator")
    bx(b, -19.5, -18.8, 16.0, 18.3, -7.4, 7.4, paint("header", asym=True, graphics=slot(west("FALX", 17.95, .30), 2), density=8), name="header")
    bx(b, -19.5, -18.8, 9.6, 10.6, -7.4, 7.4, BODY, name="chin")
    bx(b, -18.9, -18.6, 10.4, 16.2, -7.4, 7.4, M.Mat("core", (34, 35, 38), pattern=M.fins(.5, .45, 1, .55), grain=.06), name="radiator")
    for k in range(5):
        bx(b, -19.45, -18.95, 11.0 + k * 1.02, 11.45 + k * 1.02, -7.3, 7.3, GRILLE, name="grillebar")
    bx(b, -19.4, -19.0, 10.5, 16.1, 2.25, 2.75, GRILLE, sym=True, name="grillepost")
    # firewall, scuttle and splash plates
    bx(b, -3.9, -3.4, 5.0, 20.0, -12.5, 12.5, BODY, name="firewall", face_mats={"east": DARK})
    bx(b, -4.02, -3.85, 5.0, 16.9, -13.0, 13.0, DARK, name="splash")
    bx(b, -4.4, -2.3, 19.4, 20.4, -12.7, 12.7, BODY, name="scuttle")
    bx(b, -4.2, -3.6, 20.35, 20.5, 1.5, 10.5, BLK.but(name="cowlvent", pattern=M.fins(.7, .5, 2, .4)), sym=True, name="cowlvent")
    bx(b, -4.0, -2.7, 5.0, 19.6, 12.3, 13.1, BODY, sym=True, name="cowlside")
    flap(b, -3.75, 1.7, 5.6, 8.6, 12.9)


def guard(b):
    """Bumper beam, winch, brush guard."""
    bx(b, -21.8, -20.3, 7.6, 9.9, -10.4, 10.4, GUARD, name="bumper")
    plate(b, P(-21.8, 9.9, 10.3), P(-21.8, 7.6, 10.3), P(-20.2, 9.9, 13.2), .6, GUARD, out=(-1, 0, .5), sym=True, name="bumperend")
    bx(b, -21.86, -21.7, 7.9, 9.6, 7.4, 10.2, HAZARD, sym=True, name="hazard")
    bx(b, -20.5, -18.8, 7.3, 8.7, 1.9, 3.2, SUB, sym=True, name="bracket")
    bx(b, -20.5, -19.2, 8.9, 10.2, 6.0, 7.2, SUB, sym=True, name="bracket")
    # winch on the beam, fairlead and hook in front
    rope = M.CHAIN.but(name="rope", color=(112, 112, 116), pattern=lambda c: np.where((c.P[:, 2] / .4) % 1 < .5, .62, 1.2))
    bx(b, -21.7, -20.0, 9.85, 10.15, -3.6, 3.6, M.STEEL, name="winchplate")
    b.cyl(P(-20.8, 11.1, -.1), "z", .9, 3.4, rope, sides=12, name="drum")
    b.cyl(P(-20.8, 11.1, -2.5), "z", 1.15, 1.9, M.DARKMETAL, sides=12, name="winchmotor")
    b.cyl(P(-20.8, 11.1, 2.3), "z", 1.15, 1.5, YELLOW, sides=12, name="winchgear")
    b.cyl(P(-20.8, 11.1, 3.2), "z", .5, .5, M.STEEL, sides=8, name="winchcap")
    bx(b, -22.05, -21.75, 8.0, 9.5, -1.9, 1.9, M.ALU, name="fairlead")
    bx(b, -22.1, -21.8, 8.45, 9.05, -1.2, 1.2, BORE, name="fairslot")
    b.beam(P(-22.0, 8.75, .2), P(-22.5, 8.3, .2), .3, .3, rope, name="cable")
    for p, q in ((P(-22.5, 8.6, .2), P(-22.45, 7.4, .2)), (P(-22.45, 7.4, .2), P(-22.45, 6.9, -.5)), (P(-22.45, 6.9, -.5), P(-22.45, 7.3, -1.0))):
        b.beam(p, q, .45, .42, RED, name="hook", ext=.12)
    for s in (-1, 1):                                           # tow eyes
        b.ring(P(-22.2, 8.5, s * 5.4), "z", .85, .36, .4, RED, sides=6, name="toweye")
    # brush guard: square tube, uprights in front of the grille, a hoop round each lamp
    x = -21.1
    bars(b, [P(x, 9.8, 4.7), P(x, 18.2, 4.7), P(x + .55, 19.5, 4.7)], .85, GUARD, sym=True, name="upright", ext=.1)
    bars(b, [P(x + .55, 19.3, -4.7), P(x + .55, 19.3, 4.7)], .85, GUARD, name="topbar", ext=.43)
    bars(b, [P(x, 14.3, -4.7), P(x, 14.3, 4.7)], .6, GUARD, name="midbar", ext=0)
    bars(b, [P(x, 16.9, 4.7), P(x, 16.9, 11.6), P(x + .5, 15.6, 13.0), P(x + .5, 10.9, 13.0), P(x + .2, 9.6, 12.0)], .7, GUARD, sym=True, name="hoop", ext=.25)
    for y in (11.9, 15.1):
        bars(b, [P(x, y, 4.7), P(x + .3, y, 13.0)], .45, GUARD, sym=True, name="lampbar", ext=0)


# ---------------------------------------------------------------- cab

A0, A1 = P(-3.1, 18.9, 12.3), P(-1.6, 30.4, 11.9)
B0, B1 = P(14.6, 5.2, 12.4), P(14.6, 30.4, 11.9)


def _flood(c):
    s, t = c.st[:, 0] / c.size[0], c.st[:, 1] / c.size[1]
    return 1.06 - .4 * M.smooth(np.maximum(np.abs(s - .5), np.abs(t - .5)) * 2, .4, 1.0) - .1 * ((s * 6) % 1 < .25)


def _pane(c):
    """Big clear pane: a few short glints in two opposite corners, nothing in the line of sight."""
    y, h = c.P[:, 1], c.P[:, 2] - 8
    k = h + 1.15 * y
    g = np.zeros(len(y), bool)
    for at, w in ((41.5, .38), (42.5, .14), (18.6, .42), (19.8, .15)):
        g |= np.abs(k - at) < w
    return g


def cab(b, on):
    w = 1.25
    bars(b, [P(-3.1, 6.0, 12.3), A0, A1, B1], w, ROPS, sym=True, name="rops", ext=.3)
    bars(b, [B0, B1], w, ROPS, sym=True, name="rops", ext=.3)
    bars(b, [mir(A1), A1], w, ROPS, name="header", ext=0)
    bars(b, [mir(B1), B1], w, ROPS, name="header", ext=0)
    for p, q in (((-1.5, 27.6), (1.6, 30.2)), ((14.6, 26.6), (11.0, 30.2))):
        bars(b, [P(*p, 12.0), P(*q, 12.0)], .8, ROPS, sym=True, name="kneebrace", ext=.1)
    # rear wall and headache rack
    bx(b, 14.9, 15.4, 5.4, 19.6, -12.0, 12.0, BODY, name="rearwall", face_mats={"west": DARK})
    bars(b, [P(14.9, 19.9, -12), P(14.9, 19.9, 12)], .9, ROPS, name="rackbar", ext=0)
    for y in (22.5, 25.1, 27.7):
        bars(b, [P(14.8, y, -12), P(14.8, y, 12)], .5, ROPS, name="rackbar", ext=0)
    bars(b, [P(14.9, 19.9, 4.0), P(14.9, 30.4, 4.0)], .6, ROPS, sym=True, name="rackpost", ext=0)
    # windscreen: one flat pane in a rubber frame that hinges on the scuttle
    a, e = P(-3.35, 20.45, 0), P(-1.85, 29.7, 0)
    pane = M.GLASS.but(name="pane", color=(196, 214, 224), alpha=_pane)
    plate(b, a + [0, 0, -11.5], e + [0, 0, -11.5], a + [0, 0, 11.5], .14, pane, out=(-1, 0, 0), under=pane, name="windscreen", density=5)
    for p in (a, e):
        b.beam(p + [0, 0, -11.6], p + [0, 0, 11.6], .5, .5, BLK, name="screenframe")
    b.beam(a + [0, 0, 11.4], e + [0, 0, 11.4], .5, .5, BLK, sym=True, name="screenframe")
    for h in (-7, 0, 7):
        bx(b, -3.9, -3.1, 20.3, 20.9, h - .6, h + .6, M.DARKMETAL, name="screenhinge")
    bx(b, -2.7, -2.0, 29.3, 30.0, 9.5, 10.5, M.STEEL, sym=True, name="screenclamp")
    b.beam(P(-3.78, 20.9, 3.2), P(-2.63, 27.4, 6.6), .22, .22, BLK, name="wiperarm")
    b.beam(P(-3.41, 22.6, 4.0), P(-2.46, 28.6, 7.4), .2, .35, BLK, name="wiper")
    # roof: pressed steel sheet, stepped edge, three ribs
    roof = paint("roof", "secondary", density=5)
    bx(b, -3.9, 15.7, 30.75, 31.35, -13.3, 13.3, roof, name="roof", face_mats={"down": M.PLASTIC_GREY.but(name="roofliner")})
    bx(b, -3.4, 15.2, 31.3, 31.65, -12.8, 12.8, roof, name="roof")
    for h in (-8.4, 0, 8.4):
        bx(b, -1.6, 13.4, 31.6, 31.88, h - 1.9, h + 1.9, paint("roofrib", "secondary"), name="roofrib")
    # work lamps on the rear edge, beacon
    for h in (-5.2, 5.2):
        C.lamp(b, on, P(16.35, 30.3, h), 2.6, 1.7, depth=.9, face="east", rot_=(0, 0, -14), lens=M.LAMP.but(name="work", pattern=_flood), lens_on=M.LAMP_ON.but(name="workon", pattern=M.lit(_flood)))
        bx(b, 15.2, 15.8, 30.2, 31.0, h - .9, h + .9, M.DARKMETAL, name="workbracket")
    b.cyl(P(12.6, 31.95, 9.6), "y", 1.15, .5, M.BLACKMETAL, sides=12, name="beaconbase")
    b.cyl(P(12.6, 32.45, 9.6), "y", .9, .75, M.Mat("beacon", (236, 132, 24), pattern=lambda c: 1.1 - .35 * ((c.P[:, 1] / .36) % 1 < .4), edge=.12, ao=.3, dirt=.2), sides=12, name="beacon")
    # mirrors
    b.beam(P(-2.6, 23.0, 12.8), P(-3.0, 23.3, 14.0), .35, .35, BLK, sym=True, name="mirrorarm")
    b.beam(P(-2.2, 26.0, 12.6), P(-3.0, 25.6, 14.0), .35, .35, BLK, sym=True, name="mirrorarm")
    bx(b, -3.4, -2.75, 22.6, 26.4, 13.1, 15.0, BLK, sym=True, name="mirror")
    bx(b, -2.8, -2.65, 22.85, 26.15, 13.3, 14.8, M.MIRROR, sym=True, name="mirrorglass")


def door(b):
    """Steel half doors: a pressed frame round a sunk panel with the number."""
    x0, x1, y0, y1, o = -2.4, 13.7, 6.4, 16.8, 13.1
    num = paint("doorpanel", asym=True, graphics=slot(M.lettering("42", (5.6, 12.1), .78), 2), density=6)
    bx(b, x0 + .5, x1 - .5, y0 + .5, y1 - .5, 12.3, o - .28, num, sym=True, name="doorpanel", face_mats={"north": DARK})
    for a in ((x0, x1, y1 - 1.5, y1), (x0, x1, y0, y0 + 1.6), (x0, x0 + 1.5, y0 + 1.5, y1 - 1.4), (x1 - 1.5, x1, y0 + 1.5, y1 - 1.4)):
        bx(b, *a, 12.25, o, BODY, sym=True, name="doorframe")
    bx(b, x0 + .02, x1 - .02, y0 + .35, y0 + 1.2, 12.5, o + .06, TWO, sym=True, name="doorband")
    bx(b, x0 - .05, x1 + .05, y1 - .1, y1 + .45, 12.1, o + .12, BLK, sym=True, name="doorcap")
    bx(b, 11.2, 13.1, 15.65, 16.15, o, o + .35, M.DARKMETAL, sym=True, name="handle")
    for y in (8.6, 14.4):
        bx(b, -3.2, -1.6, y - .45, y + .45, o - .1, o + .3, M.DARKMETAL, sym=True, name="hinge")
    bx(b, 13.75, 15.5, 5.0, 19.6, 12.5, o, BODY, sym=True, name="cabcorner")
    # sill and step
    bx(b, -3.9, 15.5, 5.0, 6.35, 12.0, 12.95, SUB, sym=True, name="sill")
    bx(b, -2.2, 13.6, 4.5, 5.0, 11.6, 14.0, SUB, sym=True, name="step", face_mats={"up": CHEQ})
    for x in (-1.0, 12.2):
        bx(b, x - .4, x + .4, 4.6, 5.3, 10.0, 12.2, SUB, sym=True, name="stepbracket")
    bars(b, [P(-2.9, 19.8, 12.9), P(-2.6, 20.0, 13.4), P(-2.1, 22.2, 13.3), P(-2.4, 22.4, 12.6)], .35, BLK, sym=True, name="grabhandle", ext=.1)


def _dial(red):
    def f(c):
        s, t = c.st[:, 0] / c.size[0] - .5, c.st[:, 1] / c.size[1] - .5
        r, a = np.hypot(s, t) * 2, np.degrees(np.arctan2(t, s))
        o = np.tile(np.array([22.0, 23, 26]), (len(s), 1))
        o[(r > .66) & (r < .9) & ((a / 30) % 1 < .4) & ~((a > 50) & (a < 130))] = (226, 224, 210)
        o[(np.abs(s * .5 + t * .87) < .055) & (r < .7) & (s * .87 - t * .5 < .1)] = red
        o[r > .93] = (150, 152, 156)
        return o
    return f


def cockpit(b, v):
    lcd = dict(grain=0, mottle=0, edge=0, dirt=0)
    # dash: padded top, flat painted steel face, instruments in a plain box, parcel shelf
    bx(b, -3.5, -1.9, 18.6, 19.6, -12.0, 12.0, VINYLD, name="dashpad")
    b.cyl(P(-1.9, 19.1, 0), "z", .5, 23.9, PIPING, sides=8, name="dashroll")
    bx(b, -3.5, -2.2, 14.6, 18.7, -11.9, 11.9, BODY, name="dash")
    bx(b, -3.5, -1.7, 14.2, 14.7, -11.9, 11.9, BLK, name="dashlip")
    d = DRIVER
    bx(b, -2.4, -1.75, 15.6, 18.6, d - 3.6, d + 3.6, BLK, name="panel")
    for k, (h, y, r, red) in enumerate(((d - 1.1, 17.2, 1.2, (236, 90, 40)), (d + 1.5, 17.3, .8, (236, 90, 40)), (d + 3.0, 17.3, .55, (90, 200, 110)))):
        disc(b, P(-1.72, y, h), "x", r, .16, M.Mat("dial%d" % k, (24, 25, 28), pattern=_dial(red), ao=.2, glow=40, **lcd), name="dial", density=9)
    bx(b, -2.3, -1.95, 16.3, 17.7, -2.4, 2.4, BLK, name="switchplate")
    for k in range(5):
        h = -1.9 + k * .95
        b.beam(P(-2.0, 17.0, h), P(-1.5, 17.0 + (.3 if k % 2 else -.3), h), .22, .22, M.CHROME, name="switch")
    b.cyl(P(-2.0, 15.5, -1.2), "x", .4, .5, M.CHROME, sides=8, name="ignition")
    b.cyl(P(-2.0, 15.5, .5), "x", .45, .6, RED, sides=8, name="pull")
    # passenger: glove box lid, grab bar where the hands rest, a folded map on the dash
    bx(b, -2.25, -2.0, 15.1, 18.2, -10.6, -3.4, paint("glove", "secondary"), name="glovebox")
    bx(b, -2.05, -1.75, 17.5, 17.9, -7.6, -6.4, M.DARKMETAL, name="glovelatch")
    hx, hy = HAND
    b.tube(P(hx - .1, hy, -d - 3.2), P(hx - .1, hy, -d + 3.2), .45, M.GRIP, sides=8, name="grabbar")
    for e in (-1, 1):
        b.tube(P(hx - .1, hy, -d + e * 3.2), P(-2.0, hy - .4, -d + e * 3.2), .4, ROPS, sides=4, name="grabstem", ext=.2)
    plate(b, P(-3.2, 19.85, -8.2), P(-1.5, 19.75, -8.2), P(-3.2, 19.85, -4.4), .16,
          M.Mat("map", (214, 204, 172), pattern=lambda c: 1 - .25 * (M.vnoise(c.P, 1.0, 3) > .62) - .15 * (np.abs(c.P[:, 2] - 1.7) < .1), **lcd), name="map")
    # steering wheel: big and thin, spins about its column (local z)
    q = v.group("SteeringWheel", P(hx - .35, hy + .05, d), rest=(-90, 62, 0))
    ax, c = q.R @ np.array([0, 0, 1.0]), q.pivot
    q.ring(c, ax, 3.3, .5, .55, M.GRIP.but(name="wheelrim", pattern=None, color=(36, 36, 40)), sides=14, name="rim")
    up, side = np.array([-ax[1], ax[0], 0]), np.array([0, 0, 1.0])
    for k in (-side, side, -up):
        q.beam(c + k * .5 - ax * .3, c + k * 2.95, .7, .24, M.STEEL, up=ax, name="spoke")
    q.cyl(c - ax * .2, ax, 1.0, .5, BLK, sides=12, name="boss")
    q.cyl(c + ax * .1, ax, .65, .2, paint("horn", dirt=0), sides=8, name="horn")
    b.tube(c - ax * .3, c - ax * 2.4, .45, M.DARKMETAL, sides=8, name="column")
    b.beam(c - ax * 1.2 + side * .4, c - ax * 1.0 + side * 2.3 + up * .4, .22, .22, M.DARKMETAL, name="stalk")
    for h, w in ((d - 2.2, 1.2), (d + .1, 1.2), (d + 2.2, .9)):
        b.beam(P(-2.6, 11.5, h), P(-.6, 7.8, h), .35, .35, M.DARKMETAL, name="pedalarm")
        b.beam(P(-1.0, 8.4, h), P(-.2, 6.8, h), w, .3, M.RUBBER, up=(1, .6, 0), name="pedal")
    # tunnel with two levers
    bx(b, -3.4, 3.6, 5.4, 8.6, -1.3, 1.3, SUB, name="tunnel")
    b.beam(P(1.6, 8.4, .5), P(.4, 14.2, .7), .34, .34, M.CHROME, up=(1, 0, 0), name="shifter")
    b.cyl(P(.35, 14.5, .7), "y", .62, 1.1, BLK, sides=8, name="knob")
    b.cyl(P(1.6, 8.8, .5), "y", .9, .8, M.RUBBER, sides=8, name="gaiter")
    b.beam(P(2.7, 8.4, -.6), P(1.7, 12.4, -.6), .34, .5, YELLOW, up=(1, 0, 0), name="dumplever")
    b.beam(P(1.75, 12.2, -.6), P(1.5, 13.4, -.6), .5, .62, M.RUBBER, up=(1, 0, 0), name="dumpgrip")


def bench(b):
    """Bench seat with two places on a steel box."""
    bx(b, 4.2, 14.6, 5.4, 10.8, -11.4, 11.4, SUB, name="seatbox")
    flank = {f: VINYL.but(name="vinylside", pattern=None, color=(90, 58, 36)) for f in ("north", "south", "east", "west", "down")}
    for s in (-1, 1):
        bx(b, 4.0, 4.25, 6.3, 9.8, s * 6 - 4.3, s * 6 + 4.3, BODY, name="seatboxdoor")
        bx(b, 3.85, 4.05, 8.9, 9.3, s * 6 - .7, s * 6 + .7, M.STEEL, name="boxlatch")
        m, w = s * 5.95, 11.7
        b.beam(P(12.9, 11.6, m), P(3.6, 11.9, m), w, 1.9, VINYL, name="cushion", face_mats=flank)
        b.beam(P(3.75, 11.8, m), P(3.2, 11.6, m), w - .1, 1.4, PIPING, name="cushionroll")
        b.beam(P(12.9, 12.4, m), P(13.5, 22.6, m), w, 1.5, VINYL, up=(-1, 0, 0), name="back", face_mats=flank)
        b.beam(P(13.3, 22.3, m), P(13.55, 23.2, m), w - .1, 1.1, PIPING, up=(-1, 0, 0), name="backroll")
        for k in (2.2, 5.95, 9.7):                              # sunk pleats
            b.beam(P(12.12, 13.2, s * k), P(12.7, 22.0, s * k), .3, .12, PIPING, up=(-1, 0, 0), name="pleat", skip=("down", "north", "south"))
            b.beam(P(11.6, 12.62, s * k), P(4.2, 12.86, s * k), .3, .12, PIPING, name="pleat", skip=("down", "north", "south"))
        bx(b, 13.3, 14.2, 24.3, 28.2, s * 6.1 - 2.1, s * 6.1 + 2.1, VINYL, name="headrest", face_mats=flank | {"west": VINYL})
        for k in (-1.2, 1.2):
            bx(b, 13.65, 13.95, 22.8, 24.5, s * 6.1 + k - .15, s * 6.1 + k + .15, M.CHROME, name="reststem")
        b.beam(P(12.0, 12.9, s * 10.6), P(12.6, 23.0, s * 11.3), .9, .2, BELT, up=(-1, 0, 0), name="shoulderbelt")
        bx(b, 11.6, 12.3, 12.6, 13.6, s * 1.3 - .4, s * 1.3 + .4, RED, name="buckle")


# ---------------------------------------------------------------- dump bed

def bed(b):
    o = BH
    side = paint("bedside", density=5)
    bx(b, BX0, BX1, FLOOR - .6, FLOOR, -o + .3, o - .3, BEDIN, name="bedfloor", face_mats={"down": SUB})
    for h in np.arange(-10.5, 10.6, 3.0):
        bx(b, BX0 + .5, BX1 - .6, FLOOR - .05, FLOOR + .28, h - .55, h + .55, BEDIN, name="floorrib")
    bx(b, BX0, BX1, 15.0, 22.8, o - .6, o, side, sym=True, name="bedside", face_mats={"north": BEDIN})
    bx(b, BX0 - .1, BX1, 14.5, 15.5, o - .4, o + .4, BODY, sym=True, name="bedsill")
    xs = np.linspace(BX0 + .55, BX1 - .55, 7)
    for x in xs:
        bx(b, x - .55, x + .55, 15.4, 22.7, o - .1, o + .42, BODY, sym=True, name="stake")
        bx(b, x - .42, x + .42, 23.25, 23.36, o - .68, o + .12, BORE, sym=True, name="pocket", skip=("down", "north", "south", "east", "west"))
    for x0, x1 in zip(xs[:-1], xs[1:]):                         # pressed panels between the stakes, inside ribs
        bx(b, x0 + 1.15, x1 - 1.15, 16.5, 21.7, o - .05, o + .16, side, sym=True, name="press")
        m = (x0 + x1) / 2
        bx(b, m - .3, m + .3, FLOOR, 22.6, o - .85, o - .55, BEDIN, sym=True, name="innerrib")
    bx(b, BX0 - .1, BX1 + .1, 22.6, 23.3, o - 1.0, o + .5, TWO, sym=True, name="bedrail")
    # headboard, higher than the sides
    bx(b, BX0, BX0 + .6, 15.0, 24.4, -o + .1, o - .1, BODY, name="headboard", face_mats={"east": BEDIN})
    bx(b, BX0 - .15, BX0 + .85, 24.2, 25.0, -o + .05, o - .05, TWO, name="headrail")
    for h in (-9, -4.5, 0, 4.5, 9):
        bx(b, BX0 + .5, BX0 + .95, FLOOR, 24.3, h - .5, h + .5, BEDIN, name="headrib")
    for x in (21.5, 33.5):                                      # lashing rings
        bx(b, x - .7, x + .7, FLOOR + .2, FLOOR + .42, 5.6, 6.9, M.DARKMETAL, sym=True, name="lashplate")
        bx(b, x - .45, x + .45, FLOOR + .35, FLOOR + .95, 6.1, 6.4, M.STEEL, sym=True, name="lashring")
    # tailgate: pressed frame, the name, latches, bottom hinges
    gate = paint("gate", asym=True, graphics=slot(east("FALX", 21.1, .78), 2), density=6)
    bx(b, BX1 - .6, BX1 - .15, 15.3, 22.6, -11.9, 11.9, gate, name="gate", face_mats={"west": BEDIN})
    for a in ((15.2, 16.4, -11.95, 11.95), (21.9, 22.75, -11.95, 11.95), (16.3, 22.0, -11.95, -10.6), (16.3, 22.0, 10.6, 11.95)):
        bx(b, BX1 - .5, BX1 + .18, *a, BODY, name="gateframe")
    bx(b, BX1 - .7, BX1 + .28, 22.6, 23.15, -11.9, 11.9, TWO, name="gaterail")
    for h in (-7.5, 0, 7.5):
        bx(b, BX1 - .1, BX1 + .45, 14.5, 15.7, h - .8, h + .8, M.DARKMETAL, name="gatehinge")
    bx(b, BX1 - .9, BX1 + .25, 14.6, 23.4, 12.0, o + .55, BODY, sym=True, name="corner")
    bx(b, BX1 + .15, BX1 + .55, 20.9, 22.0, 10.9, 13.2, M.STEEL, sym=True, name="latch")
    b.beam(P(BX1 + .5, 21.5, 11.3), P(BX1 + .65, 19.3, 11.1), .5, .35, M.STEEL, up=(1, 0, 0), sym=True, name="latchlever")
    bx(b, BX1 + .15, BX1 + .4, 17.2, 18.8, 12.3, 13.3, RED.but(name="reflector", edge=0), sym=True, name="reflector")
    # underneath: cross beams, sub-frame, tipping ram, rear hinge
    for x in (18.6, 22.6, 30.2, 34.2):
        bx(b, x - .45, x + .45, 15.1, 16.1, -12.2, 12.2, SUB, name="bedbeam")
    bx(b, BX0 + .4, BX1 - .5, 15.0, 16.0, 2.7, 3.7, SUB, sym=True, name="bedrunner")
    bx(b, 35.6, 36.8, 8.4, 15.4, 2.4, 3.4, SUB, sym=True, name="hingepost")
    b.cyl(P(36.2, 14.9, 0), "z", .65, 8.4, M.STEEL, sides=4, name="hingepin")
    d0, d1 = P(23.5, 9.0, 0), P(32.6, 15.2, 0)
    b.tube(d0, d0 + (d1 - d0) * .62, .95, YELLOW, sides=8, name="ram")
    b.tube(d0 + (d1 - d0) * .6, d1, .5, M.CHROME, sides=8, name="ramrod")
    b.cyl(d1, "z", .7, 2.2, M.DARKMETAL, sides=8, name="rameye")
    flap(b, 33.7, 3.2, 14.6, 8.1, 12.9, "FALX")


def stern(b, on, brake):
    """Rear beam with the lamps and the hitch."""
    bx(b, 36.4, 37.8, 8.0, 10.2, -12.0, 12.0, GUARD, name="rearbeam")
    bx(b, 37.7, 37.88, 8.3, 9.9, 3.6, 6.8, HAZARD, sym=True, name="hazard")
    bx(b, 36.6, 37.4, 10.1, 14.8, 11.0, 11.9, SUB, sym=True, name="lamppost")
    bx(b, 36.8, 37.7, 10.5, 14.2, 7.3, 11.9, BLK, sym=True, name="lampbox")
    for grp, m, e in ((b, M.TAIL.but(name="tailred", color=(190, 30, 26), ao=.2), 0), (on, M.TAIL_ON, .1)):
        bx(grp, 37.6 + e * 2, 37.85 + e, 10.8, 13.9, 9.9, 11.6, m, sym=True, name="tail")
    bx(b, 37.6, 37.85, 12.4, 13.9, 7.6, 9.6, M.TAIL, sym=True, name="brakelens")
    bx(brake, 37.87, 37.97, 12.4, 13.9, 7.6, 9.6, M.BRAKE_ON, sym=True, name="brakeon")
    bx(b, 37.6, 37.85, 10.8, 12.1, 7.6, 9.6, M.INDICATOR, sym=True, name="indicator")
    num = M.WHITE.but(name="plate", asym=True, pattern=over((east("42", 13.3, .42), (34, 35, 40)), (lambda c: _frame(c) < .16, (60, 62, 66))))
    bx(b, 37.3, 37.6, 10.7, 13.8, -2.6, 2.6, num, name="numberplate", density=8)
    bx(b, 37.0, 37.35, 10.0, 13.4, -.8, .8, SUB, name="platebracket")
    # receiver, draw bar and ball: its centre is vehicle.tow in the entity json
    bx(b, 31.5, 38.3, 4.3, 5.7, -1.0, 1.0, GUARD, name="receiver")
    bx(b, 37.6, 38.45, 4.1, 5.9, -1.2, 1.2, GUARD, name="receiverlip")
    bx(b, 38.2, 40.4, 4.6, 5.25, -.95, .95, M.STEEL, name="drawbar")
    b.cyl(P(TOW, 5.35, 0), "y", .6, .4, M.STEEL, sides=8, name="ballneck")
    b.cyl(P(TOW, 6.0, 0), "y", .62, 1.2, M.CHROME, sides=12, name="ball")
    b.cyl(P(TOW, 6.0, 0), "y", .85, .62, M.CHROME, sides=12, name="ball")
    b.cyl(P(37.2, 5.0, 0), "z", .25, 3.2, M.STEEL, sides=4, name="pin")
    plate(b, P(32.4, 7.4, 1.6), P(37.4, 8.6, 1.6), P(32.4, 7.4, 2.2), .4, SUB, sym=True, name="brace")
    bx(b, 36.6, 37.4, 4.4, 8.2, 1.4, 2.2, GUARD, sym=True, name="hitchplate")
    bx(b, 31.5, 32.3, 4.6, 7.4, 1.0, 2.2, GUARD, sym=True, name="hitchplate")
    bx(b, 36.6, 37.4, 4.4, 5.4, .9, 1.5, GUARD, sym=True, name="hitchfoot")
    b.ring(P(37.9, 7.5, 2.6), "z", .7, .26, .3, M.STEEL, sides=6, sym=True, name="chainloop")


def engine(b):
    """Twin-cylinder diesel under the front of the bed, stack up the right-hand rear corner of the cab."""
    bx(b, 16.4, 22.6, 6.6, 10.4, -3.9, 3.9, M.CASTALU, name="crankcase")
    bx(b, 16.8, 21.8, 10.3, 13.4, -3.5, 3.5, M.ENGINE_FINS.but(name="block", color=(104, 107, 112)), name="cylinders")
    bx(b, 16.6, 22.0, 13.3, 14.6, -3.7, 3.7, paint("valvecover"), name="valvecover")
    b.cyl(P(19.4, 9.2, 4.6), "z", 2.4, 1.6, BLK, sides=12, name="cvt")
    b.cyl(P(22.4, 9.6, 4.6), "z", 1.8, 1.6, BLK, sides=12, name="cvt")
    b.cyl(P(19.4, 9.2, 5.5), "z", .7, .3, M.STEEL, sides=8, name="cvtcap")
    b.cyl(P(18.0, 12.2, 5.2), "z", 1.4, 2.6, M.DARKMETAL, sides=12, name="airfilter")
    bx(b, 22.4, 24.8, 6.2, 9.6, -2.2, 2.2, M.CASTALU, name="gearbox")
    b.cyl(P(21.0, 8.2, -4.5), "z", .75, 1.4, M.WHITE.but(name="filter", color=(206, 120, 30)), sides=8, name="oilfilter")
    # exhaust: pipe, muffler in a slotted heat shield, rain flap
    ex = M.EXHAUST.but(name="rustpipe", color=(128, 104, 84), dirt=.5)
    X, H = STACK
    b.path([P(19.0, 12.4, -3.6), P(18.2, 12.6, -8.0), P(X, 13.0, H + .4), P(X, 15.2, H)], .95, ex, round_=True, name="pipe")
    b.tube(P(X, 14.6, H), P(X, 31.4, H), .5, ex, sides=8, name="pipe")
    shield = M.STEEL.but(name="shield", color=(150, 152, 156), dirt=.6, pattern=lambda c: np.where(((c.P[:, 1] / 1.1) % 1 < .42) & (_frame(c) > .1), .25, 1.0))
    b.tube(P(X, 17.2, H), P(X, 26.6, H), .82, shield, sides=8, cap=M.DARKMETAL, name="shield")
    for y in (18.4, 25.4):
        b.cyl(P(X, y, H), "y", .9, .4, M.DARKMETAL, sides=8, name="clamp")
        bx(b, 14.8, X, y - .2, y + .2, H + .1, H + .6, M.DARKMETAL, name="stackbracket")
    b.tube(P(X, 31.0, H), P(X, 32.2, H), .64, ex, sides=8, cap=BORE, name="tip")
    b.beam(P(X + .7, 32.2, H), P(X - .35, 33.0, H), 1.2, .16, M.DARKMETAL, name="rainflap")


def _jerry(c):
    """Pressed X and border groove of a fuel can."""
    s, t = np.abs(c.st[:, 0] / c.size[0] - .5), np.abs(c.st[:, 1] / c.size[1] - .5)
    return np.where((np.abs(s - t) < .06) | (np.abs(_frame(c) - .4) < .12), .66, 1.0)


def extras(b):
    """Under-bed lockers behind the doors, tools on the bed sides, snorkel."""
    # left: jerry can in a strapped tray; right: chequer-plate tool box
    bx(b, 15.6, 19.5, 5.9, 6.4, 8.2, 12.9, SUB, name="cantray")
    bx(b, 15.5, 19.5, 6.4, 7.2, 12.6, 12.95, SUB, name="canlip")
    bx(b, 15.9, 19.2, 6.4, 12.6, 9.2, 12.5, RED.but(name="can", pattern=_jerry), name="jerrycan")
    bx(b, 16.1, 19.0, 12.5, 12.95, 9.5, 12.2, RED, name="jerrycan")
    for h in (10.0, 10.85, 11.7):
        bx(b, 16.9, 19.0, 13.3, 13.65, h - .16, h + .16, RED, name="canhandle")
    for x in (17.0, 18.8):
        bx(b, x - .18, x + .18, 12.9, 13.6, 9.84, 11.86, RED, name="canhandle")
    b.cyl(P(16.4, 13.2, 10.85), (-.5, 1, 0), .5, .8, M.STEEL, sides=8, name="cancap")
    bx(b, 15.8, 19.3, 9.2, 9.8, 9.1, 12.62, BELT, name="canstrap")
    bx(b, 17.1, 18.0, 9.05, 9.95, 12.55, 12.8, M.STEEL, name="canbuckle")
    bx(b, 15.6, 19.5, 6.0, 12.0, -12.9, -8.4, CHEQ, name="toolbox")
    bx(b, 15.5, 19.6, 11.9, 12.4, -13.05, -8.3, M.ALU, name="toolboxlid")
    bx(b, 17.1, 18.1, 10.9, 12.0, -13.15, -12.85, M.DARKMETAL, name="toolboxlatch")
    # shovel on the left
    y, h = 19.6, BH + .78
    iron = M.STEEL.but(name="blade", color=(140, 142, 146), wear=.2)
    b.beam(P(19.2, y, h), P(31.0, y, h), .55, .55, WOOD, name="shovelhandle")
    b.beam(P(18.9, y - .9, h), P(18.9, y + .9, h), .55, .5, M.DARKMETAL, name="shovelgrip")
    for e in (-.8, .8):
        b.beam(P(18.9, y + e, h), P(19.9, y + e * .2, h), .4, .35, M.DARKMETAL, name="shovelgrip")
    b.beam(P(30.4, y, h), P(32.0, y, h), .7, .7, M.DARKMETAL, name="shovelsocket")
    bx(b, 31.9, 35.0, y - 1.5, y + 1.5, h - .2, h + .1, iron, name="shovelblade")
    bx(b, 34.9, 35.9, y - 1.05, y + 1.05, h - .2, h + .1, iron, name="shovelblade")
    for x in (21.6, 28.4):
        bx(b, x - .4, x + .4, y - .6, y + .6, BH + .1, BH + 1.08, M.DARKMETAL, name="toolclamp")
    # axe and rope on the right
    b.beam(P(24.6, y - .2, -h), P(34.4, y + .2, -h), .5, .62, WOOD, name="axehandle")
    bx(b, 33.6, 34.9, y - 1.5, y + 1.1, -h - .28, -h + .28, RED, name="axehead")
    bx(b, 33.3, 35.2, y - 2.5, y - 1.4, -h - .14, -h + .14, M.STEEL, name="axeblade")
    for x in (26.2, 31.4):
        bx(b, x - .4, x + .4, y - .6, y + .6, -BH - 1.08, -BH - .1, M.DARKMETAL, name="toolclamp")
    rope = M.Mat("hemp", (186, 154, 102), pattern=lambda c: np.where(((c.st[:, 0] + c.st[:, 1] * .7) / .42) % 1 < .4, .68, 1.1), grain=.06, edge=.12, dirt=.5)
    for r, hh in ((1.9, .62), (1.35, .86)):
        b.ring(P(21.3, 19.3, -BH - hh), "z", r, .55, .5, rope, sides=10, name="rope")
    bx(b, 20.9, 21.7, 20.6, 21.6, -BH - 1.2, -BH, M.DARKMETAL, name="ropehook")
    b.beam(P(22.4, 18.0, -BH - .8), P(22.7, 16.4, -BH - .8), .45, .45, rope, name="ropeend")
    # snorkel on the right-hand screen pillar
    X, H = -4.9, -11.6
    bx(b, X - 1.1, X + .6, 17.1, 18.2, H - 1.0, H + 1.0, BLK, name="snorkelfoot")
    bars(b, [P(X, 17.8, H), P(X - .1, 20.4, H - .2), P(X + 1.1, 28.4, H - .5)], 1.15, BLK, name="snorkel", ext=.2)
    bx(b, X - .3, X + 1.7, 27.9, 30.2, H - 1.5, H + .5, BLK, name="snorkelhead")
    bx(b, X - .42, X - .25, 28.3, 29.9, H - 1.2, H + .2, BLK.but(name="snorkelmesh", pattern=M.fins(.5, .5, 1, .35)), name="snorkelmouth")


# ---------------------------------------------------------------- cargo, shown while the storage holds something

def _hay(c):
    return .72 + .56 * M.vnoise(c.P * ([1, 1, 1] if abs(c.n[2]) > .5 else [1, 3.2, .45]), .42, 3)


def bale(g, x0, x1, y0, y1, h0, h1):
    """Hay bale lying across the bed, two strings."""
    cut = [h0 + (h1 - h0) * t for t in (.27, .73)]

    def twine(c):
        col = np.full((len(c.P), 3), np.nan)
        if abs(c.n[2]) < .5:
            for k in cut:
                d = np.abs(c.P[:, 2] - 8 - k)
                col[d < .34] = (120, 92, 34)
                col[d < .14] = (196, 74, 40)
        return _hay(c), col
    hay = M.Mat("hay", (204, 168, 80), pattern=twine, grain=.10, mottle=.08, edge=.10, dirt=0)
    bx(g, x0, x1, y0 + .12, y1 - .12, h0, h1, hay, name="bale")
    bx(g, x0 + .12, x1 - .12, y0, y1, h0 + .1, h1 - .1, hay, name="bale")
    rs = np.random.RandomState(int(abs(x0 * 7 + y0 * 13)))
    for k in range(3):                                          # loose stalks
        p = P(rs.uniform(x0 + .5, x1 - .5), y1 - .05, rs.uniform(h0 + .5, h1 - .5))
        a = rs.uniform(0, 6.3)
        g.beam(p, p + np.array([math.cos(a), rs.uniform(.1, .4), math.sin(a)]) * 1.2, .16, .14, hay, name="stalk")


def sack(g, c, L, H, W, turn, mat):
    """Full sack lying down: a round belly, both ends falling away, the neck tied."""
    c = np.asarray(c, float)
    R = rot(0, turn, 0)
    for x, tilt, l, boxes in ((0, 0, .56, ((.80, 1.0), (1.0, .76))), (.355, -24, .36, ((.66, .92), (.82, .68))), (-.355, 24, .36, ((.66, .92), (.82, .68)))):
        m = c + R @ np.array([x * L, -H * .07 * (x != 0), 0])
        for k, (h, w) in enumerate(boxes):
            g._add([Part(g._name("sack"), m, (L * l / 2 - .06 * k, H * h / 2, W * w / 2), R @ rot(0, 0, tilt), mat)], False)
    d = R @ np.array([1.0, 0, 0])
    e = c + d * L * .5 - [0, H * .18, 0]
    g.beam(e, e + d * .7, W * .30, H * .3, mat, name="sackneck")
    g.beam(e + d * .6, e + d * 1.3, W * .52, H * .36, mat, name="sackear")


def load(g):
    f = FLOOR + .25
    bale(g, 18.9, 24.1, f, f + 5.0, -11.7, -.6)
    bale(g, 24.4, 29.6, f, f + 5.0, -11.9, -.8)
    bale(g, 19.4, 24.6, f + 5.0, 26.7, -11.2, -.2)
    # wooden crate full of roots
    x0, x1, h0, h1 = 19.0, 25.2, .7, 11.7
    for k in range(3):
        y = f + .1 + k * 1.75
        bx(g, x0, x0 + .4, y, y + 1.45, h0, h1, PLANK, name="slat")
        bx(g, x1 - .4, x1, y, y + 1.45, h0, h1, PLANK, name="slat")
        bx(g, x0, x1, y, y + 1.45, h0, h0 + .4, PLANK, name="slat")
        bx(g, x0, x1, y, y + 1.45, h1 - .4, h1, PLANK, name="slat")
    for x in (x0 + .45, x1 - .95):
        for h in (h0 + .45, h1 - .95):
            bx(g, x, x + .5, f, f + 5.5, h, h + .5, PLANK, name="cratepost")
    bx(g, x0 + .3, x1 - .3, f, f + 4.3, h0 + .3, h1 - .3, M.Mat("soil", (70, 50, 34), grain=.1, mottle=.1), name="cratefill")
    rs = np.random.RandomState(5)
    kinds = [M.Mat("root%d" % k, col, grain=.06, mottle=.08, edge=.16, dirt=.3) for k, col in enumerate(((214, 104, 34), (186, 60, 44)))]
    leaf = M.Mat("leaf", (84, 132, 52), grain=.08, edge=.1, dirt=0)
    for i in range(3):
        for j in range(5):
            c = P(x0 + 1.35 + i * 1.75 + rs.uniform(-.2, .2), f + 4.6 + rs.uniform(-.15, .4), h0 + 1.45 + j * 2.03 + rs.uniform(-.2, .2))
            s = rs.uniform(.75, .98)
            g.box(c - s, c + s, kinds[(i + j) % 2], rot_=tuple(rs.uniform(-30, 30, 3)), name="root")
            if (i + j) % 3 == 0:
                g.beam(c + [0, s * .8, 0], c + [.3, s + .7, .3], .3, .3, leaf, name="rootleaf")
    # sacks of feed
    jute = M.Mat("jute", (176, 148, 104), pattern=lambda c: 1 - .10 * (((c.st[:, 0] / .4) % 1 < .5) ^ ((c.st[:, 1] / .4) % 1 < .5)), grain=.07, mottle=.10, edge=.10, dirt=.3)
    mark = jute.but(name="jutemark", asym=True, pattern=over((lambda c: (c.n[1] > .9) & (np.abs(np.hypot(c.P[:, 0] - 29.2, c.P[:, 2] - 13.9) - 1.3) < .2), (120, 44, 34))))
    sack(g, P(30.9, f + 1.7, 3.0), 9.4, 3.5, 4.9, 4, jute)
    sack(g, P(31.0, f + 1.7, 8.6), 9.4, 3.5, 4.9, -3, jute.but(name="pale", color=(206, 196, 172)))
    sack(g, P(29.2, f + 4.8, 5.9), 9.2, 3.3, 5.0, 80, mark)
    # milk can and bucket
    x, h = 33.4, -8.9
    can = M.STEEL.but(name="milkcan", color=(176, 180, 184), pattern=lambda c: M.brushed(1)(c) * np.where(np.abs((c.P[:, 1] - 19.0) % 2.6 - .2) < .13, .72, 1), dirt=.2)
    for y, r, t in ((2.9, 2.15, 5.8), (6.1, 1.65, .9), (7.0, 1.15, 1.2), (7.8, 1.5, .55)):
        g.cyl(P(x, f + y, h), "y", r, t, can, sides=12, name="milkcan")
    bars(g, [P(x, f + 5.4, h + 2.0), P(x, f + 6.6, h + 2.5), P(x, f + 7.1, h + 1.3)], .36, can, name="canhandle", ext=.1)
    bars(g, [P(x, f + 5.4, h - 2.0), P(x, f + 6.6, h - 2.5), P(x, f + 7.1, h - 1.3)], .36, can, name="canhandle", ext=.1)
    x, h = 33.4, -3.2
    feed = M.Mat("feed", (190, 152, 84), grain=.1, pattern=lambda c: (.75 + .5 * M.vnoise(c.P, .4, 6), over((lambda q: np.hypot(q.P[:, 0] - 33.4, q.P[:, 2] - 4.8) > 1.58, (176, 178, 180)))(c)[1]))
    g.cyl(P(x, f + 1.9, h), "y", 1.9, 3.8, M.ALU.but(name="bucket", dirt=.3), cap=feed, sides=12, name="bucket")
    # ratchet straps over the bales
    strap = M.Mat("strap", (216, 112, 30), pattern=BELT.pattern, grain=.04, edge=.06, dirt=.2)
    for x, y, h0, h1 in ((22.0, 26.75, -11.25, -.15), (27.0, f + 5.05, -11.95, -.75)):
        g.beam(P(x, y, h0), P(x, y, h1), .9, .16, strap, up=(0, 1, 0), name="strap", ext=.08)
        g.beam(P(x, y, h1), P(x, f, h1 + .25), .9, .16, strap, up=(0, 0, 1), name="strap")
        g.beam(P(x, y, h0), P(x, 21.4, -11.98), .9, .16, strap, up=(0, 0, -1), name="strap")
        bx(g, x - .7, x + .7, y, y + .35, -7.0, -5.2, M.STEEL, name="ratchet")


def build():
    v = Vehicle("farmutv")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(8, 16, 0))
    brake = b.group("BrakeOn", P(37, 13, 0))
    cargo = b.group("Loaded", P(28, FLOOR, 0))
    chassis(b)
    nose(b, on)
    guard(b)
    cab(b, on)
    door(b)
    cockpit(b, v)
    bench(b)
    bed(b)
    stern(b, on, brake)
    engine(b)
    extras(b)
    load(cargo)

    fp, rp = front_corner(v), rear_corner(v)
    for r in [g for g in v.roots if g.name.endswith(("FL", "RL"))]:
        v.mirror(r, lambda n: n.replace("FL", "FR").replace("RL", "RR"))
    for s in ("FL", "FR"):
        v.susp("susp" + s.lower(), TRAVEL_F, pose(v, s, fp, TRAVEL_F))
    for s in ("RL", "RR"):
        v.susp("susp" + s.lower(), TRAVEL_R, pose(v, s, rp, TRAVEL_R))
    steer_anim(v, fp)
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    v.toggle("loaded", "Loaded")
    return v, dict(width=1024, density=4.5, dirt=.62, dirt_height=14.0, isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR", "Loaded"))
