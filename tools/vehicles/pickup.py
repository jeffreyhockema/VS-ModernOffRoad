"""Full-size crew cab pickup, current style: lifted, four doors, five seats, stepped grille with a light bar, steel winch bumper,
flared arches, lamp bar on the roof, lined bed with a chase rack and the spare wheel, receiver hitch. The tow car of the family.

All points are written as P(x, y, h): h = distance from the centre plane towards the vehicle's left (+Z); `sym=True` adds the
right-hand twin. Axles at x = -22.4 and 36.8, ride height y = 7.2, wheels 13.4 px out. The body side is one profile, side_h(y);
arches, doors and bed sides are cut from it. Double wishbones in front, a solid axle on leaf springs behind that also articulates."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Part, rot, Vehicle, arm_angle
from vehicles.farmutv import P, _frame, arms, bars, bx, coilover, disc, east, link_group, link_pose, mir, over, plate, pose, sack, shaft

TRAVEL_F, TRAVEL_R = 3.5, 3.0          # = vehicle.suspension in assets/modernvehicles/entities/pickup.json
FX, RX, WY, WH, WR = -22.4, 36.8, 7.2, 13.4, 7.2
LOCK = 22
DRIVER, SEAT_X, SEAT_Y = 7.36, -14.24, 4.8       # front seats: h, and the seated pose's origin (riderPos .89, .3, .46)
REAR_H, REAR_X = 7.84, 1.6                       # rear seats (riderPos -.1, .3, .49)
HAND = (-9.75, 17.7)                             # the hands of the sitidle2 pose, x / y
FLOOR = 7.1                                      # cab floor
BX0, BX1, BEDY, RAIL = 22.9, 52.6, 14.6, 23.4    # bed: front, rear, floor, top of the sides
TOW = (57.6, 6.5)                                # ball centre = vehicle.tow


# ---------------------------------------------------------------- the body side

def side_h(y):
    """Half width of the body at height y."""
    return float(np.interp(y, [7.8, 10.4, 13.2, 18.0, 20.2, 22.4, 23.6], [14.7, 15.25, 15.0, 15.75, 15.5, 14.9, 14.8]))


def S(x, y, d=0.0):
    """Point of the body side; the front corners are drawn in."""
    return P(x, y, side_h(y) + d - float(np.interp(x, [-38.5, -33, -28], [1.7, .45, 0])))


def glass_h(y, d=0.0):
    return float(np.interp(y, [22.4, 32.2], [14.55, 12.45])) + d


ARCH = [(-9.3, 11.2), (-7.6, 15.6), (-4.4, 18.3), (4.4, 18.3), (7.6, 15.6), (9.3, 11.2)]


def offset(pts, d):
    """Polyline (x, y) moved to its left by d: outwards for an arch walked from front to rear."""
    A = np.array(pts, float)
    out = []
    for i in range(len(A)):
        t = [(A[k + 1] - A[k]) / np.linalg.norm(A[k + 1] - A[k]) for k in (i - 1, i) if 0 <= k < len(A) - 1]
        n = np.mean([[-q[1], q[0]] for q in t], 0)
        n /= np.linalg.norm(n)
        out.append(A[i] + n * d / max(.5, n @ np.array([-t[0][1], t[0][0]])))
    return out


# ---------------------------------------------------------------- materials

def livery(c):
    """Side graphics: a blade that rises from the sill to the tail, breaking up into shards towards the front."""
    x, y = ((np.floor(c.P[:, k] / .4) + .5) * .4 for k in (0, 1))      # drawn on a coarse grid: crisp steps
    g = np.zeros(len(x), int)
    if abs(c.n[2]) < .5:
        return g
    q = x + (y - 12) * .55                       # everything leans forward
    d = y - np.interp(x, [-36, -11, 5, 22, 40, 53], [13.0, 10.6, 11.2, 13.6, 17.6, 20.6])
    w = np.interp(x, [-11, 6, 30, 53], [.45, 1.0, 1.7, 2.1])
    cell = np.floor(q / 1.6) * 12.9898 + np.floor((d / w + 1) * 1.5) * 3.7       # three rows of shards
    keep = (np.abs(np.sin(cell) * 43758.5453) % 1) < np.interp(q, [-12, 4, 18], [.2, .6, 1.0])
    g[(np.abs(d) < w) & keep & (x > -11.6)] = 2
    g[(d > w + .3) & (d < w + .75) & (q > 6)] = 3
    return g


def paint(name, slot="primary", **kw):
    return M.PAINT.but(**{**dict(name=name, paint=slot, graphics=None, grain=.014, mottle=.02, edge=.12, wear=0, dirt=.75), **kw})


BODY = paint("body", graphics=livery)
PLAIN = paint("plain")
BLK = M.PLASTIC_BLACK.but(name="trimblack", color=(38, 39, 43), dirt=.8)
GLOSS = M.Mat("gloss", (24, 25, 29), grain=.01, mottle=.02, edge=.22, dirt=.4)
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(26, 27, 30), edge=.08)
FLARE = M.Mat("flare", (46, 47, 52), grain=.07, mottle=.05, edge=.18, dirt=1.0)
GUN = M.Mat("gunmetal", (74, 77, 85), grain=.03, mottle=.04, edge=.22, dirt=.6)
STEELB = M.Mat("bumpersteel", (50, 52, 58), grain=.05, mottle=.05, edge=.24, wear=.08, wear_color=(140, 140, 142), dirt=.9)
STEEL = M.STEEL.but(name="plainsteel", reflect=None)
SUB = M.FRAME.but(name="subframe", color=(50, 52, 58), wear=.03)
BORE = M.BLACKMETAL.but(name="bore", color=(13, 13, 15), edge=0, wear=0, dirt=0)
RED = M.Mat("recovery", (206, 38, 30), grain=.03, edge=.22, wear=.05, dirt=.4)
CORE = M.Mat("core", (30, 31, 34), pattern=M.fins(.5, .45, 1, .55), grain=.05, edge=0)
MESH = M.Mat("mesh", (58, 60, 66), grain=.04, edge=.1, dirt=.5,
             alpha=lambda c: (((c.st[:, 0] + c.st[:, 1]) / .8) % 1 < .34) | (((c.st[:, 0] - c.st[:, 1]) / .8) % 1 < .34) | (_frame(c) < .16))
LINER = M.Mat("bedliner", (52, 53, 57), grain=.11, mottle=.10, edge=.16, wear=.05, wear_color=(120, 120, 122), dirt=.7)


def _cheq(c):
    s, t = c.st[:, 0] / .55, c.st[:, 1] / .55
    return np.where(((np.floor(s) + np.floor(t)) % 2 < 1) & (s % 1 > .3) & (t % 1 > .3), 1.16, .86)


CHEQ = M.ALU.but(name="chequer", color=(150, 152, 155), dirt=.7, reflect=None, pattern=_cheq)
# interior: charcoal and saddle leather
SOFT = M.Mat("softdash", (66, 67, 73), grain=.05, mottle=.04, edge=.12, dirt=.1, ao=.45)
SOFT2 = SOFT.but(name="softdash2", color=(92, 93, 100))
TAN = M.SEAT.but(name="saddle", pattern=M.stitched(.8, .4, (222, 190, 146)), color=(158, 98, 56), mottle=.07, edge=.12, dirt=.15)
TANP = TAN.but(name="saddleplain", pattern=None)
QUILT = TAN.but(name="saddlequilt", pattern=lambda c: np.where((((c.st[:, 0] + c.st[:, 1]) / 1.5) % 1 < .13) | (((c.st[:, 0] - c.st[:, 1]) / 1.5) % 1 < .13), .72, 1.04))
HIDE = M.SEAT.but(name="hide", pattern=None, color=(66, 67, 73), mottle=.05, edge=.14, dirt=.15, ao=.8)
CARPET = M.RUBBER.but(name="carpet", color=(40, 40, 44), dirt=.6)
MATT = M.RUBBER.but(name="floormat", color=(48, 48, 52), pattern=lambda c: np.where((c.P[:, 2] / .7) % 1 < .35, .7, 1.1), dirt=.9)
LINING = M.Mat("headliner", (150, 148, 142), grain=.06, mottle=.03, edge=.05, dirt=0)
BELT = M.Mat("belt", (30, 31, 35), pattern=lambda c: np.where((c.st.min(1) / .25) % 1 < .5, .85, 1.1), grain=.04, edge=.06, dirt=.2)
BRUSH = M.ALU.but(name="brushtrim", color=(170, 172, 176), pattern=M.brushed(2, .08), dirt=.1, reflect=None)
LCD = dict(grain=0, mottle=0, edge=0, dirt=0, ao=.1)


def _led(n, rows=1):
    """Lens full of LED cells."""
    def f(c):
        s, t = c.st[:, 0] / c.size[0] * n, c.st[:, 1] / c.size[1] * rows
        r = np.hypot((s % 1) - .5, ((t % 1) - .5) * .8)
        return 1.10 - .62 * M.smooth(r, .2, .5)
    return f


def lens(n, rows=1, on=False):
    if on:
        return M.LAMP_ON.but(name=f"ledon{n}{rows}", pattern=M.lit(_led(n, rows)))
    return M.LAMP.but(name=f"led{n}{rows}", pattern=_led(n, rows))


DRL = M.LAMP.but(name="drl", color=(226, 230, 232), pattern=None, ao=.1)
DRL_ON = M.LAMP_ON.but(name="drlon", color=(250, 252, 255), pattern=None)
TAILD = M.TAIL.but(name="tailred", color=(214, 30, 28), ao=.1, pattern=None)
SMOKED = M.TAIL.but(name="tailsmoke", color=(116, 20, 22), ao=.15, pattern=lambda c: np.where((c.P[:, 1] / .55) % 1 < .3, .75, 1.1))


def pane(name, at, clip=None):
    """Clear glass with glints along the lines k = u + .9 y (u = x on the sides, h on the screens); at: (k, half width) pairs."""
    def f(c):
        x, y, h = c.P[:, 0], c.P[:, 1], c.P[:, 2] - 8
        k = (x if abs(c.n[2]) > .5 else h) + .9 * y
        g = np.zeros(len(x), bool)
        for a, w in at:
            g |= np.abs(k - a) < w
        return g if clip is None else g & clip(x, y)
    return M.GLASS.but(name=name, color=(196, 214, 224), alpha=f)


def cut(text, at, right, down, px, mat):
    """The material only where the letters are."""
    return mat.but(alpha=M.stamp(M.text_mask(text), at, right, down, px), asym=True, edge=0)


THIN = ("up", "down", "north", "south")


# ---------------------------------------------------------------- wheels

def _letters(cx, cy):
    """Tyre side with raised white letters, twice round."""
    mask, px, r0 = M.text_mask("FALX"), .27, 5.3

    def side(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        r = np.hypot(x, y)
        x = x * (1.0 if q.n[2] > 0 else -1.0)
        o = np.full((len(x), 3), np.nan)
        for s in (1, -1):
            a = np.arctan2(x * s, y * s)                         # clockwise from the top (bottom)
            j = np.floor(a * r0 / px + mask.shape[1] / 2).astype(int)
            i = np.floor((r0 + 2.5 * px - r) / px).astype(int)
            ok = (i >= 0) & (i < 5) & (j >= 0) & (j < mask.shape[1])
            hit = np.zeros(len(x), bool)
            hit[ok] = mask[i[ok], j[ok]]
            o[hit] = (206, 206, 200)
        return 1 - .25 * (np.abs(r - 4.42) < .1) + .12 * (np.abs(r - 5.86) < .1), o
    return side


def wheel(g, c, o=1, width=5.0):
    """Black split-spoke alloy with a clamp ring, all-terrain tyre. o = 1: the outside is towards +z."""
    cx, cy, cz = c
    rub = M.RUBBER.but(name="sidewall", dirt=.6, color=(37, 37, 40), edge=.2)
    tread = M.TREAD.but(name="lug", dirt=1.1, color=(43, 43, 45), edge=.2)
    flat = ("east", "west", "north", "south")
    n, k = 16, 15
    pitch = 2 * math.pi * WR / k
    g.ring(c, "z", 6.55, 2.2, width * .74, M.TREAD.but(name="groove", color=(24, 24, 26), dirt=1.3), sides=n, name="carcass", skip=("down",) + flat)
    disc(g, c, "z", 6.42, width * .74, rub, 4.2, name="carcassface", density=3)
    for p in g.ring(c, "z", 6.12, 1.9, width * .95, rub, sides=n, name="sidewall", skip=flat):
        p.face_mats["down"] = M.BLACKMETAL
    disc(g, c, "z", 6.0, width * .95, rub.but(name="sidewalltext", pattern=_letters(cx, cy)), 4.1, name="sidewallface", density=7.5)

    def lugs(q):
        for s in (-1, 1):
            x = cx + pitch * .13 * s
            q.box((x - pitch * .33, cy + 6.3, cz + s * .72 - .56), (x + pitch * .33, cy + WR, cz + s * .72 + .56), tread, rot_=(0, 24, 0), name="lug", skip=("down",))
            x = cx + pitch * (.5 + .13 * s)
            q.box((x - pitch * .31, cy + 5.5, cz + s * 1.95 - .63), (x + pitch * .31, cy + 7.02, cz + s * 1.95 + .63), tread, rot_=(s * 9, s * 6, 0), name="shoulder",
                  skip=("down", "south" if s < 0 else "north"))
    g.radial(c, "z", k, lugs)
    # rim: clamp ring with bolts, barrel, six split spokes with machined faces
    zf = cz + o * 1.35
    disc(g, (cx, cy, zf - o * .75), "z", 4.1, .2, BORE, name="barrelback", density=2)
    clamp = GUN.but(name="clamp", dirt=.5)
    g.ring((cx, cy, cz + o * 2.38), "z", 4.45, .55, .42, clamp, sides=n, name="clampring", skip=("down",) + flat)

    def bolts(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        a = (np.arctan2(y, x) / (2 * math.pi) * 16) % 1 - .5
        d = np.hypot(a * 2 * math.pi * 4.02 / 16, np.hypot(x, y) - 4.02)
        col = np.full((len(x), 3), np.nan)
        col[d < .27] = (30, 31, 34)
        col[d < .18] = (196, 198, 202)
        return np.ones(len(x)), col
    disc(g, (cx, cy, cz + o * 2.38), "z", 4.36, .42, clamp.but(name="clampface", pattern=bolts), 3.66, name="clampface", density=8)
    g.ring((cx, cy, cz + o * 1.6), "z", 3.95, .3, 1.5, M.BLACKMETAL, sides=n, name="barrel", skip=("up", "north", "south", "east", "west"))
    mach = M.ALU.but(name="machined", color=(188, 191, 196), dirt=.35, reflect=None)

    def spokes(q):
        for s in (-1, 1):
            a, b = np.array([cx + s * .34, cy + .8, zf + o * .42]), np.array([cx + s * .80, cy + 3.7, zf + o * .72])
            q.beam(a, b, .62, .7, GLOSS, up=(0, 0, 1), name="spoke", skip=("east", "west", "down" if o > 0 else "up"))
            q.beam(a + [s * .12, .1, o * .36], b + [s * .10, -.05, o * .36], .2, .08, mach, up=(0, 0, 1), name="spokeface", skip=("east", "west", "down" if o > 0 else "up"))
    g.radial(c, "z", 6, spokes)
    g.cyl((cx, cy, zf + o * .3), "z", 1.45, 1.0, GLOSS, sides=12, name="boss")
    g.cyl((cx, cy, zf + o * .85), "z", .72, .5, mach, sides=8, name="cap")
    g.radial(c, "z", 6, lambda q: q.box((cx - .17, cy + .92, zf + o * .8 - .2), (cx + .17, cy + 1.26, zf + o * .8 + .2), M.CHROME, name="nut", skip=("down",)), start=30)

    def slots(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        return np.where((np.abs(np.hypot(x, y) - 2.6) < .3) & ((np.arctan2(y, x) / (2 * math.pi) * 16) % 1 < .4), .5, 1.0)
    disc(g, (cx, cy, cz - o * .35), "z", 3.3, .26, STEEL.but(name="brakedisc", pattern=slots), 1.2, name="brakedisc", density=4)


# ---------------------------------------------------------------- suspension

def front_corner(v):
    """The left front wheel with everything that moves; returns the joints' end points."""
    t = "FL"
    hub = P(FX, WY, WH)
    lo, up = (P(FX, 5.4, 4.6), P(FX, 5.0, 10.9)), (P(FX, 9.7, 5.2), P(FX, 9.2, 10.7))
    arms(v, t, FX, lo, up, (1.3, 8.0))
    s = v.group("Susp" + t, hub)
    kp = P(FX, WY, 11.2)
    k = s.group("Steer" + t, kp)
    bx(k, FX - .6, FX + .6, 4.7, 9.6, 10.6, 11.5, M.CASTALU, name="upright")
    k.cyl(P(FX, WY, 11.9), "z", 1.3, 1.4, M.CASTALU, sides=8, name="hubcarrier")
    k.beam(P(FX, 6.0, 10.9), P(FX + 2.6, 6.0, 10.5), .6, .6, M.CASTALU, name="steerarm")
    bx(k, FX - 3.5, FX - 2.1, 5.8, 8.6, 12.4, 13.7, RED.but(name="caliper"), name="caliper")
    wheel(k.group("Wheel" + t, hub), tuple(hub))
    tie = P(FX + 2.2, 7.0, 4.6), P(FX + 2.6, 6.05, 10.5)
    g = link_group(v, "Tie" + t, *tie)
    g.tube(tie[0], tie[1], .28, STEEL, sides=4, name="tie")
    g.cyl(tie[0] + (tie[1] - tie[0]) * .16, tie[1] - tie[0], .58, 1.7, M.RUBBER, sides=8, caps=False, name="gaiter")
    g.box(tie[1] - .42, tie[1] + .42, STEEL, name="rodend")
    cv = P(FX - .3, 7.4, 3.6), P(FX - .05, WY, 11.0)
    shaft(link_group(v, "Cv" + t, *cv), *cv)
    top, low = P(FX + 1.5, 17.4, 7.1), P(FX + 1.3, 5.9, 8.0)
    coilover(v, t, top, low, 1.35, .54, 4.5, 1.3)
    return dict(lo=lo, up=up, tie=tie, cv=cv, shock=(top, low), kp=kp, perch=1.3)


LEAF_H, LEAF_A, LEAF_M, LEAF_B = 7.9, (27.6, 9.6), (RX, 8.75), (46.0, 10.3)
SHOCK_R = (P(32.2, 13.7, 6.3), P(35.6, 7.3, 6.7))
PROP = (8.5, 6.0), (33.6, 7.2)


def rear_axle(v):
    """Solid axle on leaf springs. Its two animations add up: each wheel lifts its own end."""
    g = v.group("Axle", P(RX, WY, 0))
    g.tube(P(RX, WY, -11.6), P(RX, WY, 11.6), .95, M.CASTALU.but(name="axletube", color=(84, 87, 94)), sides=8, name="axletube")
    g.cyl(P(RX, WY, .6), "x", 2.35, 2.6, M.CASTALU.but(name="diff", color=(96, 99, 106)), sides=8, name="diff")
    g.cyl(P(RX + 1.5, WY, .6), "x", 1.9, .9, STEEL.but(name="diffcover", dirt=.8), sides=8, name="diffcover")
    g.tube(P(RX - 1.2, WY, .6), P(RX - 3.4, WY, .6), .8, M.CASTALU, sides=8, name="pinion")
    for s in (-1, 1):
        bx(g, RX - 1.5, RX + 1.5, 6.0, 6.5, s * LEAF_H - .8, s * LEAF_H + .8, M.DARKMETAL, name="ubolt")
        for x in (RX - 1.1, RX + 1.1):
            bx(g, x - .16, x + .16, 6.4, 9.2, s * LEAF_H - .72, s * LEAF_H + .72, STEEL, name="ubolt")
        bx(g, RX - 1.3, RX + 1.3, 7.7, 8.0, s * LEAF_H - .6, s * LEAF_H + .6, M.DARKMETAL, name="leafseat")
        bx(g, 34.9, 36.4, 6.2, 7.2, s * 6.7 - .45, s * 6.7 + .45, M.DARKMETAL, name="shocktab")
        bx(g, RX + 2.0, RX + 3.4, 5.9, 8.7, s * 13.0 - .65, s * 13.0 + .65, RED.but(name="caliper"), name="caliper")
    w = g.group("WheelRL", P(RX, WY, WH))
    wheel(w, (RX, WY, 8 + WH))
    g.mirror(w, lambda n: n.replace("RL", "RR"))
    leaf = M.DARKMETAL.but(name="leaf", dirt=1.0)
    for t, s in (("RL", 1), ("RR", -1)):
        # springs: two halves that turn about their eyes, then a shock with a sliding rod
        a, m, b = (P(q[0], q[1], s * LEAF_H) for q in (LEAF_A, LEAF_M, LEAF_B))
        for name, e in (("LeafF" + t, a), ("LeafB" + t, b)):
            q = v.group(name, e)
            q.beam(e, m, 1.0, .34, leaf, name="leaf", ext=.1)
            for k, f in ((1, .28), (2, .55)):
                q.beam(e + (m - e) * f - [0, .36 * k, 0], m - [0, .36 * k, 0], 1.0, .32, leaf, name="leaf")
            q.cyl(e, "z", .55, 1.2, M.DARKMETAL, sides=8, name="eye")
        top, low = (q if s > 0 else mir(q) for q in SHOCK_R)
        d = (low - top) / np.linalg.norm(low - top)
        q = link_group(v, "Shock" + t, top, low)
        q.tube(top, top + d * 4.2, .72, RED.but(name="shockbody", dirt=.8), sides=8, name="body")
        r = q.group("Rod" + t, low)
        r.R = q.R
        r.tube(top + d * 3.6, low, .3, M.CHROME, sides=4, name="rod")
        r.box(low - .45, low + .45, M.DARKMETAL, name="eye")
    p = v.group("Prop", P(*PROP[0], .6))
    p.tube(P(*PROP[0], .6), P(*PROP[1], .6), .62, STEEL.but(name="prop", dirt=.9), sides=8, name="prop")
    p.box(P(PROP[0][0] - .4, PROP[0][1] - .75, -.15), P(PROP[0][0] + .9, PROP[0][1] + .75, 1.35), M.DARKMETAL, name="ujoint")


def rear_pose(v, s):
    """Travel d of one wheel (s = 1 left, -1 right) while the other stays: its share of the axle, springs and shocks."""
    def f(d):
        out = {"Axle": dict(off=(0, d / 2, 0), rot=(-s * math.degrees(math.asin(d / 2 / WH)), 0, 0)),
               "Prop": dict(rot=(0, 0, arm_angle(*PROP, d / 2)))}
        for t, e in (("RL", 1), ("RR", -1)):
            lift = d * (.5 + .5 * s * e * LEAF_H / WH)
            out["LeafF" + t] = dict(rot=(0, 0, arm_angle(LEAF_A, LEAF_M, lift)))
            out["LeafB" + t] = dict(rot=(0, 0, arm_angle(LEAF_B, LEAF_M, lift)))
            top, low = (q if e > 0 else mir(q) for q in SHOCK_R)
            low1 = low + [0, d * (.5 + .5 * s * e * 6.7 / WH), 0]
            out["Shock" + t] = dict(rot=link_pose(v.find("Shock" + t), top, low, top, low1)["rot"])
            out["Rod" + t] = dict(off=(0, np.linalg.norm(low1 - top) - np.linalg.norm(low - top), 0))
        return out
    return f


def steer_anim(v, pts):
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
    rail = [P(-36.8, 9.0, 4.0), P(-15.6, 9.0, 4.0), P(-10.6, 5.7, 4.0), P(20.8, 5.7, 4.0), P(26.6, 13.0, 4.0), P(52.4, 13.0, 4.0)]
    bars(b, rail, 1.3, SUB, sym=True, name="rail", h=1.6, ext=.35)
    for x, y in ((-33.5, 9.0), (-3, 5.6), (12, 5.6), (29.4, 13.0), (42.5, 13.0), (50.5, 13.0)):
        bx(b, x - .6, x + .6, y - .6, y + .6, -3.5, 3.5, SUB, name="crossmember")
    # front: brackets, shock towers, rack, differential
    for s in (-1, 1):
        x = FX + s * 3.2
        bx(b, x - .9, x + .9, 4.9, 8.4, 3.8, 4.7, SUB, sym=True, name="armtab")
        x = FX + s * 2.3
        bx(b, x - .6, x + .6, 9.2, 10.4, 4.4, 5.0, SUB, sym=True, name="armtab")
    for x in (FX - 1.0, FX + 3.6):
        bars(b, [P(x, 9.4, 4.4), P(x, 17.8, 6.2)], .8, SUB, sym=True, name="tower", ext=0)
    bx(b, FX - 1.6, FX + 4.2, 17.4, 18.2, 5.4, 8.4, SUB, sym=True, name="towertop")
    b.tube(P(FX + 2.2, 7.0, -4.6), P(FX + 2.2, 7.0, 4.6), .55, M.ALU.but(name="rack", reflect=None), sides=4, name="rack")
    bx(b, FX - 2.2, FX + 1.5, 5.6, 8.8, -3.3, 3.3, M.CASTALU, name="diff")
    bx(b, -17.4, -5.0, 4.9, 6.45, -2.7, 2.7, M.CASTALU, name="oilpan")
    bx(b, -5.0, 6.0, 4.9, 6.4, -2.2, 2.4, M.CASTALU, name="gearbox")
    bx(b, 5.0, 8.2, 4.7, 6.45, -1.6, 2.8, M.CASTALU, name="transfer")

    def holes(c):
        return np.where(np.hypot((c.P[:, 0] / 2.2) % 1 - .5, (np.abs(c.P[:, 2] - 8) / 2.7) % 1 - .5) < .2, .34, 1.0)
    skid = M.ALU.but(name="skid", reflect=None, wear=.2, pattern=holes)
    plate(b, P(-39.0, 7.7, -5.4), P(-33.6, 4.8, -5.4), P(-39.0, 7.7, 5.4), .35, skid, out=(-1, -1, 0), under=SUB, name="skid")
    plate(b, P(-33.7, 4.8, -5.4), P(-19.0, 4.55, -5.4), P(-33.7, 4.8, 5.4), .35, skid.but(name="skidflat", pattern=None), out=(0, -1, 0), under=SUB, name="skid")
    # rear: spring hangers and shackles, shock mounts
    bx(b, 26.9, 28.3, 9.2, 13.2, 7.1, 7.3, SUB, sym=True, name="hanger")
    bx(b, 26.9, 28.3, 9.2, 13.2, 8.5, 8.7, SUB, sym=True, name="hanger")
    bx(b, 27.0, 28.2, 12.3, 13.5, 4.4, 8.6, SUB, sym=True, name="hangerarm")
    bx(b, 45.6, 46.4, 10.0, 13.3, 7.05, 7.27, STEEL, sym=True, name="shackle")
    bx(b, 45.6, 46.4, 10.0, 13.3, 8.53, 8.75, STEEL, sym=True, name="shackle")
    bx(b, 45.3, 46.7, 12.6, 13.8, 4.4, 8.8, SUB, sym=True, name="hangerarm")
    bx(b, 31.5, 32.9, 13.2, 13.95, 4.4, 7.2, SUB, sym=True, name="shocktop")
    # fuel tank, exhaust
    bx(b, 2.5, 19.8, 4.5, 6.48, 6.2, 12.6, DARK.but(name="tank", pattern=lambda c: np.where((c.P[:, 0] / 3.4) % 1 < .09, .6, 1)), name="tank")
    for x in (6.5, 15.5):
        bx(b, x - .4, x + .4, 4.35, 6.45, 6.0, 12.8, STEEL.but(name="tankstrap"), name="tankstrap")
    ex = M.EXHAUST.but(name="pipe", reflect=None, dirt=.6)
    b.path([P(-9.5, 6.0, -5.6), P(-5, 5.7, -7.4), P(4, 5.6, -8.6)], 1.2, ex, round_=True, name="pipe")
    bx(b, 4, 17.2, 4.55, 6.45, -11.6, -6.4, STEEL.but(name="muffler", color=(140, 142, 146), dirt=.8, pattern=lambda c: np.where((c.P[:, 0] / 2.6) % 1 < .08, .7, 1)), name="muffler")
    b.path([P(17, 5.6, -8.6), P(21.5, 5.9, -7.0), P(26.4, 12.3, -6.0), P(42.5, 12.3, -6.0), P(47.0, 8.4, -8.6), P(51.5, 7.7, -9.9)], 1.1, ex, round_=True, name="pipe")
    bx(b, 50.2, 51.6, 7.0, 8.4, -11.9, -9.2, ex, name="tee")
    for h in (-9.75, -11.45):
        b.tube(P(51.2, 7.65, h), P(55.0, 7.45, h), .78, M.CHROME, sides=12, cap=BORE, name="tip")


def flap(b, x, y0, y1, h0, h1):
    bx(b, x, x + .3, y0, y1, h0, h1, M.RUBBER.but(name="flap", dirt=1.2, color=(40, 40, 43)), sym=True, name="mudflap")
    bx(b, x - .12, x + .44, y1 - .55, y1 + .1, h0 - .05, h1 + .05, STEEL.but(name="clamp"), sym=True, name="flapclamp")


# ---------------------------------------------------------------- body sides

def arch_side(b, cx, x0, x1, y0, y1, top, name):
    """Body side with a wheel arch: x0 / x1 front and rear end, y0 / y1 their lower edges, top(x) the shoulder line."""
    A = [(cx + x, y) for x, y in ARCH]
    V, idx, F = [], {}, []

    def at(x, y):
        key = (round(x, 3), round(y, 3))
        if key not in idx:
            idx[key] = len(V)
            V.append(S(x, y))
        return idx[key]

    def f(*pts):
        F.append(tuple(at(*p) for p in pts))
    mid = 20.2
    for e, yl, (p0, p1, p2) in ((x0, y0, A[:3]), (x1, y1, A[:2:-1])):
        if yl < p0[1] - .1:
            f((e, yl), (p0[0], yl), p0, (e, p0[1]))
        f((e, p0[1]), p0, p1, (e, p1[1]))
        f((e, p1[1]), p1, p2, (e, p2[1]))
    xs = [x0, A[2][0], A[3][0], x1]
    for a, c in zip(xs[:-1], xs[1:]):
        f((a, 18.3), (c, 18.3), (c, mid), (a, mid))
        f((a, mid), (c, mid), (c, top(c)), (a, top(a)))
    K.skin(b, V, F, BODY, out=(0, 0, 1), back=False, sym=True, name=name, crease=11, density=5)


def _outline(cx, y0, y1):
    return [(cx - 9.3, y0)] * (y0 < 11) + [(cx + x, y) for x, y in ARCH] + [(cx + 9.3, y1)] * (y1 < 11)


def flare(b, cx, y0, y1):
    """Chunky arch extension with pocket bolts; y0 / y1: lower ends in front and behind."""
    O = _outline(cx, y0, y1)
    n = len(O)
    tuck = lambda x: float(np.interp(x, [-34.5, -31], [.7, 0]))
    inner = offset(O, -.15)
    V = [P(x, y, 14.8 - tuck(x)) for x, y in inner] + [P(x, y, 16.55 - tuck(x)) for x, y in inner]
    c0 = P(cx, 9, 0)
    K.skin(b, V, K.grid(2, n), FLARE.but(name="flarelip"), out=lambda c: np.append(-(c - c0)[:2], 0), back=False, sym=True, rim=False, name="flarelip", crease=60)
    V = []
    for d, h in ((-.15, 16.55), (1.3, 16.68), (1.95, None)):
        V += [P(x, y, h - tuck(x)) if h else S(x, y, -.15) for x, y in offset(O, d)]
    K.skin(b, V, K.grid(3, n), FLARE, out=(0, 0, 1), back=False, sym=True, name="flare", crease=20)
    mid = offset(O, .75)
    for p, q in zip(mid[:-1], mid[1:]):
        k = max(1, int(round(np.hypot(*(q - p)) / 3.4)))
        for i in range(k):
            x, y = p + (q - p) * (i + .5) / k
            bx(b, x - .2, x + .2, y - .2, y + .2, 16.5 - tuck(x), 16.84 - tuck(x), STEEL.but(name="bolt", dirt=.5), sym=True, name="flarebolt", skip=("north", "down"))


def liner(b, cx, y0, y1, inner, walls):
    """Black wheel well: the arch swept inwards to h = inner; walls: ranges (x0, x1, y0, y1) of its inner side."""
    O = offset([(cx - 9.3, y0)] + [(cx + x, y) for x, y in ARCH] + [(cx + 9.3, y1)], .12)
    V = [P(x, y, 14.9 - float(np.interp(x, [-34.5, -31], [.7, 0]))) for x, y in O] + [P(x, y, inner) for x, y in O]
    c0 = P(cx, 9, 0)
    K.skin(b, V, K.grid(2, len(O)), DARK, out=lambda c: np.append(-(c - c0)[:2], 0), back=False, sym=True, rim=False, name="well", density=2, crease=60)
    for x0, x1, ya, yb in walls:
        bx(b, x0, x1, ya, yb, inner - .3, inner, DARK, sym=True, name="wellwall", density=2)


# ---------------------------------------------------------------- front end

def shoulder(x):
    return float(np.interp(x, [-38.5, -30, -20, -11], [20.4, 21.3, 22.0, 22.4]))


def hood_edge(x):
    return float(np.interp(x, [-38.5, -30, -16], [12.1, 12.75, 12.85]))


def hood_gfx(c):
    """Satin black dome with a pinstripe."""
    h, x = np.abs(c.P[:, 2] - 8), c.P[:, 0]
    e = np.interp(x, [-38.4, -15], [6.4, 7.4])
    g = np.zeros(len(h), int)
    g[(h > e + .35) & (h < e + .85)] = 2
    g[h < e] = 6
    return np.where(x < -38.2, 0, g)


def nose(b, on):
    arch_side(b, FX, -36.6, -11.1, 11.2, 7.8, shoulder, "fender")
    flare(b, FX, 11.2, 7.9)
    liner(b, FX, 9.0, 7.0, 7.7, ((-31.6, -26.9, 9.6, 18.3), (-17.9, -13.2, 7.0, 18.3)))
    bx(b, -36.0, -14.0, 10.0, 19.6, -5.2, 5.2, DARK, name="enginebay", density=2)
    bx(b, -13.0, -11.45, 6.9, 22.0, -14.3, 14.3, DARK, name="firewall", density=2)
    # fender tops
    xs = [-36.6, -30.0, -20.0, -15.2]
    V = [S(x, shoulder(x)) for x in xs] + [S(x, shoulder(x), -1.1) + [0, .55, 0] for x in xs] + [P(x, shoulder(x) + .75, hood_edge(x)) for x in xs]
    K.skin(b, V, K.grid(3, 4), PLAIN, out=lambda c: (0, 1, .5), back=False, sym=True, name="fendertop", crease=14)
    # bonnet: power dome between two valleys
    V = []
    for x, y, f in ((-15.4, 23.35, 1.0), (-22.0, 22.95, 1.0), (-30.0, 22.35, .95), (-36.0, 21.65, .55), (-38.3, 20.95, .15), (-38.75, 20.0, 0)):
        half = [(hood_edge(x) - .28, y - .42), (11.2, y), (7.2, y + .12), (6.0, y + .12 + .95 * f), (3.0, y + .2 + 1.05 * f)]
        V += [P(x, yy, h) for h, yy in half] + [P(x, yy, -h) for h, yy in half[::-1]]
    K.skin(b, V, K.grid(6, 10), paint("bonnet", graphics=hood_gfx), out=lambda c: (-.6 if c[0] < -38 else 0, .6, (c[2] - 8) * .05), back=False, name="bonnet", density=5, crease=13)
    # scoop on the dome
    y0 = 23.45
    r0, r1, r2, r3 = P(-30.4, y0 + .1, 3.5), P(-30.0, y0 + 1.35, 2.9), P(-20.0, 25.05, 2.9), P(-17.0, 24.3, 3.4)
    K.poly(b, [r1, r2, mir(r2), mir(r1)], GLOSS, out=(0, 1, 0), back=False, name="scooptop")
    K.poly(b, [r2, r3, mir(r3), mir(r2)], GLOSS, out=(1, 1, 0), back=False, name="scooptop")
    K.poly(b, [r0, r1, r2, r3], GLOSS, out=(0, .3, 1), back=False, sym=True, name="scoopside")
    bx(b, -29.6, -29.4, y0 + .1, y0 + 1.25, -2.9, 2.9, MESH, name="scoopmesh")
    bx(b, -29.3, -29.0, y0 + .1, y0 + 1.15, -2.9, 2.9, BORE, name="scoopmouth")
    bx(b, -30.7, -29.8, y0 + 1.18, y0 + 1.5, -3.1, 3.1, paint("scooplip", "secondary"), name="scooplip")
    for k in range(5):                                          # heat vents beside the dome
        x = -27.4 + k * 1.25
        y = float(np.interp(x, [-30, -22], [22.4, 23.0]))
        plate(b, P(x, y + .1, 8.4), P(x + .95, y + .38, 8.4), P(x, y + .1, 10.6), .3, GLOSS, under=DARK, sym=True, name="louvre", skip=("down", "west"))
    # fender badge and side marker
    bx(b, -16.9, -12.0, 20.5, 21.9, 15.0, 15.56, GLOSS, sym=True, name="fendervent")
    badge = M.WHITE.but(name="v8", color=(24, 25, 29), asym=True, dirt=.2, pattern=over((M.lettering("V8 4X4", (-14.45, 21.2), .19), (214, 216, 220))))
    bx(b, -16.7, -12.2, 20.65, 21.75, 15.54, 15.64, badge, sym=True, name="fenderbadge", density=11)
    m = S(-35.2, 17.3)[2] - 8
    bx(b, -35.9, -34.5, 17.0, 17.6, m - .3, m + .16, M.INDICATOR, sym=True, name="sidemarker")
    face(b, on)
    bumper(b, on)


def face(b, on):
    # grille: black core, mesh, a proud centre section in a heavy frame
    bx(b, -38.3, -36.4, 12.0, 20.3, -11.6, 11.6, DARK, name="facecore", density=2.5)
    bx(b, -38.45, -38.3, 12.6, 19.9, -9.0, 9.0, CORE, name="radiator", skip=("east",))
    bx(b, -38.8, -38.6, 12.6, 19.9, -9.1, 9.1, MESH, name="grillemesh")
    for y in (12.55, 20.0):
        bx(b, -39.3, -38.2, y - .35, y + .35, -9.4, 9.4, GUN, name="grilleframe")
    bx(b, -39.3, -38.2, 12.3, 20.3, 8.9, 9.5, GUN, sym=True, name="grilleframe")
    plate(b, P(-39.45, 16.0, -6.9), P(-39.45, 19.75, -6.9), P(-39.45, 16.0, 6.9), .6, GLOSS, out=(-1, 0, 0), under=DARK, name="grillebar")
    plate(b, P(-39.35, 13.5, -8.8), P(-39.35, 14.2, -8.8), P(-39.35, 13.5, 8.8), .5, GUN, out=(-1, 0, 0), under=DARK, name="grillebar")
    bx(b, -39.3, -38.7, 12.9, 16.0, 5.6, 6.2, GUN, sym=True, name="grillepost")
    px = .62
    m = 15 * px
    for x, mat in ((-39.5, M.WHITE.but(name="letterback", color=(92, 95, 102))), (-39.72, M.WHITE.but(name="letter", color=(228, 230, 232), dirt=.2))):
        bx(b, x, x + .1, 16.3, 19.5, -m / 2 - .1, m / 2 + .1, cut("FALX", (0, 19.45, 8 - m / 2), (0, 0, 1), (0, -1, 0), px, mat), name="grilleletter", density=9, skip=THIN + ("east",))
    for h in (-3.4, 0, 3.4):                                    # marker lamps in the bonnet lip
        bx(b, -39.2, -38.6, 20.42, 20.82, h - .75, h + .75, M.INDICATOR.but(name="marker"), name="marker")
        bx(on, -39.3, -39.21, 20.45, 20.79, h - .7, h + .7, M.LAMP_ON.but(name="markeron", color=(255, 176, 60), pattern=None), name="markeron")
    # light bar across the grille
    bx(b, -39.62, -39.2, 14.95, 15.75, -9.3, 9.3, GLOSS, name="barhousing")
    bx(b, -39.72, -39.6, 15.12, 15.58, -9.2, 9.2, DRL, name="lightbar")
    bx(on, -39.80, -39.73, 15.12, 15.58, -9.2, 9.2, DRL_ON, name="lightbaron")
    # lamps: housings swept back, a bracket of light round two projectors each
    piv = P(-39.25, 16, 9.3)

    def lb(g, u0, u1, y0, y1, o0, o1, mat, **kw):
        g.box((piv[0] - o1, y0, piv[2] + u0), (piv[0] - o0, y1, piv[2] + u1), mat, rot_=(0, 17.5, 0), pivot=tuple(piv), sym=True, **kw)
    lb(b, 0, 5.35, 13.4, 19.75, -2.4, 0, GLOSS, name="lamphousing")
    for y in (16.2, 18.0):
        for u in (1.0, 2.95):
            lb(b, u, u + 1.65, y - .72, y + .72, 0, .12, lens(2, 2), name="projector", density=7)
            lb(on, u, u + 1.65, y - .72, y + .72, .14, .22, lens(2, 2, True), name="projectoron", density=7)
    for u0, u1, y0, y1 in ((.35, 5.2, 19.05, 19.5), (4.8, 5.2, 13.7, 19.0), (.35, 4.75, 14.62, 15.05)):
        lb(b, u0, u1, y0, y1, 0, .16, DRL, name="drl")
        lb(on, u0, u1, y0, y1, .18, .26, DRL_ON, name="drlon")
    lb(b, .4, 4.6, 13.75, 14.35, 0, .12, M.INDICATOR, name="indicator")
    # painted brow over the lamp, between bonnet and fender
    e = S(-36.6, shoulder(-36.6))
    V = [P(-39.2, 20.75, 9.45), P(-37.55, 20.6, 14.55), e, P(-36.6, e[1] + .62, 12.2), P(-39.2, 19.72, 9.45), P(-37.55, 19.72, 14.55), [e[0], 19.72, e[2]]]
    K.skin(b, V, [(0, 1, 3), (1, 2, 3), (0, 1, 5, 4), (1, 2, 6, 5)], PLAIN, out=(-.5, .8, .5), back=False, sym=True, name="brow", crease=25)


def bumper(b, on):
    """Plate steel bumper: centre with the winch, swept wings with lamp pods, red recovery points."""
    bx(b, -40.0, -37.6, 7.7, 9.9, -8.2, 8.2, STEELB, name="bumper")
    bx(b, -40.0, -37.6, 9.8, 12.2, 5.6, 8.2, STEELB, sym=True, name="bumper")
    bx(b, -38.0, -37.5, 9.8, 12.4, -5.7, 5.7, DARK, name="winchbay")
    plate(b, P(-40.0, 12.2, 8.1), P(-40.0, 8.3, 8.1), P(-36.4, 12.2, 14.9), 1.7, STEELB, out=(-1, 0, .5), under=STEELB, sym=True, name="wing")
    plate(b, P(-36.6, 12.2, 14.72), P(-36.6, 8.9, 14.72), P(-32.6, 12.2, 15.35), 1.0, STEELB, out=(0, 0, 1), under=STEELB, sym=True, name="wingend")
    bx(b, -39.7, -36.2, 12.15, 12.45, 5.4, 9.4, STEELB, sym=True, name="bumpertop")
    bx(b, -38.6, -33.0, 8.2, 9.8, 3.2, 4.8, SUB, sym=True, name="bracket")
    piv = P(-38.2, 10.3, 11.5)
    for g, o0, o1, mat, k in ((b, -.2, .35, GLOSS, 1.5), (b, .35, .5, lens(3, 2), 1.2), (on, .52, .6, lens(3, 2, True), 1.2)):
        g.box((piv[0] - o1, 10.3 - k * .62, piv[2] - k), (piv[0] - o0, 10.3 + k * .62, piv[2] + k), mat, rot_=(0, 27.9, 0), pivot=tuple(piv), sym=True, name="pod", density=7)
    # winch, fairlead, hook
    rope = M.Mat("synthrope", (206, 92, 30), pattern=lambda c: np.where((c.P[:, 2] / .4) % 1 < .5, .66, 1.12), grain=.05, dirt=.3)
    b.cyl(P(-39.0, 11.1, -.2), "z", .95, 4.6, rope, sides=12, name="drum")
    b.cyl(P(-39.0, 11.1, -3.7), "z", 1.2, 2.6, M.DARKMETAL, sides=12, name="winchmotor")
    b.cyl(P(-39.0, 11.1, 3.5), "z", 1.2, 2.8, M.BLACKMETAL, sides=12, name="winchgear")
    bx(b, -40.25, -39.95, 8.1, 9.6, -2.1, 2.1, M.ALU.but(name="fairlead", reflect=None), name="fairlead")
    bx(b, -40.3, -40.2, 8.55, 9.15, -1.4, 1.4, BORE, name="fairslot")
    b.beam(P(-40.2, 8.85, .2), P(-40.75, 8.4, .2), .35, .35, rope, name="rope")
    for p, q in ((P(-40.75, 8.8, .2), P(-40.7, 7.5, .2)), (P(-40.7, 7.5, .2), P(-40.7, 7.0, -.55)), (P(-40.7, 7.0, -.55), P(-40.7, 7.5, -1.05))):
        b.beam(p, q, .46, .42, RED, name="hook", ext=.12)
    for s in (-1, 1):
        bx(b, -40.9, -39.9, 8.3, 9.3, s * 5.9 - .3, s * 5.9 + .3, STEELB, name="shackletab")
        b.ring(P(-40.75, 8.35, s * 5.9), "z", 1.0, .4, .5, RED, sides=8, name="shackle")
    bars(b, [P(-39.4, 12.2, 7.4), P(-39.95, 13.3, 6.9), P(-39.95, 13.3, -6.9), P(-39.4, 12.2, -7.4)], .75, STEELB, name="hoop", ext=.2)


# ---------------------------------------------------------------- cab

DOORS = ((-11.0, 4.55), (4.85, 19.6))
SCREEN = P(-16.3, 23.1, 0), P(-6.9, 32.35, 0)
BACK = P(22.0, 22.8, 0), P(20.5, 32.0, 0)
A0, A1 = P(-16.6, 22.7, 14.1), P(-6.9, 32.6, 12.2)
RIBS = [7.9, 10.4, 13.2, 18.0, 20.2, 22.35]


def doors(b):
    num, back = M.lettering("42", (-2.6, 15.6), 1.02), M.lettering("42", (-2.28, 15.28), 1.02)

    def gfx(c):
        g = livery(c)
        if abs(c.n[2]) > .5 and c.P[:, 0].mean() < 4.6:
            g[back(c)] = 6
            g[num(c)] = 5
        return g
    for x0, x1 in DOORS:
        K.skin(b, [S(x, y) for y in RIBS for x in (x0, x1)], K.grid(6, 2), paint("door", graphics=gfx, asym=True), out=(0, 0, 1), back=False, sym=True, name="door", crease=8, density=5)
        hx = x1 - 2.4                                           # handle in a dished cup
        bx(b, hx - 1.7, hx + 1.4, 18.9, 19.9, 15.4, 15.76, GLOSS, sym=True, name="handlecup")
        bx(b, hx - 1.5, hx + 1.2, 19.15, 19.65, 15.6, 16.05, PLAIN, sym=True, name="handle")
        bx(b, x0 + .1, x1 - .1, 8.4, 9.9, 14.9, 15.5, BLK, sym=True, name="cladding")
    bx(b, -11.0, 19.7, 7.9, 22.0, 14.37, 14.47, DARK, sym=True, name="doorcore", density=2, skip=("north",))
    # sills, running boards
    bx(b, -11.2, 22.4, 6.6, 7.9, 13.0, 14.6, BLK, sym=True, name="sill")
    bx(b, -10.6, 24.6, 6.0, 6.75, 13.5, 16.3, BLK, sym=True, name="board")
    for x0, x1 in ((-9.6, 3.4), (5.4, 18.4)):
        bx(b, x0, x1, 6.72, 6.86, 14.75, 16.1, CHEQ, sym=True, name="tread")
    bx(b, -10.5, 24.5, 6.1, 6.6, 16.2, 16.42, GUN, sym=True, name="boardtrim")
    for x in (-8, 6, 20):
        bx(b, x - .5, x + .5, 5.5, 6.1, 4.6, 14.5, SUB, sym=True, name="boardbracket")
    K.skin(b, [S(x, y) for y in RIBS for x in (19.85, 22.45)], K.grid(6, 2), BODY, out=(0, 0, 1), back=False, sym=True, name="corner", crease=8)
    bx(b, 21.75, 22.35, 7.0, 22.6, -14.4, 14.4, PLAIN, name="cabback", face_mats={"west": SOFT}, density=3)


def greenhouse(b):
    g = glass_h
    bx(b, -15.6, 22.2, 22.25, 22.75, 14.15, 15.05, GLOSS, sym=True, name="belt")
    b.beam(A0, A1, 1.35, 1.25, PLAIN, sym=True, name="pillarA", ext=.25)
    b.beam(A0 + [1.0, .1, -.2], A1 + [.9, -.3, -.15], 1.5, .9, SOFT2, sym=True, name="pillartrim")
    b.beam(P(-7.2, 32.55, 12.25), P(20.4, 32.55, 12.25), 1.3, 1.0, PLAIN, sym=True, name="roofrail")
    for x in (4.05, 5.35):
        b.beam(P(x, 22.6, g(22.6, .1)), P(x, 32.1, g(32.1, .1)), .55, .95, GLOSS, up=(1, 0, 0), sym=True, name="pillarB")
    b.beam(P(4.7, 22.5, g(22.5, -.55)), P(4.7, 32.2, g(32.2, -.55)), .6, 2.6, SOFT2, up=(1, 0, 0), sym=True, name="pillarBtrim")
    V = [P(18.6, 22.6, g(22.6, .32)), P(22.45, 22.6, g(22.6, .32)), P(20.95, 32.3, g(32.3, .32)), P(17.7, 32.3, g(32.3, .32))]
    K.poly(b, V, PLAIN, out=(0, 0, 1), back=False, sym=True, name="pillarC")
    K.poly(b, [q - [0, 0, .75] for q in V], SOFT2, out=(0, 0, -1), back=False, sym=True, rim=False, name="pillarCtrim")
    b.beam(V[1] - [.35, 0, .55], V[2] - [.35, 0, .55], 1.1, .7, PLAIN, up=(1, 0, 0), sym=True, name="pillarCback")
    b.beam(P(18.35, 22.7, g(22.7, .1)), P(17.5, 32.1, g(32.1, .1)), .5, .7, GLOSS, up=(1, 0, 0), sym=True, name="doorframe")
    b.beam(P(-7.0, 32.0, g(32.0, .1)), P(17.6, 32.0, g(32.0, .1)), .5, .5, GLOSS, sym=True, name="doorframe")
    # side windows
    slope = (A1 - A0)[0] / (A1 - A0)[1]

    def inside(x, y):
        return (x > A0[0] + (y - A0[1]) * slope + 1.3) & (y > 22.8) & (y < 31.7)
    for x0, x1, at in ((-15.4, 3.6, ((25.2, .28), (26.2, .11))), (5.8, 18.0, ((38.6, .28), (39.6, .11)))):
        m = pane("sideglass", at, inside)
        plate(b, P(x0, 22.6, g(22.6)), P(x0, 32.0, g(32.0)), P(x1, 22.6, g(22.6)), .1, m, out=(0, 0, 1), under=m, sym=True, name="sidewindow", density=4)
    # windscreen with a ceramic edge that breaks up into dots
    a, e = SCREEN
    m = pane("screen", ((39.7, .2), (15.2, .3), (14.2, .12)))
    plate(b, a + [0, 0, -13.2], e + [0, 0, -13.2], a + [0, 0, 13.2], .12, m, out=(-1, 1, 0), under=m, name="windscreen", density=4)
    d = (e - a) / np.linalg.norm(e - a)
    n = np.array([-d[1], d[0], 0])

    def dots(c):
        t = c.st[:, 0]
        i, j = np.floor(c.P[:, 2] / .25), np.floor(t / .25)
        return (t < .5) | ((i + j) % 2 < 1) & (t < 1.0)
    b._add([Part(b._name("frit"), e + n * .05 - d * .62, (.62, .05, 12.0), np.stack([-d, n, np.cross(-d, n)], 1), GLOSS.but(name="frit", edge=0, alpha=dots), density=4,
                 skip=("north", "south", "east", "west"))], False)
    b.beam(a + [0, 0, -13.4] - d * .1, a + [0, 0, 13.4] - d * .1, .9, .45, GLOSS, up=n, name="screenbase")
    b.beam(e + [0, 0, -12.0], e + [0, 0, 12.0], .8, .5, GLOSS, up=n, name="screentop")
    bx(b, -7.0, -5.8, 31.9, 32.95, -12.0, 12.0, PLAIN, name="frontheader")
    # cowl with wipers
    plate(b, P(-17.4, 22.95, -13.2), P(-15.2, 23.25, -13.2), P(-17.4, 22.95, 13.2), .5, BLK.but(name="cowl", pattern=lambda c: np.where((c.P[:, 2] / .8) % 1 < .4, .55, 1.05)), under=DARK, name="cowl")
    for h in (9.2, -2.2):
        p = a + d * 2.0 + n * .34 + [0, 0, h - 4.4]
        b.beam(a + n * .3 + [0, 0, h], p, .28, .22, BLK, up=n, name="wiperarm")
        b.beam(p + [0, 0, 3.6] - d * .3, p + [0, 0, -3.8] + d * .35, .2, .3, BLK, up=n, name="wiperblade")
    # rear window: frame, sliding middle pane
    a, e = BACK
    n = np.array([1, .15, 0]) / math.hypot(1, .15)
    m = pane("rearglass", ((36.8, .4), (38.2, .14), (17.5, .3)))
    plate(b, a + [0, 0, -12.6], e + [0, 0, -12.6], a + [0, 0, 12.6], .12, m, out=(1, 0, 0), under=m, name="rearwindow", density=4)
    for h, h1 in ((3.7, 3.7), (12.6, 11.9)):
        b.beam(a + [0, 0, h], e + [0, 0, h1], .6, .5, GLOSS, up=n, sym=True, name="rearframe")
    for q in (a, e):
        b.beam(q + [0, 0, -12.8], q + [0, 0, 12.8], .7, .5, GLOSS, up=n, name="rearframe", ext=.1)
    bx(b, 20.2, 21.3, 32.1, 32.9, -11.9, 11.9, PLAIN, name="rearheader")


def roof(b, on):
    V = []
    st = [(-7.6, 32.55), (-5.6, 33.25), (1.0, 33.75), (10, 33.85), (18, 33.6), (21.4, 32.9)]
    for x, y in st:
        half = [(12.95, y - (.15 if x in (-7.6, 21.4) else .62)), (12.0, y - .1), (8.6, y + .1), (8.0, y - .12), (4.4, y - .05), (3.8, y + .2)]
        V += [P(x, yy, h) for h, yy in half] + [P(x, yy, -h) for h, yy in half[::-1]]
    K.skin(b, V, K.grid(len(st), 12), paint("roof"), out=lambda c: (0, 1, (c[2] - 8) * .06), back=False, name="roof", density=3.4, crease=30)
    # panorama glass between the ribs, fin
    for x0, x1 in ((-2.6, 5.7), (6.0, 14.6)):
        bx(b, x0, x1, 33.7, 34.14, -7.6, 7.6, GLOSS.but(name="roofglass", pattern=lambda c: 1 + .8 * (np.abs((c.P[:, 0] + c.P[:, 2]) % 13 - 5) < .5)), name="roofglass")
    bx(b, 17.0, 19.9, 33.6, 34.35, -.4, .4, GLOSS, name="fin")
    bx(b, 18.1, 19.8, 34.3, 34.9, -.3, .3, GLOSS, name="fin")
    # lamp bar: straight middle, swept ends, on four feet
    X, Y = -4.9, 34.85
    for h0, h1, x1, k in ((-5.6, 5.6, X, 6), (5.6, 10.9, X + 1.35, 3)):
        c0, c1 = P(X, Y, h0), P(x1, Y, h1)
        c, L = (c0 + c1) / 2, np.linalg.norm(c1 - c0) / 2
        ang = math.degrees(math.atan2(x1 - X, h1 - h0))
        for grp, o0, o1, hy, mat, nm in ((b, -1.1, 0, .62, BLK, "ledbar"), (b, 0, .1, .44, lens(k * 2), "ledbarlens"), (on, .12, .2, .44, lens(k * 2, 1, True), "ledbaron")):
            grp.box(c + [-o1, -hy, -L + .03], c + [-o0, hy, L - .03], mat, rot_=(0, ang, 0), pivot=tuple(c), sym=x1 != X, name=nm, density=6)
    for h in (4.0, 9.6):
        bx(b, X + .6, X + 2.2, 33.2, 34.5, h - .35, h + .35, BLK, sym=True, name="barfoot")


def mirrors(b):
    b.beam(P(-11.6, 23.3, 14.4), P(-11.8, 23.6, 15.9), .9, .5, BLK, sym=True, name="mirrorarm")
    bx(b, -12.9, -11.35, 22.95, 27.0, 15.35, 17.5, GLOSS, sym=True, name="mirror")
    bx(b, -13.05, -12.8, 25.5, 26.9, 15.45, 17.42, PLAIN, sym=True, name="mirrorcap")
    bx(b, -13.0, -12.85, 24.7, 25.05, 15.7, 17.4, M.INDICATOR, sym=True, name="mirrorblinker")
    bx(b, -11.4, -11.28, 24.35, 26.75, 15.5, 17.35, M.MIRROR, sym=True, name="mirrorglass")
    bx(b, -11.4, -11.28, 23.15, 24.2, 15.5, 17.35, M.MIRROR, sym=True, name="mirrorglass")
    K.poly(b, [P(-14.9, 22.75, 14.62), P(-11.5, 22.75, 14.62), P(-11.5, 25.9, 14.0)], GLOSS, out=(0, 0, 1), sym=True, name="mirrorsail")


# ---------------------------------------------------------------- interior

def _map(c):
    """Navigation on the centre screen: roads, a lake, the route, a row of buttons."""
    y, h = c.P[:, 1], c.P[:, 2] - 8
    o = np.tile(np.array([34.0, 44, 40]), (len(y), 1))
    if c.n[0] < .5:
        return o * .6
    o[M.vnoise(c.P, 1.6, 4) > .62] = (40, 74, 52)
    o[np.hypot(h + 1.2, (y - 20.2) * 1.3) < 1.0] = (44, 92, 140)
    for a, at, w in ((.5, 19.0, .16), (-1.4, 20.6, .12), (2.6, 18.6, .12)):
        o[np.abs(y - at - a * h * .4) < w] = (120, 126, 120)
    o[np.abs(h - .9 - .35 * np.sin(y * 1.3)) < .2] = (250, 178, 40)
    o[np.hypot(h - 1.1, y - 19.4) < .42] = (250, 250, 250)
    o[np.hypot(h - 1.1, y - 19.4) < .28] = (40, 130, 250)
    o[(y > 21.75) | (y < 17.55)] = (18, 20, 26)
    o[(np.abs(y - 17.05) < .27) & (((h + 3) / 1.0) % 1 < .6)] = (90, 150, 220)
    return o


def _cluster(c):
    y, h = c.P[:, 1] - 19.3, c.P[:, 2] - 8 - DRIVER
    o = np.tile(np.array([20.0, 25, 40]), (len(y), 1))
    if c.n[0] < .4:
        return o
    for m, col in ((-1.6, (238, 74, 44)), (1.6, (70, 170, 250))):
        r, a = np.hypot(h - m, y), np.degrees(np.arctan2(y, m - h))
        arc = (a > -40) | (a < -140)
        o[(r > 1.0) & (r < 1.2) & arc] = col
        o[(r > .72) & (r < .95) & ((a / 24) % 1 < .35) & arc] = (220, 224, 230)
        o[(np.abs((h - m) * .6 + y * .8) < .09) & (r < .85) & (y > -.05)] = (250, 250, 250)
    o[(np.abs(h) < .3) & (np.abs(y) < .5)] = (120, 220, 120)
    o[(np.abs(h) < .3) & (np.abs(y - 1.0) < .1)] = (250, 170, 40)
    return o


def _film(h0, y0):
    """What runs on the screens in the back: a sunset over hills."""
    def f(c):
        y, h = c.P[:, 1] - y0, c.P[:, 2] - 8 - h0
        o = np.stack([np.interp(y, [.7, 3.0], v) for v in ((250, 60), (150, 84), (70, 150))], 1)
        o[np.hypot(h - .5, y - 1.7) < .5] = (255, 236, 150)
        o[y < 1.35 + .3 * np.sin(h * 2.2)] = (44, 84, 48)
        o[y < 1.0 + .2 * np.sin(h * 3 + 2)] = (24, 48, 32)
        return o
    return f


def _seam(q):
    return (np.abs(q.P[:, 0] + 12.35) < .12) & ((q.P[:, 2] / .8) % 1 < .6) & (q.n[1] > .5)


def dash(b):
    d = DRIVER
    bx(b, -16.4, -11.7, 21.3, 22.35, -14.0, 14.0, SOFT.but(name="dashtop", pattern=over((_seam, (206, 150, 98)))), name="dashtop")
    b.cyl(P(-11.75, 21.75, 0), "z", .55, 28.0, SOFT, sides=8, caps=False, name="dashroll")
    bx(b, -12.9, -12.1, 17.8, 21.4, -14.0, 14.0, SOFT2, name="dash")
    bx(b, -16.4, -10.9, 18.5, 22.3, 13.9, 14.5, SOFT, sym=True, name="cowlside")
    bx(b, -12.8, -10.9, 7.0, 18.6, 13.9, 14.5, SOFT, sym=True, name="cowlside")
    bx(b, -13.0, -11.75, 17.2, 18.0, -14.0, 14.0, TANP, name="dashband")
    bx(b, -13.0, -11.95, 18.0, 18.3, -14.0, 14.0, BRUSH, name="dashtrim")
    bx(b, -12.9, -12.6, 13.4, 17.4, -14.0, 14.0, SOFT, name="dashlow")
    vent = GLOSS.but(name="vent", pattern=M.fins(.42, .4, 1, .4))
    for h0, h1 in ((11.6, 13.6), (-5.6, -3.7), (-13.6, -11.6)):
        bx(b, -12.1, -11.9, 18.9, 20.9, h0, h1, vent, name="vent")
    bx(b, -12.1, -11.98, 18.75, 20.95, -11.2, -6.0, BRUSH, name="dashpanel")
    bx(b, -12.0, -11.92, 19.3, 20.4, -10.4, -6.8, cut("FALX", (0, 20.35, 8 - 6.95), (0, 0, -1), (0, -1, 0), .22, M.WHITE.but(name="dashname", color=(40, 41, 46), dirt=0)), name="dashname",
       density=10, skip=THIN + ("west",))
    bx(b, -12.65, -12.45, 14.2, 16.9, -12.2, -4.4, SOFT2, name="glovebox")
    bx(b, -12.5, -12.3, 16.1, 16.5, -9.2, -7.4, BRUSH, name="glovelatch")
    # instruments under a brow
    tilt = dict(rot_=(0, 0, 24), pivot=tuple(P(-11.1, 19.5, d)))          # both screens look up to the driver
    b.box(P(-11.9, 17.95, d - 3.3), P(-11.1, 21.05, d + 3.3), GLOSS, name="binnacle", **tilt)
    b.box(P(-11.12, 18.1, d - 3.1), P(-11.0, 20.9, d + 3.1), M.Mat("cluster", (20, 22, 28), pattern=_cluster, glow=150, **LCD), name="cluster", density=9, **tilt)
    bx(b, -14.0, -11.2, 21.9, 22.6, d - 3.7, d + 3.7, SOFT, name="brow")
    # centre screen and controls
    tilt = dict(rot_=(0, 0, 12), pivot=tuple(P(-11.2, 19.4, 0)))
    b.box(P(-12.0, 16.2, -3.1), P(-11.2, 22.75, 3.1), GLOSS, name="tablet", **tilt)
    b.box(P(-11.22, 16.5, -2.85), P(-11.1, 22.5, 2.85), M.Mat("navi", (30, 36, 40), pattern=_map, glow=130, **LCD), name="navi", density=8, **tilt)
    bx(b, -12.6, -11.5, 13.0, 16.2, -3.1, 3.1, SOFT2, name="stack")
    for h in (-2.0, 0, 2.0):
        b.cyl(P(-11.35, 15.3, h), "x", .55, .5, BRUSH, sides=8, name="knob")
    for k in range(6):
        h = -2.5 + k
        bx(b, -11.55, -11.38, 13.7, 14.3, h - .36, h + .36, M.Mat("amberkey", (222, 132, 40), **LCD) if k == 3 else GLOSS, name="key")
    # grab handle in front of the passenger's hands
    b.tube(P(HAND[0] - .1, HAND[1], -d - 3.1), P(HAND[0] - .1, HAND[1], -d + 3.1), .42, HIDE, sides=8, name="grabbar")
    for e in (-3.1, 3.1):
        b.tube(P(HAND[0] - .1, HAND[1], -d + e), P(-12.2, HAND[1] - .1, -d + e), .42, HIDE, sides=4, name="grabstem", ext=.2)
    for h, w in ((d + .7, 1.7), (d - 2.4, 1.1)):
        b.beam(P(-12.6, 13.4, h), P(-11.2, 10.0, h), .35, .35, M.DARKMETAL, name="pedalarm")
        b.beam(P(-11.6, 10.9, h), P(-10.8, 9.0, h), w, .3, BRUSH, up=(1, .6, 0), name="pedal")


def console(b):
    bx(b, -12.6, -2.2, FLOOR, 12.8, -2.5, 2.5, SOFT, name="console")
    bx(b, -11.6, -2.45, 12.75, 12.95, -2.1, 2.1, GLOSS, name="consoletop")
    bx(b, -2.4, 5.0, FLOOR, 13.2, -2.5, 2.5, SOFT, name="console")
    bx(b, -2.3, 4.8, 13.1, 14.4, -2.3, 2.3, TAN, name="consolelid")
    b.beam(P(-8.4, 12.9, 0), P(-8.7, 14.6, 0), .5, .5, STEEL, up=(1, 0, 0), name="shifter")
    b.box(P(-9.5, 14.4, -.75), P(-7.9, 15.3, .75), HIDE, rot_=(0, 0, 8), name="shiftknob")
    for x in (-5.8, -3.6):
        b.cyl(P(x, 12.95, .95), "y", .85, .12, STEEL, cap=BORE, sides=8, name="cupholder")
    b.cyl(P(-5.8, 14.1, .95), "y", .72, 2.4, STEEL.but(name="flask", color=(58, 96, 88)), sides=8, name="flask")
    b.cyl(P(-5.8, 15.5, .95), "y", .6, .5, STEEL, sides=8, name="flaskcap")
    bx(b, -5.0, -3.0, 12.93, 13.1, -1.7, -.5, M.Mat("phone", (22, 23, 27), **LCD), name="phone")


def steering(b, v):
    """Steering wheel in front of the driver's hands; it spins about its column (local z)."""
    q = v.group("SteeringWheel", P(HAND[0], HAND[1] + .05, DRIVER), rest=(-90, 62, 0))
    ax, c = q.R @ np.array([0, 0, 1.0]), q.pivot
    q.ring(c, ax, 3.3, .55, .62, M.GRIP.but(name="wheelrim", pattern=None, color=(40, 40, 45)), sides=16, name="rim")
    up, side = np.array([-ax[1], ax[0], 0]), np.array([0, 0, 1.0])
    for k in (-side, side):
        q.beam(c + k * .6 - ax * .2, c + k * 2.95, 1.0, .3, HIDE, up=ax, name="spoke")
        q.beam(c + k * 1.3 + ax * .02, c + k * 2.5 + ax * .12, .5, .16, BRUSH, up=ax, name="spokekeys")
    q.beam(c - up * .5 - ax * .3, c - up * 2.95, .9, .26, BRUSH, up=ax, name="spoke")
    q._add([Part(q._name("airbag"), c, (1.0, .35, 1.25), np.stack([up, ax, np.cross(up, ax)], 1), HIDE)], False)
    q.cyl(c + ax * .36, ax, .42, .12, paint("horn", dirt=0), sides=8, name="badge")
    b.tube(c - ax * .5, c - ax * 3.0, .55, SOFT, sides=8, name="column")
    for s, l in ((1, 2.6), (-1, 2.4)):
        b.beam(c - ax * 1.2 + side * .4 * s, c - ax * 1.0 + side * l * s + up * .5, .26, .26, BLK, name="stalk")


def trim(b):
    """Floor, door cards, roof lining."""
    bx(b, -11.4, 21.8, 6.5, FLOOR, -14.2, 14.2, SUB, name="floor", face_mats={"up": CARPET}, density=2.5)
    for x0, x1 in ((-11.0, -2.0), (6.0, 11.0)):
        bx(b, x0, x1, FLOOR, FLOOR + .14, 3.0, 13.0, MATT, sym=True, name="mat", density=4)
    for k, (x0, x1) in enumerate(DOORS):
        x0, x1 = x0 + .1, x1 - .1
        a = x0 + (3.6 if k == 0 else 2.4)
        kw = dict(sym=True, skip=("south",))
        bx(b, x0, x1, 7.5, 22.3, 13.95, 14.36, SOFT, name="doorcard", density=3.2, **kw)
        bx(b, x0 + .3, x1 - .3, 18.2, 21.6, 13.75, 14.0, SOFT2, name="doorupper", **kw)
        bx(b, x0 + .6, x1 - .6, 16.7, 18.0, 13.7, 14.0, TAN, name="doorinsert", **kw)
        bx(b, x0 + .3, x1 - .3, 18.05, 18.25, 13.65, 14.0, BRUSH, name="doortrim", **kw)
        bx(b, a, x1 - 1.2, 15.5, 16.4, 12.75, 14.0, HIDE, name="armrest", **kw)
        bx(b, a + .2, a + 2.2, 16.36, 16.52, 13.0, 13.6, GLOSS, sym=True, name="switches")
        bx(b, x0 + .8, x0 + 2.6, 19.4, 20.1, 13.55, 13.8, STEEL, sym=True, name="inhandle")
        bx(b, x0 + 1.0, x1 - 2.0, 8.0, 10.8, 13.2, 14.0, SOFT2, name="pocket", **kw)
        cone = GLOSS.but(name="speaker", pattern=lambda c: np.where(((c.st[:, 0] / .4) % 1 < .5) & ((c.st[:, 1] / .4) % 1 < .5), .5, 1.25))
        disc(b, P(x0 + 3.1, 13.0, 13.92), "z", 1.5, .14, cone, sym=True, name="speaker", density=6)
    bx(b, -6.2, 20.4, 32.35, 32.6, -11.7, 11.7, LINING, name="lining", density=2.5)
    for s in (-1, 1):
        b.box(P(-5.7, 31.95, s * DRIVER - 3.4), P(-2.9, 32.3, s * DRIVER + 3.4), LINING.but(name="visor", color=(166, 163, 156)), rot_=(0, 0, 5), name="visor")
    bx(b, -2.4, .4, 32.05, 32.4, -1.7, 1.7, SOFT2, name="domeconsole")
    bx(b, -1.9, -.1, 31.97, 32.06, -1.3, 1.3, M.LAMP.but(name="dome", ao=0, glow=40), name="domelamp")
    b.beam(P(-8.0, 31.4, 0), P(-7.0, 30.3, 0), .4, .3, BLK, name="mirrorstem")
    bx(b, -7.2, -6.75, 28.95, 30.35, -2.6, 2.6, GLOSS, name="innermirror", face_mats={"east": M.MIRROR.but(reflect=None)})
    for x in (-3.0, 9.4):
        bars(b, [P(x, 31.8, 11.4), P(x + .3, 31.1, 11.25), P(x + 3.6, 31.1, 11.25), P(x + 3.9, 31.8, 11.4)], .42, SOFT2, sym=True, name="grip", ext=.1)


def seat(b, x, y, h, w, rest=(27.6, 31.2), front=True):
    """One place; x / y: origin of the seated pose, h: its centre, w: half width."""
    X, Y = x + 17.35, y + 9.6                      # the sitter's back and seat
    hide = {f: HIDE for f in ("north", "south", "east", "west", "down")}
    ends = {"north": HIDE, "south": HIDE}
    b.beam(P(X - .2, Y - 1.2, h), P(X - 10.0, Y - .85, h), 2 * w - 2.0, 2.3, QUILT, name="cushion", face_mats=hide)
    b.beam(P(X - 9.7, Y - 1.15, h), P(X - 10.4, Y - 1.5, h), 2 * w - 1.0, 2.0, TANP, name="cushionroll", face_mats=ends)
    a, c = P(X + .75, Y - .2, h), P(X + 1.15, 27.4 + y - SEAT_Y, h)
    b.beam(a, c, 2 * w - 2.2, 1.6, QUILT, up=(-1, 0, 0), name="back", face_mats=hide)
    for s in (-1, 1):
        b.beam(P(X - .4, Y - 1.1, h + s * (w - .6)), P(X - 9.6, Y - .7, h + s * (w - .6)), 1.2, 2.9, HIDE, name="bolster")
        b.beam(a + [-.35, .2, s * (w - .65)], c + [-.3, -1.6, s * (w - .85)], 1.3, 2.2, HIDE, up=(-1, 0, 0), name="backbolster")
        b.beam(P(X + .65, rest[0] - 1.4, h + s * 1.1), P(X + .65, rest[0] + .6, h + s * 1.1), .3, .3, STEEL, up=(1, 0, 0), name="reststem")
    b.box(P(X - .5, rest[0], h - 2.3), P(X + 1.15, rest[1], h + 2.3), HIDE, name="headrest", face_mats={"west": TAN})
    if front:
        bx(b, X + 1.1, X + 1.35, rest[0] + .5, rest[1] - .4, h - 2.0, h + 2.0, GLOSS, name="seatscreen")
        bx(b, X + 1.33, X + 1.42, rest[0] + .7, rest[1] - .6, h - 1.8, h + 1.8, M.Mat("film", (40, 70, 110), pattern=_film(h, rest[0]), glow=110, **LCD), name="film", density=8)
        b.beam(P(X + 1.85, Y - .4, h), P(X + 2.15, 26.6, h), 2 * w - .8, .5, SOFT2, up=(1, 0, 0), name="seatback")
        b.beam(P(X + 2.2, Y + .4, h), P(X + 2.32, Y + 5.4, h), 2 * w - 2.6, .4, SOFT, up=(1, 0, 0), name="backpocket")
        bx(b, X - 9.4, X + .6, FLOOR, Y - 2.2, h - w + .7, h + w - .7, DARK, name="seatbase", density=2.5)
        for e in (-1, 1):
            m = h + e * (w - 1.0)
            bx(b, X - 10.0, X + 1.6, FLOOR, FLOOR + .6, m - .3, m + .3, STEEL, name="seatrail")


def seats(b):
    for s in (-1, 1):
        seat(b, SEAT_X, SEAT_Y, s * DRIVER, 4.6)
        seat(b, REAR_X, SEAT_Y, s * REAR_H, 4.9, rest=(26.8, 30.4), front=False)
        x = SEAT_X + 17.35                                      # belts, buckles
        bx(b, x - 1.6, x - .9, 13.8, 15.2, s * 2.75 - .3, s * 2.75 + .3, RED, name="buckle")
        b.beam(P(4.6, 29.6, s * 12.35), P(3.6, 14.5, s * 12.9), 1.0, .16, BELT, up=(0, 0, 1), name="belt")
        bx(b, 4.2, 5.2, 29.2, 30.1, s * 12.2 - .3, s * 12.2 + .3, BLK, name="beltguide")
        b.beam(P(19.0, 26.8, s * 10.6), P(18.5, 14.9, s * 11.4), 1.0, .16, BELT, up=(-1, 0, 0), name="belt")
        for h in (2.6, 3.4):
            bx(b, 17.6, 18.3, 14.2, 15.3, s * h - .25, s * h + .25, RED if h < 3 else BLK, name="buckle")
        hx, d = x + 3.15, s * DRIVER                            # grab handle for the rear passengers
        b.tube(P(hx, 18.4, d - 2.2), P(hx, 18.4, d + 2.2), .36, HIDE, sides=8, name="backgrab")
        for e in (-2.2, 2.2):
            b.tube(P(hx, 18.4, d + e), P(hx - 1.2, 18.4, d + e), .36, HIDE, sides=4, name="backgrab", ext=.15)
    seat(b, REAR_X - 1.0, SEAT_Y, 0, 2.95, rest=(26.6, 29.0), front=False)
    bx(b, 9.6, 21.4, 10.3, 12.4, -13.4, 13.4, SOFT, name="benchbase", density=2.5)
    bx(b, 11.5, 21.4, FLOOR, 10.4, -12.4, 12.4, DARK, name="benchbox", density=2.5)
    bx(b, 20.3, 21.72, 12.0, 27.2, -13.4, 13.4, SOFT, name="benchback", density=2.5)


# ---------------------------------------------------------------- bed

def bed(b, wheel_parts):
    arch_side(b, RX, BX0, BX1, 7.8, 9.4, lambda x: RAIL, "bedside")
    flare(b, RX, 7.9, 9.4)
    liner(b, RX, 7.8, 9.4, 8.95, ((27.4, 46.2, 12.4, 18.4),))
    kw = dict(name="bedfloor", face_mats={"down": SUB}, density=3)
    bx(b, BX0 + .3, BX1 - .8, 13.95, BEDY, -8.7, 8.7, LINER, **kw)
    for x0, x1 in ((BX0 + .3, 27.4), (46.2, BX1 - .8)):
        bx(b, x0, x1, 13.95, BEDY, 8.7, 13.6, LINER, sym=True, **kw)
    for h in np.arange(-8.0, 8.1, 2.0):
        bx(b, BX0 + 1.0, BX1 - .9, BEDY - .05, BEDY + .26, h - .55, h + .55, LINER, name="floorrib", density=3, skip=("down",))
    # liner walls, wheelhouses, rails
    for x0, x1, y in ((BX0 + .4, 27.4, BEDY), (27.4, 29.0, 16.1), (29.0, 44.6, 18.4), (44.6, 46.2, 16.1), (46.2, BX1 - .7, BEDY)):
        bx(b, x0, x1, y, 22.9, 13.35, 13.65, LINER.but(edge=0), sym=True, name="linerside", density=3, skip=("south",))
    for x in (25.2, 47.3, 49.9):
        bx(b, x - .5, x + .5, BEDY, 22.6, 13.05, 13.4, LINER, sym=True, name="linerrib", skip=("south",))
    for x0, x1, y1 in ((27.3, 28.9, 16.2), (44.7, 46.3, 16.2), (28.9, 30.9, 18.0), (42.7, 44.7, 18.0), (30.9, 42.7, 18.75)):
        bx(b, x0, x1, BEDY, y1, 8.6, 13.4, LINER, sym=True, name="wheelhouse", density=3, skip=("south", "down"))
    bx(b, BX0, BX1 - .4, 22.75, RAIL + .22, 12.95, 14.75, BLK, sym=True, name="bedrail")
    bx(b, BX0 + 2, BX1 - 1.6, RAIL + .2, RAIL + .38, 13.45, 14.25, GUN, sym=True, name="cargotrack")
    for x in (30, 45, 49):
        bx(b, x - .55, x + .55, RAIL + .3, RAIL + .75, 13.4, 14.3, STEEL, sym=True, name="cleat")
    bx(b, BX0, BX0 + .5, 13.0, RAIL, -14.6, 14.6, PLAIN, name="bulkhead", face_mats={"east": LINER, "west": DARK}, density=3)
    bx(b, BX0 - .1, BX0 + .9, 22.75, RAIL + .22, -13.6, 13.6, BLK, name="bedrail")
    for h in (-9, -4.5, 0, 4.5, 9):
        bx(b, BX0 + .45, BX0 + .8, BEDY, 22.7, h - .5, h + .5, LINER, name="headrib")
    for x in (25.2, 48.6):                                      # tie-down rings
        bx(b, x - .6, x + .6, 16.6, 17.8, 12.95, 13.1, STEEL, sym=True, name="ringplate")
        b.ring(P(x, 16.9, 12.75), "z", .6, .2, .25, STEEL, sides=6, sym=True, name="tiering")
    bx(b, 23.9, 26.6, 18.7, 21.3, 15.0, side_h(18.7) + .1, PLAIN, name="fueldoor")
    flap(b, 46.4, 3.6, 9.0, 11.0, 15.6)
    rack(b)
    # spare wheel standing behind the bulkhead: the left rear wheel once more, its outside towards the tail
    at, R = P(26.75, BEDY + .26 + WR, -4.9), rot(0, 90, 0)
    for p in wheel_parts:
        if not p.name.startswith("brakedisc"):
            q = p.copy("spare" + p.name)
            q.c, q.R = at + R @ (p.c - P(RX, WY, WH)), R @ p.R
            b.parts.append(q)
    b.tube(P(BX0 + .5, at[1], -4.9), P(28.9, at[1], -4.9), .35, STEEL, sides=4, name="sparebolt")
    b.cyl(P(29.3, at[1], -4.9), "x", 1.0, .5, RED, sides=8, name="sparenut")


def rack(b):
    """Chase rack behind the cab with two work lamps."""
    T = BLK.but(name="rack", color=(34, 35, 39), edge=.2)
    x, y = 24.4, 31.3
    bars(b, [P(x, RAIL + .2, 13.6), P(x, y - 1.2, 12.6), P(x, y, 11.4), P(x, y, -11.4), P(x, y - 1.2, -12.6), P(x, RAIL + .2, -13.6)], 1.15, T, name="rackhoop", ext=.12)
    bars(b, [P(x, y - 1.7, 12.55), P(40.5, RAIL + .5, 13.8)], 1.0, T, sym=True, name="rackleg", ext=0)
    bars(b, [P(x, 27.2, 13.1), P(31.6, 27.0, 13.35)], .7, T, sym=True, name="rackbrace", ext=0)
    for x0, x1 in ((x - 1.1, x + 1.5), (39.0, 42.2)):
        bx(b, x0, x1, RAIL + .2, RAIL + .6, 12.7, 14.7, T, sym=True, name="rackfoot")
    for h in (-9.4, 9.4):
        bx(b, x + .5, x + 1.5, y - 1.9, y - .4, h - 1.3, h + 1.3, GLOSS, name="workhousing")
        bx(b, x + 1.5, x + 1.62, y - 1.75, y - .55, h - 1.15, h + 1.15, lens(3, 2), name="worklens", density=6)


def tail(b, on, brake):
    # tailgate: pressed frame, black field with the name in raised letters
    bx(b, BX1 - .9, BX1 - .1, 13.7, 22.9, -13.2, 13.2, PLAIN, name="gate", face_mats={"west": LINER}, density=3.4)
    for a in ((13.6, 15.4, -13.2, 13.2), (20.9, 22.95, -13.2, 13.2), (15.3, 21.0, -13.2, -10.4), (15.3, 21.0, 10.4, 13.2)):
        bx(b, BX1 - .5, BX1 + .28, *a, PLAIN, name="gateframe")
    bx(b, BX1 - .2, BX1 + .02, 15.3, 21.0, -10.5, 10.5, GLOSS, name="gatefield")
    px = 1.02
    w = 15 * px
    for x, mat in ((BX1 + .10, paint("gateshade", "dark")), (BX1 + .32, M.WHITE.but(name="gateletter", color=(222, 224, 226), dirt=.3))):
        bx(b, x - .1, x, 15.5, 20.8, -w / 2 - .1, w / 2 + .1, cut("FALX", (0, 20.7, 8 + w / 2), (0, 0, -1), (0, -1, 0), px, mat), name="gatename", density=6, skip=THIN + ("west",))
    bx(b, BX1 - 1.0, BX1 + .55, 22.7, RAIL + .25, -13.0, 13.0, BLK, name="gatetop")
    bx(b, BX1 + .5, BX1 + .62, 22.85, 23.3, -4.2, 4.2, SMOKED, name="brake3")
    bx(brake, BX1 + .63, BX1 + .70, 22.85, 23.3, -4.2, 4.2, M.BRAKE_ON.but(name="brake3on", pattern=_led(12)), name="brake3on")
    bx(b, BX1 + .2, BX1 + .42, 21.35, 22.35, -2.3, 2.3, GLOSS, name="gatehandle")
    bx(b, BX1 + .4, BX1 + .55, 21.45, 21.8, -.4, .4, BORE, name="camera")
    # lamps: dark blocks round the corners with a red bracket and the brake field
    x0, x1, h0, h1 = BX1 - 1.7, BX1 + .42, 13.3, 15.95
    bx(b, x0, x1, 14.2, 22.6, h0, h1, GLOSS, sym=True, name="taillamp")
    for g, m, e in ((b, TAILD, 0), (on, M.TAIL_ON.but(name="tailon", pattern=None), .08)):
        f = .15 if e else 0
        for y0, y1, a, c in ((21.6, 22.3, h0 + .25, h1 - .72), (14.5, 15.1, h0 + .25, h1 - .72), (14.5, 22.3, h1 - .7, h1 - .1)):
            bx(g, x1 + f, x1 + .14 + e, y0, y1, a, c, m, sym=True, name="tail")
        bx(g, x0 + .9, x1 - .2, 21.6, 22.3, h1 + f, h1 + .14 + e, m, sym=True, name="tailside")
        bx(g, x0 + .3, x0 + .85, 14.6, 22.3, h1 + f, h1 + .14 + e, m, sym=True, name="tailside")
    bx(b, x1, x1 + .08, 17.2, 21.3, h0 + .3, h1 - .85, SMOKED, sym=True, name="brakelens")
    bx(brake, x1 + .1, x1 + .18, 17.2, 21.3, h0 + .3, h1 - .85, M.BRAKE_ON.but(name="brakecells", pattern=_led(2, 5)), sym=True, name="brakeon")
    bx(b, x1, x1 + .08, 16.2, 17.0, h0 + .3, h1 - .85, M.INDICATOR, sym=True, name="indicator")
    bx(b, x1, x1 + .08, 15.3, 16.0, h0 + .3, h1 - .85, M.LAMP, sym=True, name="reverse")
    bx(b, BX1 - .9, BX1 + .1, 9.4, 14.2, 13.0, 15.0, PLAIN, sym=True, name="tailcorner")
    # bumper with corner steps, plate
    bx(b, BX1 - .6, 54.5, 9.3, 12.6, -8.2, 8.2, STEELB, name="rearbumper")
    bx(b, BX1 - .4, 54.4, 11.0, 12.6, 8.1, 15.5, STEELB, sym=True, name="rearbumper")
    bx(b, BX1 - .4, 54.1, 9.3, 11.1, 11.8, 15.4, STEELB, sym=True, name="rearbumper")
    bx(b, BX1 - .4, 53.4, 9.3, 11.1, 8.1, 11.9, DARK, sym=True, name="stephole")
    bx(b, 48.9, BX1 + .1, 9.6, 12.4, 14.4, 15.45, STEELB, sym=True, name="bumperside")
    bx(b, BX1 + .5, 54.3, 12.58, 12.75, 8.5, 15.2, CHEQ, sym=True, name="steptread")
    bx(b, BX1 + .4, 54.3, 12.58, 12.72, -7.6, 7.6, BLK, name="steppad")
    num = M.WHITE.but(name="plate", asym=True, pattern=over((east("42", 11.75, .36), (34, 35, 40)), (lambda c: _frame(c) < .14, (60, 62, 66))))
    bx(b, 54.45, 54.6, 9.7, 12.1, -2.5, 2.5, num, name="numberplate", density=8)
    for h in (5.2, 11.6):
        bx(b, 54.35, 54.55, 11.5, 12.0, h - .25, h + .25, GLOSS, sym=True, name="sensor")


def hitch(b):
    """Receiver with a drop mount; the ball is vehicle.tow. Nothing here reaches above y = 6 near the ball."""
    X, Y = TOW
    bx(b, 49.6, 50.9, 7.6, 12.6, 3.3, 4.7, SUB, sym=True, name="hitchplate")
    b.cyl(P(50.6, 8.0, 0), "z", .85, 12.6, STEELB, sides=8, name="hitchtube")
    bx(b, 46.5, 54.8, 6.9, 8.7, -.95, .95, STEELB, name="receiver")
    bx(b, 54.3, 55.1, 6.7, 8.9, -1.15, 1.15, STEELB, name="receiverlip")
    bx(b, 54.9, 55.8, 7.2, 8.4, -.65, .65, M.BLACKMETAL, name="drawbar")
    bx(b, 55.5, 56.1, 4.8, 8.41, -.8, .8, M.BLACKMETAL, name="drop")
    bx(b, 56.0, X + .7, 4.81, 5.4, -1.0, 1.0, M.BLACKMETAL, name="ballplate")
    bx(b, X + .6, X + 1.05, 4.82, 5.39, -.6, .6, M.BLACKMETAL, name="ballplate")
    bx(b, X - .45, X + .45, 4.4, 4.85, -.45, .45, STEEL, name="ballnut")
    b.cyl(P(X, 5.45, 0), "y", .55, .2, STEEL, sides=8, name="ballcollar")
    b.cyl(P(X, 5.8, 0), "y", .32, .8, STEEL, sides=8, name="ballneck")
    for r, h in ((.68, .54), (.56, .96), (.34, 1.26)):
        b.cyl(P(X, Y, 0), "y", r, h, M.CHROME, sides=8, name="ball")
    b.cyl(P(53.2, 7.8, 0), "z", .24, 2.9, STEEL, sides=4, name="pin")
    for s in (-1, 1):
        b.ring(P(54.6, 7.3, s * 1.8), "y", .75, .26, .3, STEEL, sides=6, name="chainloop")
    bx(b, 53.6, 54.7, 7.3, 8.6, 3.0, 4.6, BLK, name="plug")
    bx(b, 53.6, 54.2, 8.5, 9.4, 3.3, 4.3, BLK, name="plug")


# ---------------------------------------------------------------- cargo, shown while the storage holds something

def load(g):
    f = BEDY + .28
    wood = M.Mat("plank", (156, 116, 72), pattern=lambda c: M.brushed(0 if abs(c.n[0]) < .5 else 2, .16)(c), grain=.06, mottle=.10, edge=.2, dirt=.2)
    dark = wood.but(name="plankdark", color=(118, 82, 50))
    jute = M.Mat("jute", (182, 154, 108), pattern=lambda c: 1 - .10 * (((c.st[:, 0] / .4) % 1 < .5) ^ ((c.st[:, 1] / .4) % 1 < .5)), grain=.07, mottle=.10, edge=.10, dirt=.2)
    pale = jute.but(name="pale", color=(208, 198, 172))
    leather = M.Mat("leather", (110, 66, 38), grain=.05, edge=.15)
    strap = M.Mat("strap", (232, 122, 30), pattern=BELT.pattern, grain=.04, edge=.06, dirt=.1)

    def crate(x0, x1, y0, h0, h1, t, m):
        n = max(2, int(round(t / 1.8)))
        s = t / n
        bx(g, x0 + .3, x1 - .3, y0, y0 + t - .1, h0 + .3, h1 - .3, dark, name="cratebody")
        for k in range(n):
            y = y0 + k * s
            for a in ((x0, x0 + .4, h0, h1), (x1 - .4, x1, h0, h1), (x0 + .4, x1 - .4, h0, h0 + .4), (x0 + .4, x1 - .4, h1 - .4, h1)):
                bx(g, a[0], a[1], y + .06, y + s - .06, a[2], a[3], m, name="slat")
        for x in (x0 - .12, x1 - .68):
            for h in (h0 - .12, h1 - .68):
                bx(g, x, x + .8, y0, y0 + t, h, h + .8, dark, name="cratepost")
        n = max(2, int(round((h1 - h0) / 2.0)))
        s = (h1 - h0) / n
        for k in range(n):
            bx(g, x0, x1, y0 + t - .1, y0 + t + .3, h0 + k * s + .06, h0 + (k + 1) * s - .06, m, name="cratelid")
    crate(31.2, 39.6, f, -8.3, .3, 7.4, wood)
    crate(32.0, 37.5, f + 7.8, -7.8, -1.0, 4.4, wood.but(name="plankpale", color=(178, 140, 92)))
    sack(g, P(35.6, f + 1.8, 2.9), 9.4, 3.6, 4.3, 2, jute)
    sack(g, P(35.4, f + 1.8, 6.7), 9.2, 3.6, 3.7, -2, pale)
    sack(g, P(35.8, f + 5.0, 5.4), 9.0, 3.4, 5.0, 6, jute)
    sack(g, P(28.4, f + 1.6, 5.6), 5.8, 3.2, 4.0, 86, pale)
    # drum with a coil of rope on it
    x, h = 44.6, 4.6
    dm = M.Mat("drum", (48, 92, 128), grain=.04, mottle=.06, edge=.18, wear=.12, dirt=.4)
    g.cyl(P(x, f + 4.4, h), "y", 3.0, 8.8, dm, sides=12, name="drum")
    for y in (.3, 3.0, 5.9, 8.6):
        g.cyl(P(x, f + y, h), "y", 3.2, .45, dm, sides=12, name="drumhoop")
    rope = M.Mat("hemp", (196, 164, 110), pattern=lambda c: np.where(((c.st[:, 0] + c.st[:, 1] * .7) / .42) % 1 < .4, .68, 1.1), grain=.06, edge=.12, dirt=.2)
    for y, r in ((9.15, 2.3), (9.7, 2.0), (10.2, 2.25)):
        g.ring(P(x, f + y, h), "y", r, .7, .55, rope, sides=10, name="rope")
    g.beam(P(46.4, f + 9.2, 5.6), P(48.2, f + 7.0, 6.2), .5, .5, rope, name="ropeend")
    # cool box, jerry cans
    cb = M.Mat("cooler", (226, 226, 218), grain=.03, edge=.12, dirt=.3)
    bx(g, 41.2, 49.6, f, f + 4.4, -8.2, -3.0, cb, name="cooler")
    bx(g, 41.0, 49.8, f + 4.35, f + 5.7, -8.4, -2.85, cb.but(name="coolerlid", color=(196, 60, 44)), name="coolerlid")
    for x in (43.2, 47.6):
        bx(g, x - .45, x + .45, f + 3.5, f + 4.9, -2.95, -2.62, BLK, name="coolerlatch")

    def pressed(c):
        s, t = np.abs(c.st[:, 0] / c.size[0] - .5), np.abs(c.st[:, 1] / c.size[1] - .5)
        return np.where((np.abs(s - t) < .06) | (np.abs(_frame(c) - .4) < .12), .66, 1.0)
    can = M.Mat("jerry", (60, 78, 46), grain=.04, edge=.2, wear=.1, dirt=.4, pattern=pressed)
    for h in (-1.6, .6):
        bx(g, 47.0, 50.9, f, f + 5.6, h - .9, h + .9, can, name="jerrycan")
        bx(g, 47.7, 50.2, f + 5.9, f + 6.3, h - .22, h + .22, can, name="canhandle")
        for x in (47.8, 49.9):
            bx(g, x - .2, x + .2, f + 5.5, f + 6.0, h - .22, h + .22, can, name="canhandle")
    # tarpaulin roll on the crate
    c0 = P(38.95, f + 8.95, -4.4)
    tarp = M.Mat("tarp", (86, 96, 62), pattern=lambda c: .9 + .2 * M.vnoise(c.P * [1, 1, .3], .8, 4), grain=.05, edge=.1, dirt=.2)
    g.cyl(c0, "z", 1.25, 8.6, tarp, cap=tarp.but(name="tarpend", pattern=lambda c: np.where((np.hypot(c.P[:, 0] - c0[0], c.P[:, 1] - c0[1]) / .5) % 1 < .3, .6, 1)), sides=12, name="tarp")
    for h in (-2.8, 2.6):
        g.cyl(c0 + [0, 0, h], "z", 1.36, .6, leather, sides=12, name="tarpstrap")
    # ratchet straps over the crates, down to the rails
    top = f + 12.55
    for x in (33.6, 36.4):
        g.beam(P(x, top, -7.95), P(x, top, -.85), .9, .16, strap, name="strap", ext=.08)
        g.beam(P(x, top, -7.95), P(x, 18.9, -13.1), .9, .16, strap, up=(0, 1, -1), name="strap")
        g.beam(P(x, top, -.85), P(x, f + 7.75, .5), .9, .16, strap, up=(0, 0, 1), name="strap")
        g.beam(P(x, f + 7.8, .5), P(x, f + 6.6, 1.6), .9, .16, strap, up=(0, 1, 1), name="strap")
        bx(g, x - .7, x + .7, top, top + .35, -5.4, -3.6, STEEL, name="ratchet")
    # shovel along the side
    g.beam(P(30.5, 19.1, 11.2), P(45.5, 19.1, 11.2), .5, .5, wood.but(name="ash", color=(190, 150, 98)), name="shaft")
    g.beam(P(30.5, 19.1, 10.4), P(30.5, 19.1, 12.0), .5, .5, M.DARKMETAL, name="shovelgrip")
    bx(g, 45.2, 49.2, 18.85, 19.15, 9.9, 12.5, M.DARKMETAL.but(name="iron"), name="shovelblade")


def build():
    v = Vehicle("pickup")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(8, 16, 0))
    brake = b.group("BrakeOn", P(BX1, 18, 0))
    cargo = b.group("Loaded", P(38, BEDY, 0))
    chassis(b)
    nose(b, on)
    doors(b)
    greenhouse(b)
    roof(b, on)
    mirrors(b)
    dash(b)
    console(b)
    steering(b, v)
    trim(b)
    seats(b)
    tail(b, on, brake)
    hitch(b)
    load(cargo)

    fp = front_corner(v)
    for r in [g for g in v.roots if g.name.endswith("FL")]:
        v.mirror(r, lambda n: n.replace("FL", "FR"))
    rear_axle(v)
    bed(b, v.find("WheelRL").parts)
    for s in ("FL", "FR"):
        v.susp("susp" + s.lower(), TRAVEL_F, pose(v, s, fp, TRAVEL_F))
    v.susp("susprl", TRAVEL_R, rear_pose(v, 1))
    v.susp("susprr", TRAVEL_R, rear_pose(v, -1))
    steer_anim(v, fp)
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    v.toggle("loaded", "Loaded")
    return v, dict(width=1024, density=3.8, dirt=.5, dirt_height=13.0, isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR", "Loaded"))
