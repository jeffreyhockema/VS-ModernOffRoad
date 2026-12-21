"""Sport side-by-side (UTV), 1000 cc turbo class: long-travel A-arms in front, trailing arms with radius rods behind,
caged two-seat cockpit, open engine bay under a short bed with the spare wheel and one small locker.

All points are written as P(x, y, h): h = distance from the centre plane towards the vehicle's left (+Z); `sym=True` adds the
right-hand twin. Axles at x = -10.4 and 25.6, ride height y = 6, wheels 10.5 px out."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Part, arm_angle, rot, Vehicle
from vehicles.hitch import tow_ball

TRAVEL_F, TRAVEL_R = 5.0, 5.5          # = vehicle.suspension in assets/modernvehicles/entities/utv.json
FX, RX, WY, WH, WR = -10.4, 25.6, 6.0, 10.5, 6.0
LOCK = 24
SPARE, SPARE_LEAN = (25.5, 22.55), 70.0   # spare wheel: centre x, y and its plane's angle to the ground
TOW = 34.8                             # tow ball x = vehicle.tow in the entity json
DRIVER = 6.16                          # seat centre, h
HAND = (3.75, 16.2)                    # the hands of the sitidle2 pose, x / y


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


def mir(p):
    return np.array([p[0], p[1], 16.0 - p[2]])


# ---------------------------------------------------------------- materials

def _rim(c, w):
    s, t = c.st[:, 0], c.st[:, 1]
    return np.minimum(np.minimum(s, c.size[0] - s), np.minimum(t, c.size[1] - t)) < w


def _leds(n, rows=1):
    def f(c):
        s, t = c.st[:, 0] / c.size[0] * n, c.st[:, 1] / c.size[1] * rows
        r = np.hypot((s % 1) - 0.5, ((t % 1) - 0.5) * 0.8)
        return 1.08 - 0.55 * M.smooth(r, 0.22, 0.5)
    return f


def _pads(c):
    """Seat cover: horizontal pleats with a dashed seam."""
    m, over = M.stitched(.8, .55, (112, 112, 118))(c)
    ax = 1 if abs(c.n[1]) < 0.6 else 0
    return m * np.where((c.P[:, ax] / 1.3) % 1.0 < 0.16, 0.62, 1.0), over


BLK = M.PLASTIC_BLACK
GREY = M.PLASTIC_GREY.but(name="midgrey", color=(82, 85, 92), edge=.14, dirt=.8)       # second tone of the plastics: arches, sills
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(27, 28, 31), edge=0.10)
CAGE = M.Mat("cage", (142, 147, 156), grain=0.025, mottle=0.03, edge=0.12, reflect="medium", dirt=.8)          # satin tubes
SUB = M.FRAME.but(name="subframe", color=(58, 60, 66), wear=.05)
ARM = M.Mat("arm", (164, 168, 176), grain=0.04, edge=0.16, wear=0.05, dirt=.8, reflect="medium")
LINK = M.ALU.but(name="link", dirt=0.9)
MESH = M.Mat("mesh", (34, 35, 39), grain=0.06, edge=0.12, alpha=lambda c: M.grid(0.75, 0.42)(c) | _rim(c, 0.28))
CORE = M.Mat("core", (60, 62, 66), pattern=M.fins(0.5, 0.45, 1, 0.5), grain=0.06)
CARBON = M.Mat("carbon", (66, 69, 76), grain=0.02, mottle=0.02, edge=0.14, reflect="mild",
               pattern=lambda c: np.where((np.floor(c.st[:, 0] / 0.5) + np.floor(c.st[:, 1] / 0.5)) % 2 < 1, 0.82, 1.16))
BELT = M.Mat("belt", (176, 38, 34), pattern=lambda c: np.where((c.st.min(1) / 0.25) % 1 < 0.5, 0.88, 1.06), grain=0.04, edge=0.06, dirt=0.4)
REDCAN = M.Mat("redcan", (176, 34, 28), grain=0.04, edge=0.2, wear=0.08, dirt=0.6)
SMOKE = M.GLASS.but(name="smoke", color=(150, 168, 182))
SEAT = M.SEAT.but(name="pleats", pattern=_pads, color=(92, 94, 101))
VINYL = M.SEAT.but(name="vinyl", pattern=M.stitched(.8, .45, (92, 93, 98)), color=(46, 46, 51))
TAIL = M.TAIL.but(name="tailred", color=(196, 30, 26), ao=.2)


def _skid(c):
    """Belly pan: seams, rows of round drain holes, long scratches."""
    x, z = c.P[:, 0], c.P[:, 2] - 8
    hole = np.hypot((x / 2.4) % 1 - .5, (np.abs(z) / 2.4) % 1 - .5) * 2.4 < .48
    seam = (np.abs(x - 6.8) < .12) | (np.abs(np.abs(z) - 6.1) < .1)
    q = c.P * [.07, 1, 1]
    return np.where(hole, .34, np.where(seam, .55, 1.0)) * (1 + .5 * (M.vnoise(q, .5, 8) - .5))


SKID = M.ALU.but(name="skid", color=(146, 148, 152), dirt=.55, wear=.2, pattern=_skid)


# The paint sheets of this vehicle use the shared palettes, but their "dark" slot carries a highlight colour instead:
# springs, calipers, harness, seat piping.
POP = dict(red=(244, 186, 34), blue=(244, 200, 44), green=(246, 214, 46), orange=(238, 238, 230), yellow=(212, 44, 34), black=(214, 36, 30))
COLORS = {k: {**p, "dark": POP[k]} for k, p in M.PALETTES.items()}


def painted(name, slot="primary", **kw):
    return M.PAINT.but(name=name, paint=slot, graphics=None, **kw)


def pop(name, **kw):
    return painted(name, "dark", wear=0, **kw)


def _line(x, xs, ys):
    return np.interp(x, xs, ys)


def livery(c):
    """Race graphics in the colour slots: one band runs from the nose along the fender's outer edge, dips over the door behind
    the number and climbs onto the rear fender; the bonnet has a black centre with a double pinstripe."""
    x, y, h = c.P[:, 0], c.P[:, 1], np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(x), int)
    if abs(c.n[2]) > 0.62:
        d = np.abs(y - _line(x, [-4, -1, 2.5, 5.6, 9, 13, 17, 20], [17.2, 16.2, 12.9, 11.7, 11.8, 13.4, 15.9, 17]))
        w = _line(x, [-4, 5, 20], [1.1, 1.6, 1.3])
    else:
        if np.abs(c.P[:, 2] - 8).mean() < 6.6 and x.mean() < 3:
            e = h - _line(x, [-20, 1], [2.3, 2.75])
            g[e < .85] = 3
            g[e < .42] = 5
            g[e < 0] = 6
            f = h - _line(x, [-18, 1], [3.6, 4.0])
            g[(x > -11.8) & (x < -6.3) & (f > .3) & (f < 1.6) & (((x + .6 * h) / 1.2) % 1 < .5)] = 6      # louvres
            return g
        d = np.abs(h - _line(x, [-18.6, -13, -3, 17, 28, 33], [9.5, 11.1, 11.5, 11.5, 11.4, 10.6]))
        w = _line(x, [-18.6, -13, -3, 17, 28, 33], [.15, .85, 1.15, 1.2, 1.0, .1])
    g[d < w + .5] = 3
    g[d < w] = 2
    return g


BODY = M.PAINT.but(name="body", graphics=livery, density=6, wear=0)
TRIM = M.ACCENT.but(name="trim", density=6, wear=0)
PLAIN = M.PAINT
NUM = M.text_mask("42")


def door_gfx(c):
    g = livery(c)
    if abs(c.n[2]) < 0.5:
        return g
    x, y = c.P[:, 0], c.P[:, 1]
    d = 1.0 if c.n[2] > 0 else -1.0
    cx, cy, p = 5.6, 11.6, 0.66
    s = x - cx + 0.25 * (y - cy)
    g[(np.abs(s) < 3.7) & (np.abs(y - cy) < 2.5)] = 6
    g[(np.abs(s) < 3.4) & (np.abs(y - cy) < 2.2)] = 5
    g[M.stamp(NUM, (cx - d * NUM.shape[1] * p / 2, cy + NUM.shape[0] * p / 2, 0), (d, 0, 0), (0, -1, 0), p)(c)] = 6
    return g


def roof_gfx(c):
    h = np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(h), int)
    if c.n[1] > .98:
        g[(h > 4.5) & (h < 6.3)] = 2
        g[((h > 4.05) & (h < 4.5)) | ((h > 6.3) & (h < 6.75))] = 3
        m = M.text_mask("FALX")
        g[M.stamp(m, (11.2, 0, 8 + m.shape[1] * .225), (0, 0, -1), (1, 0, 0), .45)(c)] = 5
    return g


def nose_gfx(c):
    g = livery(c)
    for text, at, px, dn in (("42", (-6.9, 0), .62, (-1, 0, 0)), ("FALX", (-18.6, 13.8), .255, (-.6, -.8, 0))):
        m = M.text_mask(text)
        hit = M.stamp(m, (at[0], at[1], 8 - m.shape[1] * px / 2), (0, 0, 1), dn, px)(c)
        g[hit & ((c.P[:, 0] < -18.4) == (text == "FALX"))] = 5
    return g


def logo(text, at, right, down, px=0.25, slot=5, base=livery):
    f = M.stamp(M.text_mask(text), at, right, down, px)

    def gfx(c):
        g = base(c) if base else np.zeros(len(c.P), int)
        g[f(c)] = slot
        return g
    return gfx


# ---------------------------------------------------------------- small modelling helpers

def plate(g, a, b, c, t, mat, out=(0, 1, 0), under=BLK, name="plate", sym=False, rim=None, **kw):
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
    fm = {"down": under}
    if rim is not None:
        fm.update({f: rim for f in ("north", "south", "east", "west")})
    return g._add([Part(g._name(name), cen, (L / 2, t / 2, W / 2), np.stack([x, n, np.cross(x, n)], 1), mat, face_mats=fm, **kw)], sym)


def strip(g, pts, h0, h1, t, mat, drop=0.0, ext=0.12, **kw):
    """A bent sheet: the side-view line pts [(x, y)...], from h0 to h1 sideways, the outer edge `drop` lower."""
    for k, ((x0, y0), (x1, y1)) in enumerate(zip(pts[:-1], pts[1:])):
        L = math.hypot(x1 - x0, y1 - y0)
        ex, ey = (x1 - x0) / L * ext, (y1 - y0) / L * ext
        e = 0.035 * (k % 2)
        plate(g, P(x0 - ex, y0 - ey - e, h0), P(x1 + ex, y1 + ey - e, h0), P(x0 - ex, y0 - ey - drop - e, h1), t, mat, **kw)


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


def rodend(g, p, r=0.42, axis="x", mat=M.STEEL):
    g.box(p - r * .9, p + r * .9, mat, name="rodend")


# ---------------------------------------------------------------- wheels

def _disc(c):
    """Drilled brake disc: holes on two rings, a dark carrier."""
    q = c.P - c.part.c
    r, a = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0]) / (2 * math.pi)
    hole = ((np.abs(r - 2.0) < .16) & ((a * 12) % 1 < .34)) | ((np.abs(r - 2.42) < .14) & ((a * 12 + .5) % 1 < .3))
    return np.where(r < 1.5, .45, np.where(hole, .3, 1.0))


def _bolts(cx, cy, n, r, size):
    """Painted ring with a dark seam and bright bolt heads."""
    def f(c):
        x, y = c.P[:, 0] - cx, c.P[:, 1] - cy
        a = (np.arctan2(y, x) / (2 * math.pi) * n + .25) % 1.0 - .5
        d = np.hypot(a * 2 * math.pi * r / n, np.hypot(x, y) - r)
        o = np.full((len(x), 3), np.nan)
        if abs(c.n[2]) > .9:
            o[d < size * 1.5] = (40, 41, 45)
            o[d < size] = (206, 208, 212)
        return np.ones(len(x)), o
    return f


def annulus(g, c, r1, r0, zs, mat, density=5):
    """Flat ring r0..r1 cut out of one square: faces at the given z offsets (a pair)."""
    cx, cy, cz = c

    def cut(q):
        r = np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy)
        return (r < r1) & (r > r0)
    p = g.box((cx - r1, cy - r1, cz + min(zs)), (cx + r1, cy + r1, cz + max(zs)), mat.but(alpha=cut, edge=0), name="annulus", density=density, skip=("up", "down", "east", "west"))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    return p


def wheel(g, c, width=4.6, o=1):
    """Beadlock alloy with an 8-ply all-terrain tyre; o = 1: the outside is towards +z."""
    cx, cy, cz = c
    side = M.RUBBER.but(name="sidewall", dirt=.7, color=(38, 38, 41), edge=.2,
                        pattern=lambda c: 1 - .22 * (np.abs(np.hypot(c.P[:, 0] - cx, c.P[:, 1] - cy) - 4.35) < .12))
    tread = M.TREAD.but(name="lug", dirt=1.1, color=(43, 43, 46), edge=.20)
    g.ring(c, "z", 5.5, 2.0, width * 0.74, M.TREAD.but(name="groove", color=(24, 24, 26), dirt=1.2), sides=14, name="carcass", skip=("down", "east", "west", "north", "south"))
    annulus(g, c, 5.4, 3.5, (-width * .372, width * .372), M.RUBBER)
    for p in g.ring(c, "z", 5.02, 1.62, width * 0.94, side, sides=14, name="sidewall", skip=("east", "west", "north", "south")):
        p.face_mats["down"] = M.BLACKMETAL
    annulus(g, c, 4.92, 3.45, (-width * .472, width * .472), side)
    n = 14
    pitch = 2 * math.pi * WR / n

    def lugs(q):
        # an angled centre block, shoulder blocks half a pitch on that wrap over the edge
        q.box((cx - pitch * .30, cy + 5.2, cz - .78), (cx + pitch * .30, cy + 6.0, cz + .78), tread, rot_=(0, 22, 0), name="lug", skip=("down",))
        x = cx + pitch * .5
        for s in (-1, 1):
            q.box((x - pitch * .33, cy + 4.6, cz + s * 1.64 - .62), (x + pitch * .33, cy + 5.8, cz + s * 1.64 + .62), tread, rot_=(s * 12, s * 7, 0), name="shoulder", skip=("down", "south" if s < 0 else "north"))
    g.radial(c, "z", n, lugs)
    zf = cz + o * 1.0
    annulus(g, (cx, cy, zf - o * .3), 3.42, -1, (-.12, .12), M.BLACKMETAL)
    lock = M.PAINT.but(name="beadlock", dirt=.6, wear=0, graphics=lambda q: np.where(np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy) > 3.64, 3, 0), pattern=_bolts(cx, cy, 12, 3.52, .16), density=7)
    g.ring((cx, cy, cz + o * 2.1), "z", 3.86, 0.62, 0.34, lock, sides=14, name="beadlock", skip=("down", "east", "west", "north", "south"))
    annulus(g, (cx, cy, cz + o * 2.1), 3.78, 3.22, (-.18, .18), lock, density=7)

    def sp(q):
        for s in (-1, 1):
            q.beam((cx + s * .36, cy + .5, zf + o * .34), (cx + s * .78, cy + 3.3, zf + o * .74), .5, .6, M.ALU, up=(0, 0, 1), name="spoke", skip=("east", "west", "down"))
    g.radial(c, "z", 6, sp)
    hub = M.ALU.but(name="wheelhub", pattern=_bolts(cx, cy, 6, .88, .17), density=8)
    g.cyl((cx, cy, zf + o * .32), "z", 1.2, .8, M.DARKMETAL, cap=hub, sides=8, name="centre")
    g.cyl((cx, cy, zf + o * .78), "z", .55, .36, M.BLACKMETAL, sides=8, name="cap")


DISC = M.STEEL.but(name="disc", pattern=_disc, density=6)


# ---------------------------------------------------------------- suspension and drivetrain (left side, mirrored)

def boot(g, p, d, r=0.75):
    """Rubber CV boot: a ribbed sleeve at p along d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    g.cyl(p + d * .55, d, r * .92, 1.1, M.RUBBER.but(name="boot", pattern=lambda c: np.where((c.st[:, 0] / .37) % 1 < .4, .6, 1.2)), sides=8, name="boot")


def coilover(v, tag, top, low, r, wire, turns, perch):
    """Shock<tag> turns about the top mount (body, reservoir); its child Spring<tag> also squashes (shaft, coil, lower perch)."""
    d = (low - top) / np.linalg.norm(low - top)
    L = np.linalg.norm(low - top)
    g = link_group(v, "Shock" + tag, top, low)
    g.cyl(top, "x", r * .45, r * 1.7, M.DARKMETAL, sides=8, name="eye")
    g.tube(top + d * .3, top + d * L * .56, r * .56, M.TITANIUM, sides=8, name="body")
    g.cyl(top + d * (perch - .25), d, r * 1.04, .5, pop("collar"), cap=M.DARKMETAL, sides=8, name="collar")
    # piggyback reservoir
    q = np.array([-1.0, 0, 0]) if tag[0] == "R" else np.array([1.0, 0, 0])
    q = q - (q @ d) * d
    q /= np.linalg.norm(q)
    a, b = top + d * .5 + q * r * 1.62, top + d * (L * .5) + q * r * 1.62
    g.tube(a, b, r * .52, M.BRASS.but(name="reservoir", color=(216, 172, 70), dirt=.3), sides=8, cap=M.DARKMETAL, name="reservoir")
    m = top + d * 1.1 + q * r * .8
    g.box(m - .28, m + .28, M.DARKMETAL, name="bridge")
    s = g.group("Spring" + tag, top + d * perch)
    s.R = g.R
    s.tube(top + d * L * .45, low - d * .2, r * .27, M.CHROME, sides=4, name="shaft")
    s.cyl(low - d * .85, d, r * 1.02, .42, M.DARKMETAL, sides=8, name="perch")
    s.coil(top + d * (perch + .1), low - d * 1.05, r * .88, wire, turns, pop("coil", edge=.2, dirt=.4), segs=6, name="coil")
    return g


def front_corner(v):
    """The left front wheel with everything that moves; returns the joints' end points and the wheel's sideways travel."""
    t = "FL"
    hub = P(FX, WY, WH)
    lo_in, lo_out = P(FX, 5.4, .9), P(FX, 4.3, 8.75)
    up_in, up_out = P(FX + .2, 9.0, 1.9), P(FX, 7.75, 8.75)
    g = link_group(v, "ArmLow" + t, lo_in, lo_out)
    for x in (FX - 3.1, FX + 3.1):
        g.tube(P(x, 5.4, .9), P(FX + (x - FX) * .16, 4.35, 8.2), .52, ARM, sides=8, name="leg")
        g.box(P(x - .5, 4.9, .4), P(x + .5, 5.9, 1.4), M.DARKMETAL, name="bush")
    g.beam(P(FX - 1.75, 4.98, 4.4), P(FX + 1.75, 4.98, 4.4), .7, .5, ARM, name="web")
    plate(g, P(FX - 1.25, 5.1, 5.0), P(FX + 1.25, 5.1, 5.0), P(FX - 1.25, 4.75, 7.6), .22, ARM, under=ARM, name="gusset")
    g.box(P(FX + .35, 4.9, 5.7), P(FX + 1.95, 6.0, 6.9), ARM, name="shockmount")
    g.box(lo_out - .5, lo_out + .5, M.STEEL, name="balljoint")
    g = link_group(v, "ArmUp" + t, up_in, up_out)
    for x in (FX - 2.2, FX + 2.6):
        g.tube(P(x, 9.0, 1.9), P(FX + (x - FX) * .16, 7.8, 8.2), .42, ARM, sides=4, name="leg")
        g.box(P(x - .45, 8.6, 1.5), P(x + .45, 9.4, 2.3), M.DARKMETAL, name="bush")
    g.box(up_out - .42, up_out + .42, M.STEEL, name="balljoint")
    # upright: moves up and down; the knuckle steers on it, the wheel spins on the knuckle
    s = v.group("Susp" + t, hub)
    kp = P(FX, WY, 8.9)
    k = s.group("Steer" + t, kp)
    k.box(P(FX - .55, 3.9, 8.45), P(FX + .55, 8.2, 9.15), M.CASTALU, name="upright")
    k.cyl(P(FX, WY, 9.1), "z", 1.35, .9, M.CASTALU, sides=8, name="hubcarrier")
    k.beam(P(FX, 5.1, 8.6), P(FX + 2.5, 5.1, 8.1), .6, .6, M.CASTALU, name="steerarm")
    k.box(P(FX - 2.9, 5.2, 8.85), P(FX - 1.55, 7.6, 9.75), pop("caliper"), name="caliper")
    w = k.group("Wheel" + t, hub)
    wheel(w, tuple(hub))
    annulus(w, P(FX, WY, 9.35), 2.75, 1.0, (-.11, .11), DISC, density=6)
    # tie rod from the rack to the steering arm
    tie_in, tie_out = P(FX + 2.2, 7.0, 1.7), P(FX + 2.5, 5.15, 8.1)
    g = link_group(v, "Tie" + t, tie_in, tie_out)
    g.tube(tie_in, tie_out, .24, M.STEEL, sides=4, name="tie")
    g.cyl(tie_in + (tie_out - tie_in) * .13, tie_out - tie_in, .5, 1.5, M.RUBBER, sides=8, name="gaiter")
    rodend(g, tie_out, .4, "y")
    # drive shaft
    cv_in, cv_out = P(FX - .3, 6.9, 1.7), P(FX - .05, WY, 8.6)
    g = link_group(v, "Cv" + t, cv_in, cv_out)
    g.tube(cv_in, cv_out, .36, M.DARKMETAL, sides=4, name="shaft")
    boot(g, cv_in, cv_out - cv_in, .85)
    top, low = P(FX + 1.5, 17.0, 5.4), P(FX + 1.15, 5.7, 6.3)
    coilover(v, t, top, low, 1.25, .46, 5, 1.3)
    return dict(lo=(lo_in, lo_out), up=(up_in, up_out), tie=(tie_in, tie_out), cv=(cv_in, cv_out), shock=(top, low), kp=kp, perch=1.3)


def rear_corner(v):
    t = "RL"
    piv, hub = P(14.2, 6.7, 7.6), P(RX, WY, WH)
    g = v.group("Arm" + t, piv)
    g.cyl(piv, "z", .95, 2.0, M.DARKMETAL, sides=8, name="pivot")
    g.box(piv - [.4, .4, 1.2], piv + [.4, .4, 1.2], M.STEEL, name="pivotbolt")
    # boxed trailing arm: deep in the middle, a painted flash, a window towards the hub
    g.beam(P(14.6, 6.7, 7.4), P(20.4, 7.0, 7.1), 1.1, 1.7, ARM, name="arm")
    g.beam(P(20.0, 7.35, 7.1), P(25.6, 7.5, 7.0), 1.1, .9, ARM, name="arm")
    g.beam(P(20.0, 6.2, 7.1), P(25.6, 4.9, 7.0), 1.1, .9, ARM, name="arm")
    g.beam(P(15.4, 6.75, 7.4), P(20.0, 7.0, 7.1), 1.22, .6, painted("armflash", dirt=.8), name="inlay")
    g.box(P(22.0, 5.6, 6.62), P(22.6, 7.4, 7.56), ARM, name="rib")
    for h in (6.35, 7.45):
        g.box(P(20.6, 7.6, h), P(22.6, 8.7, h + .2), ARM, name="tab")
    g.box(P(RX - .8, 4.0, 6.6), P(RX + 1.7, 8.2, 7.9), M.CASTALU, name="carrier")
    g.cyl(P(RX, WY, 8.2), "z", 1.5, .9, M.CASTALU, sides=8, name="hubcarrier")
    g.box(P(RX - 2.7, 5.6, 8.5), P(RX - 1.4, 8.0, 9.5), pop("caliper2"), name="caliper")
    w = g.group("Wheel" + t, hub)
    wheel(w, tuple(hub))
    annulus(w, P(RX, WY, 9.0), 2.75, 1.0, (-.11, .11), DISC, density=6)
    rods = {}
    for n, i, o, r in (("RodUp", P(28.0, 9.6, 1.5), P(RX + 1.5, 7.7, 7.2), .34), ("RodLow", P(28.2, 6.5, 1.5), P(RX + 1.5, 4.5, 7.2), .4)):
        q = link_group(v, n + t, i, o)
        q.tube(i, o, r, LINK, sides=8, name="rod")
        rodend(q, i, .48)
        rodend(q, o, .48)
        rods[n] = (i, o)
    cv = (P(25.0, 7.5, 1.9), P(RX, WY, 7.6))
    g = link_group(v, "Cv" + t, *cv)
    g.tube(cv[0], cv[1], .4, M.DARKMETAL, sides=4, name="shaft")
    boot(g, cv[0], cv[1] - cv[0], .95)
    top, low = P(18.9, 17.6, 6.6), P(21.6, 8.15, 7.0)
    coilover(v, t, top, low, 1.25, .46, 5, 1.3)
    return dict(piv=piv, rods=rods, cv=cv, shock=(top, low), perch=1.3)


def shock_turn(v, side, top, low, low1, perch):
    L0, L1 = np.linalg.norm(low - top), np.linalg.norm(low1 - top)
    q = link_pose(v.find("Shock" + side), top, low, top, low1)
    return {"Shock" + side: dict(rot=q["rot"]), "Spring" + side: dict(stretch=(1, (L1 - perch) / (L0 - perch), 1))}


def pose_front(v, side, pts):
    m = (lambda p: p) if side == "FL" else mir

    def pose(d):
        z = -0.75 * (d / TRAVEL_F) ** 2             # the wheel follows the arms' arc a little
        mv = np.array([0, d, z])
        out = {"Susp" + side: dict(off=(0, d, z if side == "FL" else -z))}
        for key, nm in (("lo", "ArmLow"), ("up", "ArmUp"), ("tie", "Tie"), ("cv", "Cv")):
            a, b = pts[key]
            out[nm + side] = link_pose(v.find(nm + side), m(a), m(b), m(a), m(b + mv))
        top, low = pts["shock"]
        a, b = pts["lo"]                            # the shock's foot rides on the lower arm
        f = (low[2] - a[2]) / (b[2] - a[2])
        out.update(shock_turn(v, side, m(top), m(low), m(low + mv * f), pts["perch"]))
        return out
    return pose


def pose_rear(v, side, pts):
    m = (lambda p: p) if side == "RL" else mir
    piv = pts["piv"]

    def pose(d):
        a = arm_angle(piv[:2], (RX, WY), d)
        Rz = rot(0, 0, a)

        def mv(p):
            return piv + Rz @ (p - piv)
        out = {"Arm" + side: dict(rot=(0, 0, a))}
        for n, (i, o) in pts["rods"].items():
            out[n + side] = link_pose(v.find(n + side), m(i), m(o), m(i), m(mv(o)))
        i, o = pts["cv"]
        out["Cv" + side] = link_pose(v.find("Cv" + side), m(i), m(o), m(i), m(mv(o)))
        top, low = pts["shock"]
        out.update(shock_turn(v, side, m(top), m(low), m(mv(low)), pts["perch"]))
        return out
    return pose


def steer_anim(v, pts):
    """Knuckles, steering wheel and tie rods; the rack slides sideways under the tie rods."""
    keys = {}
    for f in range(0, 21, 2):
        s = (f - 10) / 10
        R = rot(0, LOCK * s, 0)
        e = {"SteerFL": dict(rot=(0, LOCK * s, 0)), "SteerFR": dict(rot=(0, LOCK * s, 0)), "SteeringWheel": dict(rot=(0, 0, 120 * s))}
        for side, m in (("FL", lambda p: p), ("FR", mir)):
            a, b, k = m(pts["tie"][0]), m(pts["tie"][1]), m(pts["kp"])
            b1 = k + R @ (b - k)
            e["Tie" + side] = link_pose(v.find("Tie" + side), a, b, a + np.array([0, 0, b1[2] - b[2]]), b1)
        keys[f] = e
    v.anim("steer", 21, keys)


# ---------------------------------------------------------------- chassis, cage

def chassis(b):
    b.box(P(-3.4, 5.2, -6.6), P(17.4, 5.5, 6.6), SKID, name="skid")
    tread = M.PLASTIC_BLACK.but(name="floor", pattern=lambda c: np.where(((c.P[:, 0] + c.P[:, 2]) / .9 % 1 < .22) | ((c.P[:, 0] - c.P[:, 2]) / .9 % 1 < .22), 1.3, .95), color=(56, 57, 62), dirt=.8)
    b.box(P(-3.0, 5.46, -11.9), P(13.0, 5.75, 11.9), tread, name="floor")
    plate(b, P(-3.2, 5.2, -2.9), P(-15.6, 6.6, -2.9), P(-3.2, 5.2, 2.9), .3, SKID, out=(0, -1, 0), name="skidfront")
    plate(b, P(-15.4, 6.6, -2.8), P(-19.0, 8.8, -2.8), P(-15.4, 6.6, 2.8), .3, SKID.but(name="skidnose", color=(150, 152, 156)), out=(-1, -1, 0), name="skidnose")
    plate(b, P(17.2, 5.22, -5.6), P(29.5, 5.9, -5.6), P(17.2, 5.22, 5.6), .3, SKID, out=(0, -1, 0), name="skidrear")
    # rock slider and lower side rail
    b.tube(P(-2.8, 6.2, 12.2), P(16.6, 6.2, 12.2), .62, CAGE, sides=8, sym=True, name="slider")
    b.tube(P(-2.8, 6.2, 12.2), P(-2.4, 5.9, 8.0), .55, CAGE, sides=4, sym=True, name="slider")
    b.box(P(-2.6, 5.5, 10.6), P(13.2, 6.1, 12.0), GREY, sym=True, name="sill")
    # front sub-frame: narrow rails between the arms, shock towers, differential
    for y, h in ((5.6, 1.0), (9.1, 1.9)):
        b.tube(P(-15.6, y + .5, h), P(-3.0, y, h + .4), .42, SUB, sides=4, sym=True, name="rail")
    for x, xt in ((-14.6, -12.9), (-6.4, -6.6)):
        b.tube(P(x, 5.8, 1.1), P(x, 9.4, 2.0), .36, SUB, sides=4, sym=True, name="strut")
        b.tube(P(x, 9.2, 2.0), P(xt, 17.0, 4.6), .42, SUB, sides=4, sym=True, name="tower")
    b.tube(P(-13.4, 16.9, 4.4), P(-5.8, 17.2, 4.6), .42, SUB, sides=4, sym=True, name="towerbar")
    for x in (FX + .55, FX + 2.25):
        b.box(P(x, 16.2, 4.2), P(x + .2, 17.5, 6.2), SUB, sym=True, name="shocktab")
    b.box(P(-12.4, 5.7, -1.25), P(-8.6, 8.1, 1.25), M.CASTALU, name="diff")
    b.tube(P(-8.6, 6.9, 0), P(0, 6.4, 0), .42, M.STEEL, sides=8, name="propshaft")
    b.tube(P(FX + 2.2, 7.0, -1.8), P(FX + 2.2, 7.0, 1.8), .5, M.ALU, sides=8, name="rack")
    b.tube(P(FX + 2.2, 7.2, .5), P(-1.5, 12.0, 4.6), .24, M.STEEL, sides=4, name="column")
    # inner body: radiator duct, battery
    b.beam(P(-17.4, 10.6, 0), P(-3.4, 14.6, 0), 5.6, 4.4, DARK, name="duct")
    b.box(P(-8.6, 8.4, -2.6), P(-3.2, 13.4, 2.6), DARK, name="ductfoot")
    b.box(P(-13.6, 11.2, -4.6), P(-10.9, 14.0, -2.8), BLK, name="battery")
    b.box(P(-13.3, 13.9, -4.3), P(-12.8, 14.4, -3.8), M.BRASS, name="terminal")
    b.path([P(-12.9, 14.2, -4.0), P(-9.5, 15.2, -3.4), P(-4.0, 14.6, -3.4)], .34, REDCAN, name="cable")


def cage(b):
    a0, a1 = P(-1.6, 17.8, 11.3), P(5.9, 29.9, 9.6)
    b1, b0, bb = P(18.6, 30.0, 9.6), P(17.5, 17.2, 12.0), P(16.4, 6.4, 12.0)
    r = .62
    for p, q in ((P(-2.15, 7.0, 12.0), a0), (a0, a1), (a1, b1), (b1, b0), (b0, bb)):
        b.tube(p, q, r, CAGE, sides=8, sym=True, name="cage", ext=.2)
    b.tube(mir(a1), a1, .55, CAGE, sides=8, name="cagecross")
    b.tube(mir(b1), b1, .55, CAGE, sides=8, name="cagecross")
    b.tube(P(17.7, 20.6, -11.6), P(17.7, 20.6, 11.6), .5, CAGE, sides=4, name="harnessbar")
    b.tube(b1 + [0, -.2, -.3], P(29.6, 18.6, 8.0), .55, CAGE, sides=8, sym=True, name="cageC")
    b.box(P(28.7, 18.4, 7.22), P(30.5, 19.0, 8.9), M.DARKMETAL, sym=True, name="cagefoot")
    b.tube(P(18.5, 29.4, 8.9), P(17.9, 21.0, 1.0), .42, CAGE, sides=4, sym=True, name="vbrace")
    b.tube(P(12.4, 29.9, 9.5), P(18.2, 24.6, 10.5), .4, CAGE, sides=4, sym=True, name="gusset")
    # roof: one panel, a raised plateau with slopes all round and cut corners, overhanging the rails
    def octagon(x0, x1, w, cx, cw, y):
        q = [(x0, w - cw), (x0 + cx, w), (x1 - cx, w), (x1, w - cw)]
        return [P(x, y, h) for x, h in q] + [P(x, y, -h) for x, h in reversed(q)]
    m = M.PAINT.but(name="roof", graphics=roof_gfx, asym=True, density=6, wear=0)
    V = octagon(5.0, 20.9, 10.7, 2.4, 2.6, 30.75) + octagon(7.9, 18.6, 8.3, 1.7, 1.9, 31.7)
    K.skin(b, V, [tuple(range(8, 16))] + [(k, (k + 1) % 8, (k + 1) % 8 + 8, k + 8) for k in range(8)], m, out=(0, 1, 0), th=.3, ew=.34,
           back=GREY.but(name="roofliner"), rimmat=TRIM, along=(1, 0, 0), name="roof")
    for x in (7.8, 16.6):
        b.box(P(x, 29.6, 9.1), P(x + 1.0, 30.75, 10.1), M.DARKMETAL, sym=True, name="roofclamp")


# ---------------------------------------------------------------- bodywork

def arch(b, rows, flare, name, wall=0):
    """Fender: rows of (x, y, inner h, crest h, outer h) as a creased skin, the grey arch lip hanging `flare` below its outer edge;
    wall: depth of an inner side wall that closes the gap to the bonnet."""
    V = [p for x, y, h0, h1, h2 in rows for p in (P(x, y, h0), P(x, y + .4, h1), P(x, y - .35, h2))]
    K.skin(b, V, K.grid(len(rows), 3), BODY, out=(0, 1, 0), back=DARK, rimmat=TRIM, sym=True, name=name)
    if wall:
        V = [p for x, y, h0, _, _ in rows for p in (P(x, y - .1, h0 + .1), P(x, y - wall, h0 + .1))]
        K.skin(b, V, K.grid(len(rows), 2), painted("wall", pattern=lambda c: np.full(len(c.P), .62), dirt=.5), out=(0, 0, -1), back=DARK, rim=False, sym=True, name=name + "wall")
    V = [p for (x, y, _, _, h), d in zip(rows, flare) for p in (P(x, y - .5, h - .05), P(x, y - .5 - d, h + .65))]
    K.skin(b, V, K.grid(len(rows), 2), GREY, out=(0, 0, 1), back=DARK, sym=True, rim=False, name=name + "flare")
    for p, q in zip(V[1:-2:2], V[3::2]):                    # rolled edge
        b.beam(p + [0, .1, -.08], q + [0, .1, -.08], .36, .34, GREY, name=name + "edge", sym=True, ext=.1, skip=("east", "west"))


def nose(b, on):
    t = .42
    # bonnet: a power dome between two creases, flanks falling to the fenders, all running into the nose tip
    V = []
    for x, y, w2, w1, w0, d in ((1.0, 20.1, 6.1, 3.9, 2.9, 1.2), (-5.6, 19.45, 6.1, 3.8, 2.8, 1.2), (-12.4, 17.5, 5.9, 3.6, 2.6, 1.2), (-18.4, 14.1, 5.0, 3.4, 2.4, .9), (-20.1, 11.8, 4.1, 3.2, 2.3, .5)):
        V += [P(x, y - d * k, h) for h, k in ((w2, 1), (w1, .5), (w0, 0), (-w0, 0), (-w1, .5), (-w2, 1))]
    hood = BODY.but(name="hood", asym=True, graphics=nose_gfx)
    K.skin(b, V, K.grid(5, 6), hood, out=lambda c: (-.4 if c[0] < -18 else 0, 1, 0), back=False, rimmat=BODY, name="hood", density=7, crease=12)
    # bonnet scoops with mesh mouths
    b.box(P(-4.6, 19.2, .7), P(-.4, 20.75, 2.5), BLK, rot_=(0, 0, 6), sym=True, name="scoop")
    b.box(P(-4.78, 19.75, .9), P(-4.5, 20.55, 2.3), MESH, rot_=(0, 0, 6), pivot=P(-2.5, 19.97, 1.6), sym=True, name="scoopmesh")
    # fenders: creased wedge over the wheel, the nose end tapering inwards
    arch(b, [(-2.9, 17.75, 6.0, 9.8, 12.75), (-7.8, 18.95, 5.9, 9.8, 12.9), (-13.2, 17.55, 5.6, 9.4, 12.6), (-18.8, 14.1, 4.7, 8.0, 10.6)], (3.0, 1.7, 1.6, 1.0), "fender", wall=2.4)
    # painted brow between the fender's nose and the lamp
    K.skin(b, [P(-18.75, 14.0, 4.5), P(-18.75, 14.4, 8.0), P(-18.75, 13.65, 10.5), P(-18.35, 13.5, 10.3), P(-19.85, 11.7, 3.5)], [(0, 1, 4), (1, 3, 4), (1, 2, 3)],
           PLAIN.but(name="brow", density=6, wear=0), out=(-1, 0, 0), back=DARK, rim=False, sym=True, flat=False, name="brow")
    # wheel well rear wall and splash guard
    plate(b, P(-3.15, 17.0, 5.6), P(-2.9, 6.3, 5.6), P(-3.15, 17.0, 12.6), .4, BLK, out=(-1, 0, 0), under=DARK, sym=True, name="splash")
    b.box(P(-3.3, 5.6, -5.7), P(-2.9, 18.2, 5.7), DARK, name="firewall")
    b.box(P(-3.6, 3.4, 9.2), P(-3.35, 7.2, 12.7), M.RUBBER.but(name="flap", dirt=.9), rot_=(0, 0, -6), sym=True, name="mudflap")
    # face: slanted LED lamps in black sockets, a light blade under each, grille and cheeks
    li, lo = P(-19.75, 11.55, 3.5), P(-18.35, 13.55, 10.2)
    d = (lo - li) / np.linalg.norm(lo - li)
    dn = np.array([.3, -1, .25])
    plate(b, li - d * .2 + [.1, .2, 0], lo + d * .35 + [.1, .2, 0], li + dn * 2.3, 1.0, BLK, out=(-1, 0, 0), sym=True, name="lampsocket")
    for grp, m, m2, e, th in ((b, M.LAMP.but(name="ledlens", pattern=_leds(5)), M.LAMP, -.06, .3), (on, M.LAMP_ON.but(name="ledon", pattern=M.lit(_leds(5))), M.LAMP_ON, -.16, .09)):
        q = np.array([e, 0, 0])
        plate(grp, li + q, lo + q, li + q + dn * 1.25, th, m, out=(-1, 0, 0), under=None, sym=True, name="lens", density=6)
        q = q + dn * 1.6
        plate(grp, li + q, lo + q, li + q + dn * .32, th, m2.but(name="blade" + str(th), pattern=None), out=(-1, 0, 0), under=None, sym=True, name="blade", density=6)
    cheek = M.PAINT.but(name="cheek", density=6, graphics=lambda c: np.where(c.P[:, 1] < 9.6, 6, 0))
    plate(b, P(-19.6, 9.9, 3.4), P(-18.2, 11.5, 9.2), P(-18.7, 8.3, 3.4), .5, cheek, out=(-1, 0, 0), sym=True, name="cheek")
    b.box(P(-19.2, 8.5, -3.3), P(-18.95, 11.9, 3.3), MESH, name="grille", density=6)
    b.box(P(-18.6, 8.6, -3.1), P(-17.8, 11.6, 3.1), CORE, name="radiator")
    b.box(P(-17.9, 8.4, -3.0), P(-17.0, 13.0, 3.0), DARK, name="radback")
    b.beam(P(-19.2, 8.4, 3.4), P(-19.9, 11.8, 3.4), .45, .8, BLK, sym=True, name="grillepost")
    b.box(P(-19.5, 10.05, -3.2), P(-19.15, 10.45, 3.2), PLAIN, name="grillebar")


def bumper(b):
    r = .5
    b.tube(P(-21.2, 11.2, -3.2), P(-21.2, 11.2, 3.2), r, CAGE, sides=8, name="bumper", ext=.15)
    b.tube(P(-21.2, 11.2, 3.2), P(-19.8, 8.6, 5.6), r, CAGE, sides=8, sym=True, name="bumper", ext=.15)
    b.tube(P(-19.8, 8.6, 5.6), P(-16.0, 7.2, 2.6), r, CAGE, sides=8, sym=True, name="bumper", ext=.15)
    b.tube(P(-21.2, 11.2, 2.1), P(-19.4, 7.6, 2.4), .4, CAGE, sides=4, sym=True, name="bumper")
    # winch: drum, motor, fairlead and hook
    rope = M.CHAIN.but(name="rope", color=(60, 62, 70), pattern=lambda c: np.where((c.P[:, 2] / .4) % 1 < .5, .7, 1.2))
    b.cyl(P(-19.9, 8.25, 0), "z", .85, 2.6, rope, sides=8, name="drum")
    b.box(P(-20.7, 7.45, 1.2), P(-19.1, 9.05, 2.4), M.DARKMETAL, sym=True, name="winchmotor")
    b.box(P(-20.9, 7.6, -1.3), P(-20.65, 8.9, 1.3), M.ALU, name="fairlead")
    b.box(P(-21.0, 8.05, -.75), P(-20.6, 8.4, .75), DARK, name="fairslot")
    b.beam(P(-20.9, 8.2, .1), P(-21.4, 7.9, .1), .3, .5, REDCAN, name="hook")
    b.beam(P(-21.4, 8.1, .1), P(-21.35, 7.1, .1), .3, .4, REDCAN, name="hook")


def door(b):
    """Half doors in three planes (tucked rocker, flat centre with the number, upper edge leaning in) with a dipped top line."""
    o = (0, 0, 1)
    x0, x1 = -1.9, 16.9
    # painted skin: a leaning upper edge over the belt crease, the flat centre with the number; the sill in grey plastic
    X = (x0, 3.6, 8.8, x1)
    V = [P(x, y, 12.85) for x, y in zip(X, (17.3, 15.45, 15.25, 17.6))] + [P(x, y, 13.42) for x, y in zip(X, (14.7, 14.0, 14.0, 15.4))] + [P(x, 9.3, 13.3) for x in X]
    K.skin(b, V, K.grid(3, 4), BODY.but(name="door", asym=True, graphics=door_gfx), out=o, back=False, rimmat=TRIM, sym=True, name="door", flat=False)
    V = [P(x0, 9.2, 13.2), P(x1, 9.2, 13.2), P(x0, 6.8, 12.65), P(x1, 6.8, 12.65)]
    K.skin(b, V, K.grid(2, 2), GREY, out=o, back=False, sym=True, name="doorsill")
    q = [P(x0 - .1, 17.05, 12.75), P(4.2, 15.15, 12.95), P(8.6, 15.05, 12.95), P(x1 + .2, 17.35, 12.75)]
    for p1, p2 in zip(q[:-1], q[1:]):
        b.tube(p1, p2, .3, CAGE, sides=4, sym=True, name="doorrail", ext=.08)
    # cooling slot with fins behind the number
    plate(b, P(12.3, 12.6, 13.46), P(16.3, 13.7, 13.46), P(12.8, 10.5, 13.46), .2, DARK, out=o, under=None, sym=True, name="slot")
    for k in range(3):
        plate(b, P(13.1 + k * 1.15, 12.8 + k * .3, 13.66), P(12.6 + k * 1.15, 10.8 + k * .3, 13.66), P(13.7 + k * 1.15, 12.95 + k * .3, 13.54), .18, GREY, out=o, sym=True, name="fin")
    b.box(P(13.4, 15.3, 12.9), P(15.0, 15.8, 13.4), BLK, rot_=(0, 0, 16), sym=True, name="latch")
    for y in (8.2, 13.0):
        b.box(P(-2.3, y - .35, 12.95), P(-1.3, y + .35, 13.4), M.DARKMETAL, sym=True, name="hinge")
    b.box(P(x0 + .3, 7.2, 12.35), P(x1 - .3, 13.9, 12.78), DARK, sym=True, name="doorinner")
    b.box(P(5.0, 13.7, 12.2), P(9.8, 14.3, 12.9), VINYL, sym=True, name="armpad")
    # cowl side between fender and door
    plate(b, P(-3.2, 17.2, 12.7), P(-1.7, 17.2, 12.9), P(-3.2, 7.2, 12.7), .4, BODY, out=o, sym=True, name="cowlside")


def rear_body(b, on, brake):
    t = .42
    # quarter: air intake between door and rear fender
    plate(b, P(17.0, 17.4, 12.8), P(19.2, 17.9, 12.6), P(17.0, 11.6, 13.0), .4, GREY, out=(0, 0, 1), sym=True, name="quarter")
    plate(b, P(17.35, 16.2, 13.05), P(18.75, 16.5, 12.95), P(17.35, 12.6, 13.2), .2, MESH, out=(0, 0, 1), under=None, sym=True, name="intake")
    b.box(P(16.9, 9.4, 6.9), P(17.2, 16.6, 12.4), DARK, sym=True, name="rearpanel")
    arch(b, [(17.1, 17.6, 7.6, 10.3, 12.7), (20.8, 18.95, 7.6, 10.3, 12.9), (28.4, 19.35, 7.6, 10.3, 12.9), (32.9, 17.4, 7.6, 10.0, 12.3)], (3.0, 2.0, 2.0, 1.6), "rfender")
    b.box(P(32.5, 13.3, 8.8), P(32.75, 16.8, 12.6), M.RUBBER, rot_=(0, 0, 5), sym=True, name="rmudflap")
    # cargo bed
    b.box(P(20.4, 15.8, -7.4), P(33.0, 16.2, 7.4), BLK.but(name="bedfloor", pattern=lambda c: np.where((c.P[:, 2] / 1.2) % 1 < .3, .72, 1.05)), name="bedfloor")
    b.box(P(20.36, 16.1, -7.6), P(20.9, 19.2, 7.6), BLK, name="bedfront")
    b.box(P(20.6, 15.2, 7.3), P(33.0, 19.6, 7.75), PLAIN, sym=True, name="bedside", face_mats={"up": BLK})
    b.tube(P(20.6, 19.8, 7.5), P(32.8, 19.8, 7.5), .32, CAGE, sides=4, sym=True, name="bedrail")

    def low_band(c):
        y, h = c.P[:, 1], np.abs(c.P[:, 2] - 8)
        e = np.minimum(np.minimum(y - 16.25, 19.0 - y), 5.5 - h)
        return np.where(y <= 15.8, 6, np.where((e > 0) & (e < .26), 3, 0))
    gate = BODY.but(name="gate", wear=0, asym=True, graphics=logo("FALX", (33.5, 18.5, 8 + 15 * .21), (0, 0, -1), (0, -1, 0), .42, 5, base=low_band))
    b.box(P(33.0, 15.2, -6.0), P(33.4, 19.4, 6.0), gate, name="tailgate", density=6)
    b.box(P(33.35, 18.8, -1.2), P(33.6, 19.15, 1.2), BLK, name="gatehandle")
    # tail lamps: an upright bar with a hook towards the gate, the brake lamp inside the hook
    b.box(P(32.7, 14.9, 6.05), P(33.35, 19.5, 8.5), BLK, sym=True, name="lampbox")
    for grp, m, e in ((b, TAIL, 0), (on, M.TAIL_ON, .1)):
        grp.box(P(33.3 + e * 2.2, 15.5, 7.5), P(33.5 + e, 19.0, 8.1), m, sym=True, name="tail")
        grp.box(P(33.3 + e * 1.8, 18.3, 6.4), P(33.46 + e, 18.98, 7.5), m, sym=True, name="tail")
    b.box(P(33.3, 15.5, 6.4), P(33.5, 17.7, 7.15), TAIL, sym=True, name="brakelens")
    brake.box(P(33.52, 15.5, 6.4), P(33.64, 17.7, 7.15), M.BRAKE_ON, sym=True, name="brakeon")
    b.box(P(18.8, 29.7, -2.2), P(19.5, 30.3, 2.2), BLK, name="thirdbox")
    b.box(P(19.45, 29.8, -2.0), P(19.6, 30.2, 2.0), TAIL, name="third")
    brake.box(P(19.62, 29.8, -2.0), P(19.7, 30.2, 2.0), M.BRAKE_ON.but(name="b3", pattern=_leds(8)), name="thirdon")


def rear_frame(b):
    b.tube(P(33.3, 10.2, -4.6), P(33.3, 10.2, 4.6), .5, CAGE, sides=8, name="rbumper", ext=.15)
    b.tube(P(33.3, 10.2, 4.6), P(31.4, 14.8, 5.6), .5, CAGE, sides=8, sym=True, name="rbumper", ext=.15)
    b.tube(P(33.3, 10.2, 4.6), P(29.6, 6.6, 3.6), .45, CAGE, sides=4, sym=True, name="rbumper", ext=.15)
    b.tube(P(16.4, 6.4, 5.6), P(29.6, 6.6, 3.6), .5, CAGE, sides=4, sym=True, name="rrail", ext=.15)
    b.tube(P(17.6, 15.4, 7.2), P(31.4, 14.9, 5.6), .5, CAGE, sides=4, sym=True, name="rrail", ext=.15)
    b.tube(P(29.6, 6.6, 3.6), P(31.2, 14.8, 5.4), .4, CAGE, sides=4, sym=True, name="rstrut")
    b.box(P(27.7, 5.8, -2.3), P(28.6, 10.4, 2.3), ARM, name="rodplate")
    b.box(P(28.5, 7.2, -1.2), P(28.7, 9.0, 1.2), DARK, name="platehole")
    b.tube(P(17.6, 18.6, 6.6), P(20.2, 17.4, 6.6), .36, CAGE, sides=4, sym=True, name="shocktop")
    for h in (5.2, 7.75):
        b.box(P(18.1, 16.8, h), P(19.7, 18.9, h + .22), CAGE, sym=True, name="shocktab")
    b.beam(P(33.2, 9.9, .9), P(34.1, 9.4, .9), .3, .7, REDCAN, name="towhook")
    # receiver hung between the lower cross tube and the bumper
    b.tube(P(29.6, 6.55, -3.6), P(29.6, 6.55, 3.6), .45, CAGE, sides=4, name="hitchcross")
    for h in (-.8, .8):
        b.beam(P(28.9, 5.9, h), P(30.2, 5.9, h), .26, 1.5, M.DARKMETAL, name="hitchear")
    b.tube(P(32.2, 5.4, .75), P(33.2, 9.9, 2.2), .34, CAGE, sides=4, sym=True, name="hitchstay")
    for h in (-1.1, 1.1):
        b.box(P(31.2, 4.5, h - .3), P(31.45, 5.3, h + .3), M.STEEL, name="chainloop")
    tow_ball(b, TOW, (28.9, 32.9), 5.15)


def engine(b):
    b.box(P(19.8, 6.8, -3.6), P(25.4, 10.4, 3.4), M.CASTALU, name="crankcase")
    b.box(P(20.2, 10.3, -3.2), P(24.8, 13.4, 3.0), M.ENGINE_FINS.but(name="block", color=(112, 115, 120)), name="cylinders")
    b.box(P(19.9, 13.3, -3.4), P(25.0, 15.0, 3.2), painted("valvecover"), name="valvecover")
    for h in (-2.2, 0, 2.2):
        b.box(P(21.9, 14.8, h - .45), P(22.9, 15.45, h + .45), BLK, name="coilpack")
    # belt drive on the left, transaxle behind
    b.cyl(P(20.9, 9.2, 4.2), "z", 2.3, 1.7, BLK, sides=12, name="cvt")
    b.cyl(P(24.4, 10.2, 4.2), "z", 2.0, 1.7, BLK, sides=12, name="cvt")
    b.box(P(20.9, 8.4, 3.5), P(24.4, 11.3, 4.95), BLK, name="cvt")
    b.cyl(P(24.4, 10.2, 5.1), "z", .7, .3, M.STEEL, sides=8, name="cvtcap")
    b.box(P(25.2, 6.2, -2.2), P(27.6, 9.9, 2.2), M.CASTALU, name="transaxle")
    # turbo on the right, downpipe, silencer across the back, twin tips
    b.cyl(P(26.6, 12.4, -3.0), "z", 1.35, 1.0, M.CASTALU, sides=12, name="turbo")
    b.cyl(P(26.6, 12.4, -1.9), "z", 1.15, 1.0, M.EXHAUST, sides=12, name="turbine")
    b.path([P(26.6, 13.0, -3.6), P(26.2, 14.6, -4.6), P(23.0, 14.8, -5.0), P(20.6, 14.0, -4.6)], 1.0, M.RUBBER, name="boostpipe")
    b.path([P(25.0, 12.2, 1.8), P(26.4, 12.0, 1.6), P(26.6, 12.2, -1.4)], .8, M.EXHAUST, name="header")
    b.path([P(26.8, 12.2, -1.6), P(28.6, 12.0, -1.0), P(30.4, 12.4, -1.6)], .9, M.EXHAUST, name="downpipe")
    b.cyl(P(30.4, 12.5, 0), "z", 1.75, 8.4, M.ALU.but(name="silencer", pattern=lambda c: M.brushed(2)(c) * np.where(np.abs(np.abs(c.P[:, 2] - 8) - 3.3) < .3, .35, 1.0)), cap=M.DARKMETAL, sides=12, name="silencer")
    b.tube(P(31.6, 12.5, 1.25), P(33.9, 12.6, 1.25), .85, M.CHROME, sides=8, cap=DARK, sym=True, name="tip")
    b.tube(P(33.2, 12.57, 1.25), P(33.95, 12.6, 1.25), .98, M.EXHAUST, sides=8, sym=True, name="tiplip")
    b.tube(P(33.6, 12.58, 1.25), P(34.02, 12.6, 1.25), .74, M.BLACKMETAL.but(name="bore", color=(14, 14, 16), edge=0, wear=0, dirt=0), sides=8, sym=True, name="bore")
    # intercooler under the bed, oil filter, hoses
    b.box(P(27.0, 14.4, -4.6), P(30.4, 15.5, 4.6), CORE, name="intercooler")
    b.cyl(P(20.0, 8.2, -4.2), "z", .7, 1.6, M.WHITE.but(name="filter", color=(206, 120, 30)), sides=8, name="oilfilter")
    b.path([P(19.6, 14.0, 2.8), P(18.9, 11.0, 4.0), P(19.4, 7.4, 3.2)], .42, M.RUBBER, name="hose")
    b.path([P(25.2, 14.2, 2.6), P(27.2, 13.6, 3.6), P(27.4, 10.0, 2.6)], .42, M.RUBBER, name="hose")
    b.path([P(19.8, 13.0, -3.0), P(18.9, 9.0, -3.8)], .3, BELT, name="wire")
    # cabin back wall and the two air boxes breathing behind the headrests
    b.box(P(18.6, 5.8, -7.0), P(19.1, 19.2, 7.0), DARK.but(name="backwall", pattern=M.louvres(1.5)), name="backwall")
    b.box(P(19.1, 18.6, 3.4), P(21.6, 23.6, 6.4), BLK, rot_=(0, 0, 6), sym=True, name="snorkel")
    b.box(P(18.75, 22.0, 3.2), P(22.2, 24.6, 6.6), BLK, rot_=(0, 0, 6), sym=True, name="snorkelhead")
    b.box(P(22.05, 22.3, 3.6), P(22.3, 24.3, 6.2), MESH, rot_=(0, 0, 6), pivot=P(20.5, 23.3, 4.9), sym=True, name="snorkelmesh")


# ---------------------------------------------------------------- cockpit

def seat(b, s):
    """Bucket seat around the driver's (s = 1) or the passenger's (s = -1) place."""
    h = s * DRIVER
    belt = pop("harness", pattern=BELT.pattern, edge=.06, dirt=.2, reflect=None)
    side = painted("bolster", wear=0, edge=.10, dirt=.2, reflect=None, pattern=lambda c: M.stitched(.8, .4, (228, 228, 222))(c)[0])
    ac = pop("seatflash", dirt=.2, edge=.08)
    b.beam(P(16.9, 14.2, h), P(8.6, 13.1, h), 5.0, 1.5, SEAT, name="cushion")
    b.beam(P(16.9, 12.9, h), P(8.9, 11.9, h), 6.6, 1.4, BLK, name="pan")
    for e in (-1, 1):
        b.beam(P(16.8, 14.4, h + e * 3.05), P(9.0, 13.3, h + e * 3.05), 1.15, 2.0, side, roll=-e * 12, name="bolster")
        b.beam(P(17.1, 14.0, h + e * 3.0), P(18.0, 23.6, h + e * 2.8), .95, 1.5, side, up=(-1, 0, 0), name="backbolster")
        b.beam(P(17.55, 23.2, h + e * 2.4), P(18.05, 25.4, h + e * 1.6), 1.0, 1.1, VINYL, up=(-1, 0, 0), name="shoulder")
        b.beam(P(16.95, 22.9, h + e * 1.25), P(16.35, 15.6, h + e * .95), .75, .2, belt, up=(-1, 0, 0), name="harness")
        b.beam(P(16.95, 22.9, h + e * 1.25), P(18.1, 23.8, h + e * 1.25), .75, .2, belt, name="harness")
        b.beam(P(16.3, 15.55, h + e * .6), P(15.4, 15.15, h + e * 3.1), .2, .7, belt, up=(1, 0, 0), name="lapbelt")
    b.box(P(16.0, 15.2, h - .55), P(16.3, 16.1, h + .55), M.CHROME, name="buckle")
    b.beam(P(17.35, 14.0, h), P(18.1, 24.2, h), 5.2, 1.1, SEAT, up=(-1, 0, 0), name="back")
    b.beam(P(18.05, 13.2, h), P(18.75, 24.6, h), 6.0, .5, BLK, up=(-1, 0, 0), name="shell")
    b.beam(P(18.0, 24.0, h), P(18.5, 28.4, h), 3.6, 1.1, VINYL, up=(-1, 0, 0), name="headrest")
    b.beam(P(17.45, 25.2, h), P(17.8, 27.6, h), .8, .2, ac, up=(-1, 0, 0), name="headflash")
    b.box(P(9.4, 5.7, h - 2.6), P(16.8, 11.3, h + 2.6), DARK, name="seatbase")


def _gauge(c):
    s, t = c.st[:, 0] / c.size[0], c.st[:, 1] / c.size[1]
    o = np.tile(np.array([16.0, 22, 30]), (len(s), 1))
    bar = (t > .12) & (t < .3) & ((s * 12) % 1 < .7) & (s > .06) & (s < .94)
    o[bar] = np.where(s[bar, None] > .74, (240, 60, 40), (70, 214, 240))
    for a, b in ((.18, .34), (.4, .56), (.62, .68)):
        o[(t > .42) & (t < .86) & (s > a) & (s < b)] = (214, 238, 250)
    return o


def _map(c):
    s, t = c.st[:, 0] / c.size[0], c.st[:, 1] / c.size[1]
    o = np.tile(np.array([24.0, 46, 40]), (len(s), 1))
    o[np.abs(s - .3 - .2 * t) < .04] = (90, 130, 110)
    o[np.abs(t - .5 - .22 * np.sin(s * 7)) < .07] = (236, 170, 50)
    o[np.hypot((s - .62) * 1.5, t - .52) < .09] = (80, 210, 250)
    o[t < .12] = (12, 18, 22)
    return o


def cockpit(b, v):
    # dash: a hooded shell, the driver's binnacle, a centre screen, switches, the passenger's panel
    b.box(P(-3.0, 16.6, -11.2), P(1.0, 17.6, 11.2), DARK, name="dashdeck")
    plate(b, P(1.0, 18.9, -11.0), P(2.2, 18.3, -11.0), P(1.0, 18.9, 11.0), .5, GREY, name="dashlip")
    b.box(P(1.35, 14.1, -10.9), P(1.0, 14.35, 10.9), pop("dashline", dirt=0), name="dashline")
    strip(b, [(1.0, 18.95), (-3.2, 18.35)], 5.8, 11.2, .4, VINYL, sym=True, name="dashtop", drop=.5)
    plate(b, P(1.6, 18.3, -11.0), P(.4, 14.2, -11.0), P(1.6, 18.3, 11.0), .6, CARBON, out=(1, 0, 0), name="dashface")
    plate(b, P(.45, 14.2, -11.0), P(-1.2, 10.4, -11.0), P(.45, 14.2, 11.0), .5, GREY, out=(1, 0, 0), name="dashlow")
    b.box(P(-2.9, 5.7, -11.9), P(-2.6, 13.0, 11.9), DARK, name="toeboard")
    d = DRIVER
    lcd = dict(grain=0, mottle=0, edge=0, dirt=0)
    b.box(P(.2, 17.9, d - 2.3), P(2.5, 19.9, d + 2.3), BLK, rot_=(0, 0, -8), name="binnacle")
    b.box(P(2.35, 18.15, d - 1.9), P(2.62, 19.65, d + 1.9), M.Mat("gauge", (20, 24, 30), pattern=_gauge, ao=.2, glow=120, **lcd),
          rot_=(0, 0, -8), pivot=P(1.35, 18.9, d), name="gauge", density=8)
    b.box(P(.7, 15.3, -2.2), P(1.75, 18.1, 2.2), BLK, rot_=(0, 0, -15), name="screenbox")
    b.box(P(1.7, 15.6, -1.9), P(1.95, 17.8, 1.9), M.Mat("screen", (20, 30, 30), pattern=_map, ao=.2, glow=110, **lcd),
          rot_=(0, 0, -15), pivot=P(1.2, 16.7, 0), name="screen", density=8)
    for k, col in enumerate([(206, 60, 40), (220, 170, 40), (200, 204, 208), (200, 204, 208), (70, 150, 220)]):
        h = -2.0 + k * .85
        b.box(P(.0, 13.7, h), P(.75, 14.7, h + .6), BLK, rot_=(0, 0, -20), name="switch")
        b.box(P(.62, 14.3, h + .08), P(.82, 14.52, h + .52), M.Mat(f"led{k}", col, ao=0, glow=90, **lcd), rot_=(0, 0, -20), pivot=P(.38, 14.2, 0), name="switchled")
    for h in (-8.9, -3.6, 3.4, 9.9):
        b.box(P(1.0, 15.9, h - .75), P(1.55, 17.3, h + .75), BLK, rot_=(0, 0, -16), face_mats={"east": M.PLASTIC_GREY.but(name="airvent", pattern=M.fins(.45, .5, 1, .4))}, name="airvent")
    # passenger: glove box and a grab bar exactly where the hands rest
    b.box(P(.15, 11.2, -8.6), P(.9, 14.1, -3.8), BLK, rot_=(0, 0, -22), name="glovebox")
    hx, hy = HAND
    b.tube(P(hx - .1, hy, -d - 3.0), P(hx - .1, hy, -d + 3.0), .42, M.GRIP, sides=8, name="grabbar")
    for e in (-1, 1):
        b.tube(P(hx - .1, hy, -d + e * 3.0), P(1.0, hy - .5, -d + e * 2.2), .36, CAGE, sides=4, name="grabstem", ext=.15)
    # steering wheel: spins about its column (local z)
    q = v.group("SteeringWheel", P(hx - .35, hy + .05, d), rest=(-90, 68, 0))
    ax, c = q.R @ np.array([0, 0, 1.0]), q.pivot
    q.ring(c, ax, 2.75, .52, .55, M.GRIP.but(name="wheelrim", pattern=None, color=(34, 34, 38)), sides=12, name="rim")
    up, side = np.array([-ax[1], ax[0], 0]), np.array([0, 0, 1.0])
    for k in (-side, side, -up):
        q.beam(c + k * .5 - ax * .12, c + k * 2.38, .75, .22, M.ALU, up=ax, name="spoke")
    q.cyl(c - ax * .05, ax, .95, .5, BLK, sides=12, name="boss")
    q.cyl(c + ax * .22, ax, .6, .2, pop("horn", dirt=0), sides=8, name="horn")
    q.beam(c + up * 2.2, c + up * 2.8, .5, .62, painted("mark", "secondary", dirt=0), up=ax, name="mark")
    b.tube(c - ax * .2, c - ax * 2.6, .42, M.DARKMETAL, sides=8, name="column")
    b.cyl(c - ax * 1.5, ax, .85, 1.2, BLK, sides=8, name="columnshroud")
    # pedals
    for h, w in ((d - 1.6, 1.3), (d + 1.5, 1.0)):
        b.beam(P(-1.6, 12.0, h), P(1.2, 8.0, h), .35, .35, M.DARKMETAL, name="pedalarm")
        b.beam(P(.8, 8.7, h), P(1.7, 6.9, h), w, .3, M.ALU, up=(1, .6, 0), name="pedal")
    # console: tunnel, shifter in a gate, cup holder, park lever, extinguisher behind
    b.box(P(-2.6, 5.7, -1.7), P(17.4, 10.6, 1.7), BLK, name="tunnel")
    b.beam(P(-1.0, 12.1, 0), P(8.6, 11.4, 0), 3.0, 1.6, BLK, name="console")
    b.beam(P(1.2, 12.8, 0), P(6.4, 12.4, 0), 2.2, .35, CARBON, name="gate")
    b.beam(P(3.6, 12.6, .45), P(3.2, 15.0, .45), .32, .32, M.CHROME, up=(1, 0, 0), name="shifter")
    b.cyl(P(3.15, 15.2, .45), "y", .52, .95, pop("knob", dirt=0), sides=8, name="knob")
    b.cyl(P(7.4, 12.3, 0), "y", .85, .5, M.DARKMETAL, cap=DARK, sides=8, name="cup")
    b.beam(P(8.6, 11.8, -.6), P(5.4, 13.6, -.6), .4, .45, BLK, name="parklever")
    b.cyl(P(16.9, 14.6, 0), "y", .95, 5.4, REDCAN, cap=M.DARKMETAL, sides=8, name="extinguisher")
    b.cyl(P(16.9, 17.6, 0), "y", .4, .8, M.DARKMETAL, sides=8, name="extvalve")
    b.box(P(15.9, 14.2, -1.02), P(17.9, 14.6, 1.02), M.STEEL, name="extband")
    # half windscreen
    plate(b, P(-1.2, 19.5, -9.4), P(1.35, 22.6, -9.4), P(-1.2, 19.5, 9.4), .12, SMOKE, out=(-1, 1, 0), under=SMOKE, name="screenpane", density=5)
    b.tube(P(1.35, 22.65, -9.3), P(1.35, 22.65, 9.3), .24, BLK, sides=4, name="screentrim")
    b.beam(P(-1.2, 19.4, 9.5), P(1.35, 22.65, 9.5), .35, .35, BLK, sym=True, name="screentrim")
    # mirrors
    b.beam(P(1.4, 22.6, 10.8), P(1.0, 23.4, 12.2), .4, .4, BLK, sym=True, name="mirrorarm")
    b.box(P(.4, 22.7, 12.0), P(1.1, 24.1, 13.9), BLK, rot_=(0, 12, 0), sym=True, name="mirror")
    b.box(P(1.0, 22.85, 12.15), P(1.2, 23.95, 13.75), M.MIRROR, rot_=(0, 12, 0), pivot=P(.75, 23.4, 12.95), sym=True, name="mirrorglass")


def lights(b, on):
    # light bar on the front edge of the roof
    b.box(P(3.5, 29.85, -7.6), P(4.6, 31.1, 7.6), M.BLACKMETAL.but(name="barfins", pattern=lambda c: np.where((c.P[:, 2] / .8) % 1 < .4, .6, 1.1)), name="barhousing")
    b.box(P(3.35, 29.7, 7.35), P(4.8, 31.25, 7.85), M.DARKMETAL, sym=True, name="barend")
    b.beam(P(4.3, 30.0, 6.2), P(6.0, 29.9, 6.2), .6, .7, M.DARKMETAL, sym=True, name="barfoot")
    for grp, m, x, w in ((b, M.LAMP.but(name="barlens", pattern=_leds(10)), 3.31, .25), (on, M.LAMP_ON.but(name="baron", pattern=M.lit(_leds(10))), 3.2, .1)):
        grp.box(P(x, 30.0, .1), P(x + w, 30.95, 7.25), m, sym=True, name="barlens", density=6)
    # cube lamps at the foot of the A pillars
    c = P(-2.4, 19.4, 9.9)
    C.lamp(b, on, c, 1.5, 1.5, depth=1.2, lens=M.LAMP.but(name="cube", pattern=_leds(2, 2)), lens_on=M.LAMP_ON.but(name="cubeon", pattern=M.lit(_leds(2, 2))), sym=True)
    b.box(c + [.2, -1.6, -.3], c + [.8, -.8, .3], M.DARKMETAL, sym=True, name="cubefoot")


def spare(b, w):
    """Full-size spare leaning against the cage: copies of the road wheel w (they share its texture), outside to the rear."""
    al = math.radians(SPARE_LEAN)
    u, n = np.array([-math.cos(al), math.sin(al), 0]), np.array([math.sin(al), math.cos(al), 0])      # up along the wheel, its axle
    c, Q = P(*SPARE), np.stack([np.array([0, 0, -1.0]), u, n], 1)
    for p in w.parts:
        if p.mat.name != "disc":
            q = p.copy(p.name + "Spare")
            q.c, q.R = c + Q @ (p.c - w.pivot), Q @ p.R
            b.parts.append(q)

    def at(a, o, h=0.0):
        return c + u * a + n * o + np.array([0, 0, h])
    # carrier behind it: a plate on two legs, the hub bolted on with a big wing nut
    for h in (-1.6, 1.6):
        b.tube(P(21.6, 16.2, h * 1.3), at(.2, -2.0, h * .5), .36, CAGE, sides=4, name="carrierleg")
    b.beam(at(-1.2, -1.75), at(1.2, -1.75), 2.4, .4, M.DARKMETAL, up=tuple(n), name="carrierplate")
    b.cyl(at(0, .6), n, .42, 3.6, M.STEEL, sides=8, name="carrierbolt")
    b.cyl(at(0, 2.2), n, .8, .5, pop("wingnut", dirt=.2), sides=4, name="wingnut")
    b.beam(at(-1.5, 2.3), at(1.5, 2.3), .5, .4, pop("wingnut", dirt=.2), up=tuple(n), name="wingnut")
    # two ratchet straps over the tyre, clear of the rim
    for s in (-1, 1):
        h = s * 4.25
        r = math.sqrt(WR ** 2 - h ** 2) + .12
        pts = [P(21.5, 16.2, h), at(r * .55, -2.5, h), at(r - .1, -2.2, h), at(r + .06, -1.0, h), at(r + .06, 1.0, h), at(r - .1, 2.2, h), at(r * .55, 2.48, h), at(-r * .8, 2.48, h), P(29.35, 16.3, h)]
        b.path(pts, .95, BELT, h=.14, name="strap", skip=("east", "west", "down"))
        b.beam(at(-.9, 2.62, h), at(.9, 2.62, h), 1.2, .34, M.STEEL, up=tuple(n), name="ratchet")
        b.beam(at(.1, 2.85, h), at(1.1, 2.95, h), .8, .22, BLK, up=tuple(n), name="ratchetgrip")


def locker(b):
    """Hard-shell tool locker at the rear edge, the only storage: latches and handle above the tailgate."""
    x0, x1, h, y0, ys, y1 = 29.7, 32.96, 5.7, 16.2, 19.75, 21.25
    shell = BLK.but(name="locker", color=(58, 60, 66), pattern=lambda c: np.where((np.abs(c.n[1]) < .5) & ((c.P[:, 2] / 1.5) % 1 < .16), .68, 1.0))
    b.box(P(x0, y0, -h), P(x1, ys, h), shell, name="locker")
    b.box(P(x0 - .1, ys - .28, -h - .12), P(x1 + .1, ys + .06, h + .12), BLK, name="lockerseam")

    def lid(c):
        g = np.zeros(len(c.P), int)
        e = np.abs(c.P[:, 2] - 8)
        g[(e > 4.15) & (e < 4.75)] = 2
        if c.n[1] > .9:
            g[(e < 3.85) & (c.P[:, 0] > x0 + .5) & (c.P[:, 0] < x1 - .4)] = 6
            m = M.text_mask("TOOLS")
            g[M.stamp(m, (x0 + .75, 0, 8 + m.shape[1] * .18), (0, 0, -1), (1, 0, 0), .36)(c)] = 5
        return g
    m = M.PAINT.but(name="lockerlid", dirt=.4, wear=.03, density=2 / .36, asym=True, graphics=lid)
    b.box(P(x0 - .08, ys, -h - .1), P(x1 + .14, y1 - .35, h + .1), m, name="lockerlid")
    b.box(P(x0 + .22, y1 - .4, -h + .2), P(x1 - .16, y1, h - .2), m, name="lockerlid")
    for e in (-h - .02, h + .02):                             # corner guards
        for x in (x0 + .1, x1 - .04):
            b.box(P(x - .3, y0, e - .22), P(x + .3, ys - .25, e + .22), M.DARKMETAL, name="lockercorner")
    for s in (-1, 1):
        b.box(P(x1 - .05, ys - .32, s * 3.4 - .62), P(x1 + .2, ys + .95, s * 3.4 + .62), M.DARKMETAL, name="latchplate")
        b.box(P(x1 + .1, ys - .28, s * 3.4 - .38), P(x1 + .42, ys + .7, s * 3.4 + .38), M.CHROME, name="latch")
        b.box(P(x1 + .3, ys + .42, s * 3.4 - .5), P(x1 + .5, ys + .68, s * 3.4 + .5), M.STEEL, name="latchbail")
        b.box(P(x1 + .06, ys + .3, s * 1.15 - .16), P(x1 + .5, ys + .62, s * 1.15 + .16), M.DARKMETAL, name="handlefoot")
    b.box(P(x1 + .34, ys + .26, -1.35), P(x1 + .6, ys + .66, 1.35), M.RUBBER, name="handle")


def build():
    v = Vehicle("utv")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(8, 16, 0))
    brake = b.group("BrakeOn", P(33, 17, 0))
    chassis(b)
    cage(b)
    nose(b, on)
    bumper(b)
    door(b)
    rear_body(b, on, brake)
    rear_frame(b)
    engine(b)
    seat(b, 1)
    seat(b, -1)
    cockpit(b, v)
    lights(b, on)
    locker(b)

    fp, rp = front_corner(v), rear_corner(v)
    spare(b, v.find("WheelRL"))
    for r in [g for g in v.roots if g.name.endswith(("FL", "RL"))]:
        v.mirror(r, lambda n: n.replace("FL", "FR").replace("RL", "RR"))
    for s in ("FL", "FR"):
        v.susp("susp" + s.lower(), TRAVEL_F, pose_front(v, s, fp))
    for s in ("RL", "RR"):
        v.susp("susp" + s.lower(), TRAVEL_R, pose_rear(v, s, rp))
    steer_anim(v, fp)
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(colors=COLORS, width=1024, density=5.0, dirt=0.45, dirt_height=13.0, isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR"))
