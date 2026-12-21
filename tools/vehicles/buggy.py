"""Dune buggy: a beach buggy of the old school. One-piece fibreglass tub with bulging fenders and an upswept nose, flat low
windscreen, roll hoop, air-cooled flat four hanging out behind the rear axle, torsion-bar trailing arms all round.

All points are written as P(x, y, h): h = distance from the centre plane towards the vehicle's left (+Z); `sym=True` adds the
right-hand twin. Axles at x = -8.8 and 24, ride height y = 6."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vehicles.hitch import tow_ball
from vkit.shape import Group, Part, arm_angle, rot, Vehicle

TRAVEL_F, TRAVEL_R = 3.0, 3.5          # = vehicle.suspension in assets/modernvehicles/entities/buggy.json
FX, RX, WY, WR = -8.8, 24.0, 6.0, 6.0
WHF, WHR = 10.2, 10.15                 # wheel centres, h
WF, WRR = 3.6, 6.0                     # tyre widths
LOCK = 22
DRIVER = 5.9                           # seat centre, h (= riderPos.z)
HAND = (3.75, 14.7)                    # the hands of the sitidle2 pose, x / y
FLOOR = 4.1


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


def mir(p):
    return np.array([p[0], p[1], 16.0 - p[2]])


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


# ---------------------------------------------------------------- materials

BLK = M.PLASTIC_BLACK
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(27, 28, 31), edge=0.10)
CHROME = M.CHROME.but(name="chromed", dirt=.35)
TUBE = M.Mat("chrometube", (192, 197, 205), pattern=M.brushed(0, .05), edge=.16, reflect="strong", dirt=.5)
SUB = M.FRAME.but(name="subframe", color=(52, 54, 60), wear=.05)
BORE = M.BLACKMETAL.but(name="bore", color=(14, 14, 16), edge=0, wear=0, dirt=0)
CAST = M.CASTALU.but(name="cast", dirt=.5)
COOL = CAST.but(name="coolfins", color=(150, 153, 158), pattern=M.fins(.5, .45, 2, .34))
TAIL = M.TAIL.but(name="tailred", color=(196, 30, 26), ao=.2)
CLOTH = M.Mat("cloth", (70, 72, 80), grain=.06, edge=.06, dirt=.4)

# The "dark" slot of this vehicle's paint sheets carries a highlight colour: pinstripes, springs, fan shroud, flag.
POP = dict(red=(246, 182, 40), blue=(244, 150, 34), green=(246, 214, 46), orange=(250, 206, 60), yellow=(214, 62, 30), black=(236, 120, 28))
SECOND = dict(green=(236, 232, 214), orange=(240, 234, 216), yellow=(40, 44, 54))
ACC = dict(green=(28, 60, 34), orange=(74, 36, 22), yellow=(240, 236, 222), blue=(16, 30, 66))
COLORS = {k: {**p, "dark": POP[k], "secondary": SECOND.get(k, p["secondary"]), "accent": ACC.get(k, p["accent"])} for k, p in M.PALETTES.items()}


def painted(name, slot="primary", **kw):
    return M.PAINT.but(name=name, paint=slot, graphics=None, **kw)


def pop(name, **kw):
    return painted(name, "dark", wear=0, **kw)


def _line(x, xs, ys):
    return np.interp(x, xs, ys)


NUM = M.text_mask("42")


def roundel(c, g, cx, cy, r, px):
    """Race number on a side panel."""
    x, y = c.P[:, 0], c.P[:, 1]
    d = 1.0 if c.n[2] > 0 else -1.0
    q = np.hypot(x - cx, y - cy)
    g[q < r + .34] = 6
    g[q < r] = 5
    g[M.stamp(NUM, (cx - d * NUM.shape[1] * px / 2, cy + NUM.shape[0] * px / 2, 0), (d, 0, 0), (0, -1, 0), px)(c)] = 6
    return g


def band(g, d, w):
    """A wide stripe with a thin highlight line above it: d = distance above the stripe's centre line."""
    g[np.abs(d) < w] = 2
    g[(d > w + .28) & (d < w + .72)] = 4
    return g


def flake(c):
    """Gelcoat with a little metal flake and a soft fall-off towards the ground."""
    return (0.95 + 0.08 * M.smooth(c.P[:, 1], 5, 17)) * np.where(c.rnd > .95, 1.05, 1.0)


BODY = M.PAINT.but(name="body", pattern=flake, density=8, wear=0, edge=.06, dirt=.8, ao=.7)
PLAIN = M.PAINT.but(name="plain", pattern=flake, wear=0, edge=.08, dirt=.8)


# ---------------------------------------------------------------- small modelling helpers

def plate(g, a, b, c, t, mat, out=(0, 1, 0), under=BLK, name="plate", sym=False, rim=None, **kw):
    """Sheet whose outer surface runs from a to b (its length) and sideways as far as c; t thick behind that surface."""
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


def link_group(v, name, a, b):
    """Joint at a whose own y axis points to b; its x axis stays near the world's."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    y = unit(b - a)
    x = unit(np.array([1.0, 0, 0]) - y[0] * y)
    g = v.group(name, a)
    g.R = np.stack([x, y, np.cross(x, y)], 1)
    return g


def link_pose(g, a, b, a1, b1):
    return C.shock_pose(g, b, a, b1, a1)


def annulus(g, c, r1, r0, zs, mat, density=5, cut=None):
    """Flat ring r0..r1 cut out of one square: faces at the given z offsets (a pair). cut(r, angle) -> texels left out."""
    cx, cy, cz = c

    def alpha(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        r = np.hypot(x, y)
        a = (r < r1) & (r > r0)
        return a & ~cut(r, np.arctan2(y, x)) if cut else a
    p = g.box((cx - r1, cy - r1, cz + min(zs)), (cx + r1, cy + r1, cz + max(zs)), mat.but(alpha=alpha, edge=0), name="annulus", density=density, skip=("up", "down", "east", "west"))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    return p


def cyl(g, c, axis, r, length, mat, sides=8, hide=(), sym=False, **kw):
    """Group.cyl without the ends in `hide` ("east" = the end towards +axis, "west" = the other one)."""
    parts = g.cyl(c, axis, r, length, mat, sides=sides, **kw)
    for p in parts:
        p.skip |= set(hide)
    if sym:
        g.parts += [p.mirrored(p.name + "M") for p in parts]
    return parts


def bend(g, pts, w, mat, sym=False, **kw):
    """Round tube through points; the ends that butt inside the bends are left out."""
    out = []
    for k, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
        part = g.tube(p, q, w / 2, mat, sides=8, ext=w * .24, **kw)
        for t in part:
            t.skip |= ({"west"} if k else set()) | ({"east"} if k < len(pts) - 2 else set())
        out += part
    if sym:
        g.parts += [t.mirrored(t.name + "M") for t in out]


def shell(g, V, faces, mat, buried=None, sym=True, crease=40, **kw):
    """Smooth skin: no bevels inside, and no rim where buried(point) says that the edge runs out of sight."""
    tmp = Group(g.name, g.pivot)
    tmp._n = g._n + 1
    K.skin(tmp, V, faces, mat, crease=crease, ridge=mat.but(edge=.03), **kw)
    g._n = tmp._n
    rims = {id(p) for p in tmp.parts if p.name.split("_")[0] == kw["name"] + "e"}
    for p in tmp.parts:
        if id(p) in rims:
            p.skip |= {"east", "west"}
    g._add([p for p in tmp.parts if not (buried and id(p) in rims and buried(p.c))], sym)


def sweep(curve, sec, crest=8.0, wide=1.0, deep=1.0, back=0.0, both=False):
    """Lattice of a shell: the side-view line `curve` [(x, y)...] swept with the cross section sec [(dh, drop)...]; the drop is
    measured along the line's normal. crest: h of the section's origin, wide / deep: scale of dh and of the drops (of the outer
    ones only, unless both), back: shifts the outermost points along x; each a number or one value per station."""
    A = np.array(curve, float)
    n = len(A)
    crest, wide, deep, back = (np.broadcast_to(np.asarray(q, float), (n,)) for q in (crest, wide, deep, back))
    m = max(abs(s[0]) for s in sec)
    out = []
    for i in range(n):
        d = [unit(A[k + 1] - A[k]) for k in (i - 1, i) if 0 <= k < n - 1]
        t = unit(sum(d))
        f = 1 / max(.5, abs(t @ d[0]))
        nn = np.array([t[1], -t[0]])                 # the line runs backwards-to-front, so this looks outwards
        for dh, q in sec:
            q = q * f * (deep[i] if dh > 0 or both else 1)
            out.append(P(A[i, 0] - nn[0] * q + back[i] * (abs(dh) / m) ** 2, A[i, 1] - nn[1] * q, crest[i] + dh * wide[i]))
    return out


# ---------------------------------------------------------------- wheels

def wheel(g, c, width, rear, o=1):
    """Slotted alloy with a sand tyre: ribs in front, paddles behind. o = 1: the outside is towards +z."""
    cx, cy, cz = c
    side = M.RUBBER.but(name="sidewall", dirt=.6, color=(38, 38, 41), edge=.2, pattern=lambda q: 1 - .22 * (np.abs(np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy) - 4.5) < .12))
    crown = M.TREAD.but(name="crown", color=(33, 33, 36), dirt=1.2, edge=.1)
    tread = M.TREAD.but(name="paddle", color=(46, 46, 49), dirt=1.1, edge=.2)
    n = 16
    flat = ("east", "west", "north", "south")
    out, inn = ("south", "north") if o > 0 else ("north", "south")
    t = math.tan(math.pi / n)
    g.ring(c, "z", 5.45 if rear else 5.75, 2.0, width * .62, crown, sides=n, name="crown", skip=("down",) + flat)
    for s in (-1, 1):
        zs = cz + s * width * .385
        g.radial(c, "z", n, lambda q: q.box((cx - 5.1 * t, cy + 4.86, zs - width * .13), (cx + 5.1 * t, cy + 5.16, zs + width * .13), crown,
                                            rot_=(s * (26 if rear else 34), 0, 0), name="shoulder", skip=("down", "east", "west", "north" if s > 0 else "south")))
    for p in g.ring(c, "z", 4.85, 1.5, width * .98, side, sides=n, name="sidewall", skip=flat):
        p.face_mats["down"] = M.DARKMETAL
    annulus(g, c, 4.8, 3.3, (-width * .49, width * .49), side)
    if rear:
        def lugs(q):
            for s in (-1, 1):
                for p, at, r in ((q.box((-.26, -.5, -1.5), (.26, .5, 1.5), tread, name="paddle", skip=("down", "north" if s > 0 else "south"))[0], (-.42, 5.5, s * 1.32), (0, s * 17, 0)),
                                 (q.box((-.28, -.55, -.36), (.28, .55, .36), tread, name="paddletip", skip=("down", "north" if s > 0 else "south"))[0], (-.95, 5.02, s * 2.72), (s * 24, s * 17, 0))):
                    p.c, p.R = np.array(c) + at, rot(*r)
        g.radial(c, "z", 14, lugs)
    else:
        for z in (-.6, .6):
            g.ring((cx, cy, cz + z), "z", 6.0, .4, .7, tread, sides=n, name="rib", skip=("down",))
    # rim: polished lip, deep dish with five slots, centre cap
    g.ring((cx, cy, cz + o * width * .47), "z", 3.52, .34, .34, CHROME, sides=n, name="lip", skip=(inn,))
    zf = cz + o * (width * .5 - (1.5 if rear else .75))

    def slots(r, a):
        k = (a / (2 * math.pi) * 5 + .25) % 1 - .5
        return np.hypot(k * 2 * math.pi * 2.18 / 5, (r - 2.2) / .85) < .74

    def machined(q):
        r = np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy)
        return np.where(np.abs(r - 3.0) < .09, .7, np.where(r > 3.0, 1.06, 1.0))
    mag = M.ALU.but(name="mag", color=(196, 199, 204), dirt=.5, pattern=machined)
    annulus(g, (cx, cy, zf), 3.42, -1, (-.14, .14), mag, density=7, cut=slots)
    annulus(g, (cx, cy, zf - o * .75), 3.3, -1, (-.1, .1), BORE.but(name="dish", color=(26, 26, 29)), density=4)
    g.cyl((cx, cy, zf + o * .2), "z", 1.3, .4, mag, sides=8, name="boss")
    g.radial(c, "z", 5, lambda q: q.box((cx - .15, cy + .78, zf + o * .4 - .12), (cx + .15, cy + 1.08, zf + o * .4 + .12), CHROME, name="nut", skip=(inn,)))
    g.cyl((cx, cy, zf + o * .5), "z", .62, .5, pop("cap", dirt=.3), sides=8, name="cap")
    drum = CAST.but(name="drum", pattern=M.fins(.5, .4, 2, .4))
    g.cyl((cx, cy, cz - o * (width * .5 - .5)), "z", 2.55, 1.3, drum, cap=CAST, sides=12, name="drum")


# ---------------------------------------------------------------- suspension (left side, mirrored)

def coilover(v, tag, top, low, r, wire, turns, perch):
    """Shock<tag> turns about the top mount (body); its child Spring<tag> also squashes (shaft, coil, lower perch)."""
    d, L = unit(low - top), np.linalg.norm(low - top)
    g = link_group(v, "Shock" + tag, top, low)
    g.cyl(top, "x", r * .5, r * 1.6, M.DARKMETAL, sides=8, name="eye")
    g.tube(top + d * .3, top + d * L * .55, r * .52, CHROME, sides=8, name="body")
    g.cyl(top + d * (perch - .22), d, r * 1.04, .44, M.DARKMETAL, sides=8, name="collar")
    s = g.group("Spring" + tag, top + d * perch)
    s.R = g.R
    s.tube(top + d * L * .45, low - d * .2, r * .27, M.STEEL, sides=4, name="shaft")
    s.cyl(low - d * .8, d, r * 1.02, .4, M.DARKMETAL, sides=8, name="perch")
    s.box(low - .4, low + .4, M.DARKMETAL, name="eye")
    s.coil(top + d * (perch + .1), low - d * 1.0, r * .88, wire, turns, pop("coil", edge=.2, dirt=.4), segs=5, name="coil")


FRONT = dict(up=((-13.9, 9.0), (-8.9, 7.9)), low=((-13.9, 6.2), (-8.9, 5.1)))
KP = P(FX, WY, 8.4)
TIE = (P(FX + 2.5, 6.6, 1.8), P(FX + 2.4, 5.5, 7.7))
SHOCK_F = (P(-10.3, 15.0, 5.5), P(-10.9, 5.8, 6.55))


def front_corner(v):
    """Two trailing arms per side on the ends of the twin torsion tubes; the king pin rides between them."""
    t = "FL"
    for nm, key in (("ArmUp", "up"), ("ArmLow", "low")):
        (px, py), (ex, ey) = FRONT[key]
        g = v.group(nm + t, P(px, py, 6.2))
        g.cyl(P(px, py, 6.2), "z", .95, .9, M.DARKMETAL, sides=8, name="armeye")
        g.beam(P(px, py, 6.2), P(-10.2, py + (ey - py) * .74, 6.3), .75, 1.15, SUB, name="arm")
        g.beam(P(-10.4, py + (ey - py) * .7, 6.3), P(ex, ey, 7.3), .7, 1.0, SUB, name="arm", ext=.2)
        g.box(P(ex - .42, ey - .42, 6.9), P(ex + .42, ey + .42, 7.9), M.STEEL, name="joint")
    s = v.group("Susp" + t, P(FX, WY, 7.6))
    s.box(P(-11.3, 5.0, 6.35), P(FX, 5.7, 7.2), M.DARKMETAL, name="shocktab")
    s.box(P(FX - .5, 4.6, 7.35), P(FX + .5, 8.4, 8.0), CAST, name="link")
    k = s.group("Steer" + t, KP)
    k.box(P(FX - .55, 4.2, 8.0), P(FX + .55, 7.9, 8.75), CAST, name="knuckle")
    k.beam(P(FX, 5.4, 8.2), TIE[1], .55, .5, CAST, name="steerarm", ext=.15)
    hub = P(FX, WY, WHF)
    w = k.group("Wheel" + t, hub)
    wheel(w, tuple(hub), WF, False)
    g = link_group(v, "Tie" + t, *TIE)
    g.tube(*TIE, .24, M.STEEL, sides=4, name="tie")
    g.box(TIE[1] - .38, TIE[1] + .38, M.STEEL, name="rodend")
    coilover(v, t, *SHOCK_F, 1.0, .42, 4, 1.2)


ARM_PIV = P(14.4, 6.2, 6.3)
CV_R = (P(24.0, 7.0, 1.9), P(RX, WY, 6.8))
SHOCK_R = (P(25.4, 16.2, 5.9), P(26.0, 6.0, 6.2))


def rear_corner(v):
    t = "RL"
    g = v.group("Arm" + t, ARM_PIV)
    g.cyl(ARM_PIV, "z", 1.3, 1.1, M.DARKMETAL, sides=8, name="pivot")
    g.cyl(ARM_PIV + [0, 0, .6], "z", .6, .4, M.STEEL, sides=8, name="pivotcap")
    g.beam(P(14.6, 6.2, 6.3), P(22.4, 6.05, 6.35), .7, 2.0, SUB, name="arm")
    g.beam(P(15.6, 6.2, 6.3), P(21.8, 6.05, 6.35), .82, .7, pop("armflash", dirt=.8), name="inlay")
    g.box(P(22.2, 4.6, 5.9), P(26.7, 7.4, 6.75), CAST, name="carrier")
    g.cyl(P(RX, WY, 6.6), "z", 1.5, 1.0, CAST, sides=8, name="hubcarrier")
    hub = P(RX, WY, WHR)
    w = g.group("Wheel" + t, hub)
    wheel(w, tuple(hub), WRR, True)
    g = link_group(v, "Cv" + t, *CV_R)
    g.tube(*CV_R, .42, M.STEEL, sides=8, name="shaft")
    d = unit(CV_R[1] - CV_R[0])
    g.cyl(CV_R[0] + d * .7, d, 1.0, 1.4, M.RUBBER.but(name="boot", pattern=lambda c: np.where((c.st[:, 0] / .37) % 1 < .4, .6, 1.2)), sides=8, name="boot")
    coilover(v, t, *SHOCK_R, 1.1, .46, 4.5, 1.3)


def shock_turn(v, side, top, low, low1, perch):
    L0, L1 = np.linalg.norm(low - top), np.linalg.norm(low1 - top)
    q = link_pose(v.find("Shock" + side), top, low, top, low1)
    return {"Shock" + side: dict(rot=q["rot"]), "Spring" + side: dict(stretch=(1, (L1 - perch) / (L0 - perch), 1))}


def pose_front(v, side):
    m = (lambda p: p) if side == "FL" else mir

    def pose(d):
        out = {}
        for key, nm in (("up", "ArmUp"), ("low", "ArmLow")):
            p, e = FRONT[key]
            a = arm_angle(p, e, d)
            out[nm + side] = dict(rot=(0, 0, a))
        r = np.array([e[0] - p[0], e[1] - p[1], 0])
        mv = rot(0, 0, a) @ r - r                   # both arms are parallel: the king pin moves without turning
        out["Susp" + side] = dict(off=tuple(mv))
        out["Tie" + side] = link_pose(v.find("Tie" + side), m(TIE[0]), m(TIE[1]), m(TIE[0]), m(TIE[1] + mv))
        out.update(shock_turn(v, side, m(SHOCK_F[0]), m(SHOCK_F[1]), m(SHOCK_F[1] + mv), 1.2))
        return out
    return pose


def pose_rear(v, side):
    m = (lambda p: p) if side == "RL" else mir

    def pose(d):
        a = arm_angle(ARM_PIV[:2], (RX, WY), d)

        def mv(p):
            return ARM_PIV + rot(0, 0, a) @ (p - ARM_PIV)
        out = {"Arm" + side: dict(rot=(0, 0, a)), "Cv" + side: link_pose(v.find("Cv" + side), m(CV_R[0]), m(CV_R[1]), m(CV_R[0]), m(mv(CV_R[1])))}
        out.update(shock_turn(v, side, m(SHOCK_R[0]), m(SHOCK_R[1]), m(mv(SHOCK_R[1])), 1.3))
        return out
    return pose


def steer_anim(v):
    """Knuckles, steering wheel and tie rods; the rack slides sideways under the tie rods."""
    keys = {}
    for f in range(0, 21, 2):
        s = (f - 10) / 10
        R = rot(0, LOCK * s, 0)
        e = {"SteerFL": dict(rot=(0, LOCK * s, 0)), "SteerFR": dict(rot=(0, LOCK * s, 0)), "SteeringWheel": dict(rot=(0, 0, 120 * s))}
        for side, m in (("FL", lambda p: p), ("FR", mir)):
            a, b, k = m(TIE[0]), m(TIE[1]), m(KP)
            b1 = k + R @ (b - k)
            e["Tie" + side] = link_pose(v.find("Tie" + side), a, b, a + np.array([0, 0, b1[2] - b[2]]), b1)
        keys[f] = e
    v.anim("steer", 21, keys)


# ---------------------------------------------------------------- chassis

def chassis(b):
    tread = M.RUBBER.but(name="floormat", pattern=lambda c: np.where((c.P[:, 2] / .7) % 1 < .3, .7, 1.1), color=(50, 51, 56), dirt=.8)
    b.box(P(-2.2, 3.5, -10.9), P(18.0, 3.95, 10.9), SUB, name="pan")
    b.box(P(-2.0, 3.8, -10.6), P(12.0, FLOOR, 10.6), tread, name="floor")
    # backbone and frame head, twin torsion tubes with their end plates
    b.box(P(-2.2, 3.9, -1.35), P(17.6, 7.6, 1.35), BLK, name="tunnel")
    b.box(P(-14.2, 5.4, -2.0), P(-2.2, 9.2, 2.0), SUB, name="framehead")
    for y in (9.0, 6.2):
        b.tube(P(-13.9, y, -5.8), P(-13.9, y, 5.8), 1.05, SUB, sides=8, name="torsiontube")
    b.box(P(-14.5, 5.6, 3.9), P(-13.3, 9.6, 4.5), SUB, sym=True, name="beamplate")
    b.tube(P(-13.5, 9.4, 4.6), P(-10.3, 15.2, 5.1), .5, SUB, sides=4, sym=True, name="tower")
    b.tube(P(FX + 2.5, 6.6, -1.9), P(FX + 2.5, 6.6, 1.9), .5, M.ALU, sides=8, name="rack")
    # tub between the front wheels
    b.box(P(-13.2, 8.8, -4.7), P(-2.2, 11.9, 4.7), DARK, name="innertub")
    b.box(P(-9.6, 11.6, -4.9), P(-2.2, 14.0, 4.9), DARK, name="innertub")
    b.box(P(-2.45, 3.7, -11.5), P(-2.0, 14.6, 11.5), DARK, name="firewall")
    # rear: torsion tube, cabin bulkhead, frame horns round the gearbox
    b.tube(P(14.4, 6.2, -5.9), P(14.4, 6.2, 5.9), 1.1, SUB, sides=8, name="torsiontuber")
    b.box(P(17.5, 3.7, -8.2), P(18.0, 17.5, 8.2), DARK, name="bulkhead")
    b.beam(P(17.6, 5.6, 2.2), P(29.5, 5.4, 3.4), .9, 1.1, SUB, sym=True, name="horn")
    b.tube(P(18.0, 8.0, 5.0), P(25.4, 16.4, 5.0), .5, SUB, sides=4, sym=True, name="rtower")
    b.tube(P(25.4, 16.2, -5.1), P(25.4, 16.2, 5.1), .45, SUB, sides=4, name="rtowerbar")
    b.box(P(18.0, 5.6, -2.0), P(25.6, 8.6, 2.0), CAST, name="gearbox")


# ---------------------------------------------------------------- fibreglass

FF = [(.9, 7.6), (.3, 10.8), (-1.5, 14.0), (-4.4, 16.5), (-8.0, 17.6), (-11.4, 17.0), (-14.0, 15.1), (-15.6, 12.5), (-16.2, 9.6)]
FF_CREST = [9.3, 9.3, 9.3, 9.3, 9.3, 9.2, 9.0, 8.7, 8.4]
FF_WIDE = [1, 1, 1, 1, 1, 1, .97, .9, .84]
FF_DEEP = [.4, .5, .65, .75, .8, .7, .5, .42, .38]
FSEC = [(-4.5, 4.8), (-3.4, 2.3), (-1.8, .65), (0, 0), (1.7, .5), (2.9, 1.6), (3.45, 3.1)]
RF = [(15.0, 7.6), (15.6, 11.0), (17.3, 14.5), (20.2, 17.2), (24.0, 18.3), (27.6, 17.5), (30.2, 15.5), (31.9, 13.2), (33.0, 12.5)]
RF_DEEP = [.4, .45, .6, .85, 1, .85, .6, .42, .3]
RSEC = [(-3.9, 5.6), (-3.1, 2.5), (-1.7, .65), (0, 0), (1.7, .45), (2.95, 1.5), (3.6, 3.3)]
HOOD = [(-.8, 17.6), (-3.2, 17.05), (-6.5, 15.9), (-10.0, 14.3), (-13.0, 12.8), (-15.4, 12.05), (-17.0, 12.15), (-17.35, 11.4), (-16.6, 9.9), (-15.0, 8.9)]
HOOD_W = [11.2, 9.6, 6.4, 6.0, 6.1, 6.2, 6.2, 6.2, 6.3, 6.2]
HOOD_D = [2.4, 1.55, 1.2, 1.1, 1.0, .85, .7, .6, .4, .2]
HOOD_B = [0, 0, 0, 0, 0, .5, 1.3, 1.3, .9, .4]
SIDE = [(-2.0, 15.6), (.4, 14.9), (3.0, 12.5), (7.0, 11.2), (12.0, 11.4), (15.0, 13.2), (17.8, 16.2)]


def hood_gfx(c):
    """Two stripes over the nose and a number roundel between them, readable from the front."""
    x, h = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(x), int)
    g[(h > .55) & (h < 2.25)] = 2
    g[(h > 2.6) & (h < 3.05)] = 4
    if c.P[:, 1].mean() > 11 and c.n[1] > .3:
        r = np.hypot((x + 8.6) * 1.1, h)
        g[r < 3.0] = 6
        g[r < 2.66] = 5
        px = .52
        g[M.stamp(NUM, (-8.6 + 2.5 * px, 0, 8 - NUM.shape[1] * px / 2), (0, 0, 1), (-1, 0, 0), px)(c)] = 6
    return g


def side_gfx(c):
    g = np.zeros(len(c.P), int)
    if abs(c.n[2]) < .35:
        return g
    x, y = c.P[:, 0], c.P[:, 1]
    band(g, y - _line(x, [-2, 2, 7, 12, 16, 18], [8.2, 6.9, 6.5, 6.9, 8.4, 9.6]), .62)
    return roundel(c, g, 7.6, 8.4, 2.1, .44)


def bodywork(b):
    # nose and cowl in one piece
    sec = [(-1, 1), (-.84, .4), (-.46, .08), (.46, .08), (.84, .4), (1, 1)]
    V = sweep(HOOD, sec, 0, HOOD_W, HOOD_D, HOOD_B, both=True)
    mid = P(-8, 8)
    shell(b, V, K.grid(len(HOOD), 6), BODY.but(name="hood", asym=True, graphics=hood_gfx), sym=False, buried=lambda c: -15 < c[0] < -5 or c[0] > -1, out=lambda c: c - mid, back=DARK, name="hood")
    # fenders
    for line, sec, cr, wd, dp, nm, x, h in ((FF, FSEC, FF_CREST, FF_WIDE, FF_DEEP, "fender", FX, 6.2), (RF[::-1], RSEC, 9.7, 1, RF_DEEP[::-1], "rfender", RX, 6.2)):
        mid = P(x, 6, 9.6)
        shell(b, sweep(line, sec, cr, wd, dp), K.grid(len(line), 7), BODY.but(name=nm), buried=lambda c, h=h: c[2] < 8 + h and c[0] < 26, out=lambda c, mid=mid: c - mid, back=DARK, name=nm)
    # cockpit side: rolled top edge, belly, tuck-in under the floor
    V = [p for x, y in SIDE for p in (P(x, y - .7, 10.5), P(x, y, 11.1), P(x, y - .75, 11.85), P(x, 8.9 + (y - 11.2) * .35, 12.25), P(x, 5.9, 11.9), P(x, 4.0, 10.7))]
    shell(b, V, K.grid(len(SIDE), 6), BODY.but(name="side", asym=True, graphics=side_gfx), buried=lambda c: c[2] < 18.65 or c[0] < -1.5 or c[0] > 17,
          out=lambda c: (0, 1, .3) if c[1] > 10.8 and c[2] < 19.2 else (0, 0, 1), back=DARK, name="side")
    for (x0, y0), (x1, y1) in zip(SIDE[:-1], SIDE[1:]):
        b.beam(P(x0, (y0 + 3) / 2, 10.55), P(x1, (y1 + 3) / 2, 10.55), .3, (y0 + y1) / 2 - 4.0, CLOTH, name="liner", sym=True, ext=.06, skip=("east", "west", "down"))
    V = [P(-1.2, 15.3, 9.4), P(-1.2, 15.35, 10.6), P(-1.2, 15.42, 11.15), P(-1.2, 14.65, 11.92), P(-1.2, 12.5, 12.18),
         P(-4.0, 15.0, 9.4), P(-4.0, 15.2, 10.4), P(-4.0, 15.3, 11.1), P(-3.8, 14.5, 12.1), P(-2.6, 12.4, 12.3)]
    shell(b, V, K.grid(2, 5), BODY.but(name="cowlside"), buried=lambda c: True, out=lambda c: (-.2, 1, .4), back=DARK, name="cowlside")       # cowl, fender and side meet here
    # rear deck behind the seats
    sec = [(-1, 1), (-.8, .3), (.8, .3), (1, 1)]
    V = sweep([(23.4, 17.3), (21.4, 18.1), (18.8, 18.2), (17.4, 17.2)], sec, 0, [7.4, 7.6, 8.4, 9.0], [1.2, 1.2, 1.2, 1.6], both=True)
    shell(b, V, K.grid(4, 4), BODY.but(name="deck"), sym=False, buried=lambda c: abs(c[2] - 8) > 7, out=(0, 1, 0), back=DARK, name="deck")


# ---------------------------------------------------------------- front: lamps, bumper, screen

def _round(cy, cz, r0):
    def f(c):
        l = np.abs(c.P[:, 2] - 8)
        r = np.hypot(c.P[:, 1] - cy, l - (cz - 8)) / r0
        return 1.08 - .30 * M.smooth(r, .2, 1.1) - .15 * ((r * 3.2) % 1 < .3) - .10 * ((l * 1.7) % 1 < .22)
    return f


def lights(b, on, brake):
    c = P(-14.0, 15.3, 5.6)
    cyl(b, c + [1.0, 0, 0], "x", 1.85, 1.7, CHROME, sides=12, hide=("west",), name="bucket", sym=True)
    cyl(b, c + [2.2, 0, 0], "x", 1.35, 1.0, CHROME, hide=("west",), name="bucketback", sym=True)
    cyl(b, c + [2.9, 0, 0], "x", .7, .7, CHROME, hide=("west",), name="bucketend", sym=True)
    b.ring(c, "x", 1.98, .4, .5, CHROME, sides=16, name="bezel", sym=True, skip=("east", "down"))
    cyl(b, c + [.05, 0, 0], "x", 1.6, .3, M.LAMP.but(name="roundlamp", color=(240, 242, 236), ao=0, pattern=_round(c[1], c[2], 1.6)), sides=16, hide=("east",), name="lens", sym=True, density=6)
    cyl(on, c + [-.06, 0, 0], "x", 1.58, .24, M.LAMP_ON.but(name="roundlampon", pattern=M.lit(_round(c[1], c[2], 1.6))), sides=16, hide=("east",), name="lenson", sym=True, density=6)
    b.tube(c + [1.0, -1.6, 0], c + [1.2, -3.2, 0], .45, CHROME, sides=8, name="lampstem", sym=True)
    # turn lamps on the fender noses
    b.cyl(P(-15.35, 13.4, 9.0), (-1, .55, 0), .62, 1.1, CHROME, sides=8, name="turnrim", sym=True)
    b.cyl(P(-15.65, 13.56, 9.0), (-1, .55, 0), .48, .8, M.INDICATOR, sides=8, name="turn", sym=True)
    # tail lamps: two round ones a side in the ends of the rear fenders; the inner one is the running lamp, both brake
    for h in (8.7, 10.9):
        q = P(31.6, 14.1, h)
        cyl(b, q, "x", .98, 1.6, CHROME, name="tailrim", sym=True)
        cyl(b, q + [.12, 0, 0], "x", .78, 1.6, TAIL, hide=("west",), name="tail", sym=True)
        if h < 10:
            cyl(on, q + [.2, 0, 0], "x", .77, 1.6, M.TAIL_ON, hide=("west",), name="tailon", sym=True)
        cyl(brake, q + [.28, 0, 0], "x", .76, 1.6, M.BRAKE_ON, hide=("west",), name="brakeon", sym=True)


TOW_X = 36.0                           # = vehicle.tow.x: far enough back for a drawbar to swing clear of the pipes


def bumpers(b):
    r = .5
    b.tube(P(-17.8, 7.9, -5.4), P(-17.8, 7.9, 5.4), r, TUBE, sides=8, name="bumper", ext=.1)
    b.tube(P(-17.8, 7.9, 5.4), P(-16.4, 7.9, 8.0), r, TUBE, sides=8, sym=True, name="bumper", ext=.12)
    bend(b, [P(-14.0, 7.6, 2.6), P(-17.6, 7.9, 2.6), P(-18.2, 10.2, 2.6), P(-17.7, 12.9, 2.6)], .84, TUBE, name="override", sym=True)
    b.tube(P(-17.7, 12.9, -2.6), P(-17.7, 12.9, 2.6), .42, TUBE, sides=8, name="override", ext=.2)
    # engine guard: two hoops and a cross bar with the tow ball
    bend(b, [P(28.6, 5.4, 5.2), P(32.8, 5.8, 5.2), P(33.7, 8.0, 5.2), P(33.2, 10.6, 5.2), P(30.0, 11.6, 5.6)], .9, TUBE, name="guard", sym=True)
    b.tube(P(33.0, 6.0, -5.2), P(33.0, 6.0, 5.2), r, TUBE, sides=8, name="guardbar")
    tow_ball(b, TOW_X, (31.4, 34.4), 5.0)


def screen(b):
    foot, top = P(-1.5, 17.3), P(1.7, 22.9)
    w = 8.9
    n = unit([-(top - foot)[1], (top - foot)[0], 0])

    def alpha(c):
        z, y = c.P[:, 2], c.P[:, 1]
        a, e = z + .1 + (22.9 - y) * 1.1, 17.0 - z + (y - 17.3) * 1.1
        return (np.abs(a - 4.2) < .26) | (np.abs(a - 5.1) < .12) | (np.abs(e - 2.8) < .13)
    b.beam(foot, top, 2 * w, .1, M.GLASS.but(name="pane", density=8, color=(186, 204, 212), alpha=alpha), up=n, name="pane", skip=("north", "south", "east", "west"))
    for e, t in ((foot, .5), (top, .42)):
        b.beam(e + [0, 0, -w], e + [0, 0, w], t, .42, CHROME, up=n, name="paneframe", ext=.2)
    b.beam(foot + [0, 0, w], top + [0, 0, w], .42, .42, CHROME, up=n, sym=True, name="paneframe")
    b.beam(P(1.0, 16.6, w + .1), foot + (top - foot) * .62 + [0, 0, w + .1], .3, .3, CHROME, sym=True, name="panestay")
    b.box(P(-2.2, 16.2, w - .6), P(-.8, 17.5, w + .6), CHROME, sym=True, name="panefoot")
    b.box(foot + [-.5, -.5, -w], foot + [.6, .05, w], M.RUBBER, name="seal")
    # mirror on the frame
    b.box(P(1.5, 22.7, -.25), P(2.1, 23.6, .25), CHROME, name="mirrorarm")
    b.box(P(1.5, 23.3, -1.7), P(2.0, 24.4, 1.7), CHROME, name="mirror")
    b.box(P(1.95, 23.42, -1.55), P(2.08, 24.28, 1.55), M.MIRROR, name="mirrorglass")


def hoop(b):
    r = .68
    pts = [P(18.6, 15.0, 8.2), P(18.6, 22.6, 8.0), P(18.6, 25.0, 6.6), P(18.6, 26.0, 4.4)]
    bend(b, pts, 2 * r, TUBE, sym=True, name="hoop")
    b.tube(mir(pts[-1]), pts[-1], r, TUBE, sides=8, name="hoop")
    b.tube(P(18.9, 24.4, 7.0), P(26.6, 16.4, 6.5), .52, TUBE, sides=8, sym=True, name="brace")
    b.tube(P(18.7, 19.6, -7.9), P(18.7, 19.6, 7.9), .4, TUBE, sides=4, name="hoopbar")
    b.cyl(P(18.6, 17.9, 8.15), "y", 1.15, .4, CHROME, sides=8, sym=True, name="hoopfoot")


# ---------------------------------------------------------------- engine

def engine(b):
    b.box(P(25.6, 4.9, -2.1), P(30.8, 10.0, 2.1), CAST, name="crankcase")
    b.box(P(25.8, 4.4, -1.6), P(30.2, 5.0, 1.6), CAST.but(name="sump", pattern=M.fins(.5, .45, 0, .5)), name="sump")
    tin = painted("tin", "accent", wear=0, dirt=.5)
    for x in (27.5, 30.0):
        b.box(P(x - 1.0, 6.4, 2.0), P(x + 1.0, 9.0, 5.0), COOL, sym=True, name="cylinder")
        bend(b, [P(x, 6.9, 5.0), P(x + .2, 5.0, 4.9), P(31.6, 4.5, 3.9)], .7, CHROME, sym=True, name="header")
    b.box(P(26.2, 8.7, 2.0), P(31.1, 9.5, 5.3), tin, sym=True, name="enginetin")
    b.box(P(26.4, 6.0, 4.9), P(31.0, 8.9, 5.7), COOL.but(name="head", pattern=M.fins(.5, .45, 1, .4)), sym=True, name="head")
    b.box(P(26.7, 6.3, 5.6), P(30.7, 8.5, 6.2), CHROME, sym=True, name="rockercover")
    # fan shroud: a bent box over the engine with the fan in the middle
    sh = pop("shroud", dirt=.4)
    V = [P(0, y, h) for y, h in ((9.3, 5.2), (13.0, 5.2), (15.6, 3.4), (16.5, 1.4), (16.5, -1.4), (15.6, -3.4), (13.0, -5.2), (9.3, -5.2))]
    for x, s in ((28.2, 1), (26.0, -1)):
        K.skin(b, [p + [x, 0, 0] for p in V], [(0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)], sh, out=(s, 0, 0), back=False, rim=False, flat=False, name="shroud")
    for p, q in zip(V[:-1], V[1:]):
        b.beam(p + [27.1, 0, 0], q + [27.1, 0, 0], 2.5, .4, sh, up=((p + q) / 2 - P(0, 12, 0)), name="shroudrim", ext=.1)
    b.ring(P(28.35, 13.0, 0), "x", 2.75, .4, .5, CHROME, sides=16, name="fanring", skip=("west",))
    b.cyl(P(28.2, 13.0, 0), "x", 2.45, .16, BORE, sides=12, name="fanhole")
    b.radial(P(28.35, 13.0, 0), "x", 12, lambda g: g.box(P(28.2, 13.6, -.16), P(28.5, 15.3, .16), M.ALU, rot_=(0, 34, 0), name="blade", skip=("down",)))
    # generator on its stand, pulleys and belt
    b.cyl(P(29.4, 13.0, 0), "x", 1.15, 2.2, M.DARKMETAL, sides=12, name="generator")
    b.box(P(28.8, 9.8, -.8), P(30.0, 12.2, .8), CAST, name="stand")
    b.cyl(P(30.9, 13.0, 0), "x", 1.35, .5, CHROME, sides=12, name="pulley")
    b.cyl(P(31.2, 13.0, 0), "x", .4, .4, M.STEEL, sides=8, name="pulleynut")

    def holes(c):
        y, z = c.P[:, 1] - 7.6, c.P[:, 2] - 8
        return np.where((np.abs(np.hypot(y, z) - 1.2) < .28) & ((np.arctan2(y, z) / (2 * math.pi) * 6) % 1 < .5), .3, 1.0)
    b.cyl(P(31.0, 7.6, 0), "x", 1.95, .5, M.ALU.but(name="crankpulley", pattern=holes), sides=16, name="crankpulley")
    b.cyl(P(31.35, 7.6, 0), "x", .5, .4, M.STEEL, sides=8, name="pulleynut")
    for s in (-1, 1):
        b.beam(P(30.95, 7.9, s * 1.92), P(30.95, 13.0, s * 1.32), .3, .42, M.RUBBER, up=(1, 0, 0), name="belt")
    b.ring(P(30.95, 13.0, 0), "x", 1.45, .25, .4, M.RUBBER, sides=12, name="belt")
    # coil, distributor, plug leads
    b.cyl(P(28.9, 11.4, 2.9), "x", .55, 2.2, M.BLACKMETAL, cap=M.BRASS, sides=8, name="coilcan")
    b.cyl(P(30.0, 10.6, -1.5), "y", .55, 1.6, M.Mat("distcap", (150, 70, 40), grain=.04, edge=.15), sides=8, name="distributor")
    lead = painted("lead", "dark", wear=0)
    for s, x in ((1, 27.6), (1, 30.2), (-1, 27.6), (-1, 30.2)):
        b.path([P(30.0, 11.5, -1.5), P(30.2, 11.7, s * 2.6), P(x + .3, 9.6, s * 5.3), P(x, 8.4, s * 5.5)], .2, lead, name="lead", skip=("east", "west"))
    # twin carburettors with round chrome air cleaners
    x = 28.9
    b.box(P(x - .8, 9.4, 3.7), P(x + .8, 11.0, 4.7), CAST, sym=True, name="manifold")
    b.box(P(x - 1.0, 10.8, 3.4), P(x + 1.0, 12.8, 5.0), M.BRASS.but(name="carb", color=(186, 168, 120)), sym=True, name="carb")
    b.cyl(P(x, 13.1, 4.2), "y", 1.2, .5, CAST, sides=12, sym=True, name="carbtop")
    cyl(b, P(x, 14.0, 4.2), "y", 1.75, 1.3, M.Mat("filter", (206, 170, 110), pattern=lambda c: np.where((c.st[:, 1] / .34) % 1 < .45, .68, 1.08), grain=.04, edge=0), sides=12, hide=("east",), sym=True, name="filter")
    cyl(b, P(x, 14.8, 4.2), "y", 1.95, .35, CHROME, sides=16, hide=("west",), sym=True, name="filterlid")
    b.cyl(P(x, 15.05, 4.2), "y", .3, .4, CHROME, sides=8, sym=True, name="wingnut")
    # collector and the two curled-up megaphones
    b.box(P(31.1, 3.9, 2.2), P(32.4, 5.2, 4.4), CHROME, sym=True, name="collector")
    bend(b, [P(31.8, 4.6, 3.0), P(33.6, 5.0, 2.9), P(34.4, 7.0, 2.9)], 1.1, CHROME, sym=True, name="pipe")
    for a, c, r in ((P(34.4, 6.8, 2.9), P(34.6, 9.6, 3.0), .78), (P(34.6, 9.4, 3.0), P(34.9, 12.0, 3.1), .98)):
        b.tube(a, c, r, CHROME, sides=8, sym=True, name="megaphone")
    b.tube(P(34.88, 11.8, 3.1), P(34.97, 12.6, 3.14), 1.2, CHROME, sides=8, cap=BORE, sym=True, name="megaphonelip")


# ---------------------------------------------------------------- cockpit

def _diamonds(c):
    u, w = c.P[:, 2], c.P[:, 0 if abs(c.n[1]) > .6 else 1]
    return np.where((((u + w) / 1.5) % 1 < .13) | (((u - w) / 1.5) % 1 < .13), .6, 1.04)


def seat(b, s):
    """Low bucket in a fibreglass shell around the driver's (s = 1) or the passenger's (s = -1) place."""
    h = s * DRIVER
    dia = M.SEAT.but(name="diamond", color=(52, 53, 58), pattern=_diamonds)
    vinyl = M.SEAT.but(name="vinyl", pattern=None, color=(50, 51, 56), edge=.12)
    pipe = painted("piping", "secondary", wear=0, dirt=.2)
    shell = painted("seatshell", wear=0, dirt=.3)
    b.box(P(8.8, FLOOR, h - 2.4), P(16.6, 10.4, h + 2.4), DARK, name="seatbase")
    b.beam(P(16.4, 11.3, h), P(8.2, 10.9, h), 6.6, 1.6, shell, name="seatpan")
    b.beam(P(16.0, 12.15, h), P(8.5, 11.9, h), 5.4, 1.3, dia, name="cushion")
    b.tube(P(8.3, 11.9, h - 2.7), P(8.3, 11.9, h + 2.7), .6, vinyl, sides=8, name="roll")
    b.beam(P(16.2, 11.6, h), P(17.0, 20.6, h), 5.2, 1.0, dia, up=(-1, 0, 0), name="back")
    b.beam(P(16.75, 11.0, h), P(17.45, 20.6, h), 6.6, .7, shell, up=(-1, 0, 0), name="backshell")
    b.beam(P(17.42, 20.4, h), P(17.55, 22.0, h), 4.9, .7, shell, up=(-1, 0, 0), name="backshell")
    b.beam(P(16.98, 20.4, h), P(17.1, 21.6, h), 4.0, .9, vinyl, up=(-1, 0, 0), name="backtop")
    for e in (-1, 1):
        b.beam(P(16.2, 12.3, h + e * 3.1), P(8.8, 12.0, h + e * 3.1), 1.0, 1.7, vinyl, roll=-e * 10, name="bolster")
        b.beam(P(16.1, 12.6, h + e * 2.95), P(16.8, 20.0, h + e * 2.9), .9, 1.5, vinyl, up=(-1, 0, 0), name="backbolster")
        b.beam(P(16.2, 13.2, h + e * 3.1), P(8.8, 12.9, h + e * 3.1), .2, .2, pipe, name="pipe")
        b.beam(P(16.75, 20.4, h + e * 2.9), P(17.05, 21.9, h + e * 1.9), .8, 1.0, vinyl, up=(-1, 0, 0), name="backtop")


def _dial(cy, cz, r, ang):
    def f(c):
        y, z = c.P[:, 1] - cy, -(c.P[:, 2] - cz)                # z to the right as the driver sees it
        q, a = np.hypot(y, z) / r, np.degrees(np.arctan2(z, y))
        o = np.tile(np.array([24.0, 25, 28]), (len(q), 1))
        o[(q > .68) & (q < .9) & ((a / 30 + .2) % 1 < .4) & (np.abs(a) < 140)] = (236, 232, 214)
        k = math.radians(ang)
        d, t = np.abs(y * math.sin(k) - z * math.cos(k)), y * math.cos(k) + z * math.sin(k)
        o[(d < .11) & (t > -.1) & (t < r * .72)] = (240, 110, 40)
        return o
    return f


def cockpit(b, v):
    d = DRIVER
    # dash: body-coloured panel under a padded roll
    b.box(P(-2.0, 13.2, -9.6), P(.9, 15.6, 9.6), DARK, name="dashback")
    plate(b, P(1.5, 16.9, -10.5), P(1.0, 13.4, -10.5), P(1.5, 16.9, 10.5), .7, PLAIN.but(name="dashface", dirt=.2), out=(1, 0, 0), under=DARK, name="dash")
    b.tube(P(1.2, 17.2, -10.5), P(1.2, 17.2, 10.5), .62, M.SEAT.but(name="dashpad", pattern=None), sides=8, name="dashpad")
    b.box(P(1.0, 13.1, -10.5), P(1.45, 13.5, 10.5), CHROME, name="dashtrim")
    for cy, cz, r, a in ((15.35, d, 1.25, -40), (15.5, d + 2.5, .72, 30), (15.5, d - 2.5, .72, -70), (15.35, 0, .85, 10)):
        x = 1.12 + (cy - 13.4) / 3.5 * .5
        b.ring(P(x + .22, cy, cz), "x", r + .16, .24, .4, CHROME, sides=12 if r > 1 else 8, name="dialrim", skip=("west", "up"))
        cyl(b, P(x + .12, cy, cz), "x", r, .4, M.Mat(f"dial{cz}", (24, 25, 28), pattern=_dial(cy, 8 + cz, r, a), grain=0, mottle=0, edge=0, dirt=0, ao=.2, glow=40), hide=("west",), sides=12 if r > 1 else 8, name="dial", density=8)
    for h in (-1.7, 1.7, -2.6):
        b.box(P(1.3, 14.3, h - .2), P(1.9, 14.7, h + .2), CHROME, name="knob")
    b.box(P(1.28, 14.2, -8.6), P(1.6, 16.2, -3.8), PLAIN.but(name="glovebox", dirt=.2, edge=.3), name="glovebox")
    b.box(P(1.5, 15.6, -6.5), P(1.75, 15.85, -5.9), CHROME, name="glovelatch")
    # carpeted toe board
    plate(b, P(1.15, 4.0, -10.5), P(1.05, 10.6, -10.5), P(1.15, 4.0, 10.5), .3, CLOTH, out=(1, 0, 0), name="toeboard")
    plate(b, P(1.1, 10.5, -10.5), P(-1.0, 13.6, -10.5), P(1.1, 10.5, 10.5), .3, CLOTH, out=(1, 0, 0), name="toeboard")
    # passenger's grab bar where the hands rest
    hx, hy = HAND
    b.tube(P(hx - .1, hy, -d - 2.8), P(hx - .1, hy, -d + 2.8), .4, M.GRIP, sides=8, name="grabbar")
    for e in (-1, 1):
        b.tube(P(hx - .1, hy, -d + e * 2.8), P(1.3, hy + .2, -d + e * 2.5), .32, CHROME, sides=4, name="grabstem", ext=.15)
    # steering wheel: spins about its column (local z)
    q = v.group("SteeringWheel", P(hx - .35, hy + .05, d), rest=(-90, 66, 0))
    ax, c = q.R @ np.array([0, 0, 1.0]), q.pivot
    q.ring(c, ax, 2.75, .5, .5, M.GRIP.but(name="wheelrim", pattern=None, color=(34, 34, 38)), sides=12, name="rim")
    up, side = np.array([-ax[1], ax[0], 0]), np.array([0, 0, 1.0])

    def drilled(k):
        r = np.linalg.norm(k.P - c, axis=1)
        return np.where((np.abs((r / .62) % 1 - .5) < .24) & (np.abs(k.st[:, 1] - k.size[1] / 2) < .16) & (r > .9), .3, 1.0)
    for k in (-side, side, -up):
        q.beam(c + k * .5 - ax * .12, c + k * 2.38, .8, .2, CHROME.but(name="spoke", density=8, pattern=drilled), up=ax, name="spoke")
    q.cyl(c - ax * .05, ax, .85, .45, BLK, sides=12, name="boss")
    q.cyl(c + ax * .2, ax, .55, .2, pop("horn", dirt=0), sides=8, name="horn")
    b.tube(c - ax * .2, c - ax * 3.6, .42, CHROME, sides=8, name="column")
    # pedals
    for h, w in ((d - 2.3, 1.1), (d - .6, 1.1), (d + 1.6, .9)):
        b.beam(P(.6, 11.2, h), P(2.5, 6.6, h), .3, .3, M.DARKMETAL, name="pedalarm")
        b.beam(P(2.3, 7.4, h), P(3.0, 5.7, h), w, .3, M.ALU, up=(1, .6, 0), name="pedal")
    # tunnel: long bent shifter with a round knob, hand brake, gaiter
    b.cyl(P(5.0, 7.7, 0), "y", 1.0, .8, M.RUBBER, sides=8, name="gaiter")
    bend(b, [P(5.0, 7.8, 0), P(5.3, 11.2, 0), P(6.4, 13.4, .2)], .4, CHROME, name="shifter")
    b.cyl(P(6.6, 13.8, .2), (.4, 1, 0), .72, 1.1, pop("shiftknob", dirt=0), sides=8, name="knob")
    b.beam(P(12.6, 8.0, -.5), P(8.4, 9.8, -.5), .45, .55, CHROME, name="handbrake")
    b.beam(P(9.4, 9.4, -.5), P(7.6, 10.2, -.5), .6, .7, M.GRIP, name="handbrakegrip")


def flag(b):
    """Whip flag on the right rear corner, frozen in the wind."""
    h, x = -8.6, 30.6
    f, t = P(x, 14.0, h), P(x + 1.6, 39.2, h)
    b.cyl(f + [0, .6, 0], "y", .5, 1.4, CHROME, sides=8, name="whipfoot")
    b.tube(f + [0, 1.2, 0], f + [.1, 3.0, 0], .36, M.STEEL.but(name="whipspring", pattern=lambda c: np.where((c.P[:, 1] / .42) % 1 < .45, .4, 1.1)), sides=8, name="whipspring")
    m = f + (t - f) * .5 + [-.35, 0, 0]
    whip = M.WHITE.but(name="whip")
    b.beam(f + [0, .5, 0], m, .24, .24, whip, name="whip")
    b.beam(m, t, .2, .2, whip, name="whip")

    def cloth(c):
        u = c.P[:, 0] - t[0]
        return np.where(np.abs(c.P[:, 1] - _line(u, [0, 7], [36.9, 36.5])) < .42, 2, 0)
    fm = M.PAINT.but(name="flag", paint="dark", graphics=cloth, wear=0, edge=.04, dirt=0, density=6, reflect=None)
    X, Y0, Y1, Z = [0, 1.9, 3.8, 5.6, 7.0], [38.9, 38.5, 38.0, 37.3, 36.7], [34.9, 35.2, 35.5, 36.0, 36.4], [0, .5, .1, -.45, .1]
    V = [p for x_, a, c, z in zip(X, Y0, Y1, Z) for p in (P(t[0] + x_ - .1, a, h + z), P(t[0] + x_ - .1, c, h + z))]
    K.skin(b, V, K.grid(5, 2), fm, out=(0, 0, 1), th=.12, ew=.14, name="flag", crease=180)


def build():
    v = Vehicle("buggy")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(-14, 15.3, 0))
    brake = b.group("BrakeOn", P(32, 14, 0))
    chassis(b)
    bodywork(b)
    lights(b, on, brake)
    bumpers(b)
    screen(b)
    hoop(b)
    engine(b)
    seat(b, 1)
    seat(b, -1)
    cockpit(b, v)
    flag(b)
    front_corner(v)
    rear_corner(v)
    for r in [g for g in v.roots if g.name.endswith(("FL", "RL"))]:
        v.mirror(r, lambda n: n.replace("FL", "FR").replace("RL", "RR"))
    for s in ("FL", "FR"):
        v.susp("susp" + s.lower(), TRAVEL_F, pose_front(v, s))
    for s in ("RL", "RR"):
        v.susp("susp" + s.lower(), TRAVEL_R, pose_rear(v, s))
    steer_anim(v)
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(colors=COLORS, width=1024, density=5.0, dirt=0.35, dirt_height=11.0, isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR"))
