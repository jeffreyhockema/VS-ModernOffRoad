"""FALX electric golf cart: two seats, two bags. Axles at x = -5.6 and 20.8, wheel radius 4.2, travel 1.6 px."""
import math

import numpy as np

from vkit import mats as M
from vkit.skin import grid, planarize
from vkit.shape import Part, Vehicle, arm_angle, rot, v3

AF, AR, WR, HALF, TRAVEL = -5.6, 20.8, 4.2, 7.0, 1.6     # front / rear axle x, wheel radius, half track, travel
FLOOR = 4.6                                              # top of the floor mat
TILT = 40.0                                              # steering column: degrees from upright
WHEEL_C = (3.3, 15.9, 13.3)                              # steering wheel centre

# ---------------------------------------------------------------- materials
CREAM = (233, 224, 199)
TAN = (196, 150, 106)


def over(mask, color):
    """Pattern result: `color` where mask, the material's own colour elsewhere."""
    return np.where(np.asarray(mask)[:, None], np.array([color], float), np.full((1, 3), np.nan))


def _cushion(c):
    """Vinyl: soft swell towards the middle of the panel."""
    s, t = c.st[:, 0], c.st[:, 1]
    d = np.minimum(np.minimum(s, c.size[0] - s), np.minimum(t, c.size[1] - t))
    return 0.90 + 0.13 * M.smooth(d, 0, 1.4)


def _quilt(axis, period=1.45):
    """Diamond quilting: sewn diagonal lines with soft pads between them. axis: 0 = cushion (x, z), 1 = backrest (y, z)."""
    def f(c):
        u, w = c.P[:, 2] - 8, c.P[:, axis] * 1.0
        d = np.minimum(*(np.abs(((u + s * w) / period) % 1 - .5) * 2 for s in (1, -1)))
        d2 = 1 - np.maximum(*(np.abs(((u + s * w) / period) % 1 - .5) * 2 for s in (1, -1)))
        return 0.78 + 0.26 * M.smooth(d2, 0.02, 0.32) + 0.04 * d
    return f


VINYL = M.Mat("vinyl", CREAM, pattern=_cushion, grain=0.02, mottle=0.03, edge=0.08, dirt=0.3, reflect="mild")
VINYL_TAN = M.Mat("vinyltan", TAN, density=6, pattern=_quilt(0), grain=0.03, mottle=0.05, edge=0.06, dirt=0.3)
VINYL_TAN_BACK = VINYL_TAN.but(name="vinyltanb", pattern=_quilt(1))
VINYL_TAN_PLAIN = M.Mat("vinyltan2", TAN, pattern=_cushion, grain=0.03, mottle=0.05, edge=0.10, dirt=0.3)
PIPING = M.Mat("piping", (92, 58, 36), grain=0.03, edge=0.12)
ROOF = M.Mat("roof", (240, 235, 218), grain=0.012, mottle=0.02, edge=0.05, ao=0.6, dirt=0.4, reflect="mild")
ROOF_EDGE = ROOF.but(name="roofedge", edge=0.06, color=(214, 206, 184))
LINER = M.Mat("liner", (196, 190, 174), pattern=lambda c: np.where(((c.P[:, 0] * 1.6) % 1 < .16) | ((c.P[:, 2] * 1.6) % 1 < .16), .93, 1.0), grain=0.02)
MAT_RIB = M.RUBBER.but(name="matrib", color=(52, 52, 56), dirt=0.5, pattern=lambda c: np.where((c.P[:, 2] / 0.5) % 1 < 0.5, 0.74, 1.16))
WHEEL_WHITE = M.Mat("wheelwhite", (236, 234, 226), grain=0.02, mottle=0.02, edge=0.10, dirt=0.5, reflect="mild")
WOOD = M.Mat("wood", (134, 78, 40), grain=0.04, edge=0.10, reflect="mild",
             pattern=lambda c: 0.80 + 0.42 * M.fbm(c.P * [1, 3.2, 0.7], 1.5, 31) + 0.07 * np.sin(c.P[:, 1] * 9 + 5 * M.vnoise(c.P, 2.0, 8)))
DASH = M.PLASTIC_BLACK.but(name="dash", color=(54, 55, 60), dirt=0.1)
SATIN = M.Mat("satin", (48, 49, 54), grain=0.02, edge=0.22, dirt=0.3, reflect="mild")
WICKER = M.Mat("basket", (44, 45, 49), grain=0.02, edge=0.0, alpha=M.grid(0.62, 0.36), density=6)
TEAL = (64, 214, 196)
GEAR = M.Mat("gear", (112, 150, 136), grain=0.06, edge=0.2, reflect="medium")
GEAR_GLOW = M.Mat("gearglow", TEAL, grain=0.03, edge=0.0, ao=0.0, dirt=0.0, glow=150)
LEATHER = M.Mat("leather", (122, 70, 38), pattern=lambda c: 0.84 + 0.32 * M.fbm(c.P, 1.6, 12), grain=0.05, edge=0.04, dirt=0.2)
LEATHER_D = LEATHER.but(name="leatherd", edge=0.14, color=(74, 42, 26))
CANVAS = M.Mat("canvas", (238, 234, 220), grain=0.05, edge=0.08, dirt=0.2)
WEB = M.Mat("web", (36, 37, 41), grain=0.12, edge=0.1)
BALL = M.Mat("ball", (246, 246, 242), pattern=lambda c: np.where(c.rnd > .7, .88, 1.0), grain=0.02, edge=0.0)
RED = (206, 62, 40)
REDPART = M.Mat("redpart", RED, grain=0.03, edge=0.12)
CABLE = M.Mat("cable", (226, 118, 28), grain=0.03, edge=0.1)


IVORY = (238, 229, 204)                                 # trim colour of every variant: on the hood and under the belt line


def hood_s(c):
    """Distance along the hood from the dash towards the nose."""
    C_ = np.array(NOSE_C)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C_, axis=0).T))])
    return np.interp(-(c.P[:, 0] + c.P[:, 1]), -C_.sum(1), s)


def gloss(c):
    return 0.93 + 0.11 * M.smooth(c.P[:, 1], 5, 14.5)


def hood_paint(c):
    """Ivory stripe down the middle of the hood, and the shut lines of hood and cowl."""
    s, l = hood_s(c), np.abs(c.P[:, 2] - 8)
    seam = (np.abs(c.P[:, 0] + 1.72) < .13) | ((np.abs(s - 14.2) < .09) & (l < 3.2)) | ((np.abs(l - 3.1) < .09) & (s > 2.42) & (s < 14.2))
    return gloss(c) * np.where(seam, .55, 1.0) * np.where(np.abs(l - 2.08) < .09, .86, 1.0), over((l < 1.9) & (s > 2.6) & (s < 14.05), IVORY)


def side_graphics(c):
    """Race number roundel on the rear quarter."""
    y, x = c.P[:, 1], c.P[:, 0]
    out = np.zeros(len(x), int)
    if abs(c.n[2]) > 0.6:
        r = np.hypot(x - 13.35, y - 8.0)
        out[r < 2.05] = 2
        out[r < 1.86] = 5
        out[M.lettering("42", (13.35, 8.0), 0.40)(c)] = 6
    return out


SKIN = M.PAINT.but(name="paintskin", pattern=gloss, edge=0.0, wear=0.0, ao=0.2, dirt=2.4)      # body panels: no highlights along the seams
HOOD = SKIN.but(name="painthood", pattern=hood_paint, density=6)
SIDE = SKIN.but(name="paintside", ao=0.8, graphics=side_graphics, asym=True, density=5)
FLARE = M.PAINT.but(name="flare", ao=0.5, edge=0.05, wear=0.0, dirt=2.4)
FLARE_LOW = FLARE.but(name="flarelow", dirt=4.0)                                          # dust thrown up by the tyres
IVORY_TRIM = M.Mat("ivorytrim", IVORY, grain=0.015, mottle=0.02, edge=0.04, reflect="mild")
PIN = M.PAINT2.but(name="pin", wear=0)


TINT = (98, 138, 142)


def pane(y0, y1, band):
    """Windshield pane between heights y0 and y1, in world space so that both faces agree: thin reflections across two opposite
    corners, anchored on the frame, and (band) a sun tint along the top with a thin line below it. The rest is clear.
    Returns alpha, pattern."""
    def tint(c):
        return (y1 - c.P[:, 1]) if band else np.full(len(c.P), 99.0)

    def alpha(c):
        z, y = c.P[:, 2], c.P[:, 1]
        a = z - .2 + (y1 - y)                                                # distance from the upper corner, passenger's side
        e = 15.8 - z + (y - y0)                                             # and from the lower corner, driver's side
        g = (np.abs(a - 3.6) < .25) | (np.abs(a - 4.5) < .125) | (np.abs(e - 2.2) < .125)
        t = tint(c)
        return g | (t < 1.3) | (np.abs(t - 1.62) < .09)
    return alpha, lambda c: over(tint(c) < 1.8, TINT)


# ---------------------------------------------------------------- surface helpers
def patch(g, A, B, Cc, D, mat, t=0.5, inside=(0, 0, 0), ext=0.12, lift=0.0, name="skin", sym=True, **kw):
    """Flat panel t thick fitted to the quad A B C D (A-B along the body, A-D around it); `inside` is a point behind it."""
    A, B, Cc, D = v3(A), v3(B), v3(Cc), v3(D)
    u, w = (B - A + Cc - D) / 2, (D - A + Cc - B) / 2
    lu = np.linalg.norm(u)
    x = u / lu
    w = w - x * (w @ x)
    lw = np.linalg.norm(w)
    n = np.cross(w / lw, x)
    m = (A + B + Cc + D) / 4
    if n @ (m - v3(inside)) < 0:
        n = -n
    R = np.stack([x, n, np.cross(x, n)], 1)
    return g._add([Part(g._name(name), m + n * (lift - t / 2), (lu / 2 + ext, t / 2, lw / 2 + ext), R, mat, **kw)], sym)


def loft(g, secs, mat, inside, t=.5, ext=.1):
    """Panels over consecutive sections (equal numbers of points), both sides; `inside` is a point behind them. The points are
    moved a hair first so that the panels are flat and meet without steps."""
    n = len(secs[0])
    P = planarize([p for s in secs for p in s], grid(len(secs), n))
    for i in range(len(secs) - 1):
        for j in range(n - 1):
            patch(g, P[i * n + j], P[i * n + n + j], P[i * n + n + j + 1], P[i * n + j + 1], mat, t, inside, ext, skip=("north", "south", "east", "west"))


def strip(g, pts, w, mat, t=0.5, name="strip", z=8.0, ext=0.1, **kw):
    """Centre panel w wide following (x, y) points of its TOP surface."""
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        d = np.array([b[0] - a[0], b[1] - a[1]])
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        if n[1] < 0 or (abs(n[1]) < 1e-6 and n[0] > 0):
            n = -n
        o = -n * (t / 2 - 0.02 * (k % 2))
        g.beam((a[0] + o[0], a[1] + o[1], z), (b[0] + o[0], b[1] + o[1], z), w, t, mat, name=name, ext=ext, **kw)


def turned(g, n0, R, pivot):
    """Rotates the parts added to g since index n0 about a point (to lean a bag or a backrest as a whole)."""
    for p in g.parts[n0:]:
        p.c = v3(pivot) + R @ (p.c - v3(pivot))
        p.R = R @ p.R


# ---------------------------------------------------------------- body shell
def swept(curve, lat, drop, lscale, dscale):
    """Sections of a shell: a centre curve (x, y) swept with one cross section, whose drop is measured along the curve's
    normal. The panels then meet without twist, and the shell rounds off in plan where the curve turns down."""
    P = np.array(curve, float)
    out = []
    for i, p in enumerate(P):
        d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        n = n if n[1] > 0 else -n
        out.append([(p[0] - n[0] * q * dscale[i], p[1] - n[1] * q * dscale[i], 8 + lat[0] + (l - lat[0]) * lscale[i]) for l, q in zip(lat, drop)])
    return out


NOSE_C = [(0.7, 15.1), (-2.6, 14.7), (-5.8, 13.75), (-8.5, 12.2), (-10.6, 10.1), (-11.85, 7.45), (-12.1, 5.0)]
NOSE = swept(NOSE_C, (3.4, 6.6, 8.9, 9.65), (0, .42, 1.4, 2.6), (1, 1, 1, .97, .88, .78, .76), (1, 1, .9, .7, .5, .45, .45))
TAIL_C = [(9.4, 12.2), (14.0, 12.75), (18.8, 12.95), (22.6, 12.75), (25.4, 12.05), (27.1, 11.15), (28.25, 9.8), (28.9, 8.0), (29.1, 5.6)]
TAIL = swept(TAIL_C, (5.5, 8.8, 9.65), (0, .38, 1.35), (1, 1, 1, 1, .95, .88, .8, .75, .73), (1, 1, 1, 1, .95, .85, .7, .6, .6))
ARCH_A, ARCH_B = 5.1, 6.0


def arch_y(cx, x):
    u = 1 - ((x - cx) / ARCH_A) ** 2
    return 4.2 + ARCH_B * math.sqrt(u) if u > 0 else 0.0


def side_skin(b, stations, cx, xs, y_low):
    """The vertical body side between the belt line and the wheel arch, cut into columns."""
    belt_ = sorted((s[-1][0], s[-1][1], s[-1][2] - 8) for s in stations)
    bx = [q[0] for q in belt_]
    for x0, x1 in zip(xs[:-1], xs[1:]):
        y0, y1 = (float(np.interp(x, bx, [q[1] for q in belt_])) for x in (x0, x1))
        l0, l1 = (float(np.interp(x, bx, [q[2] for q in belt_])) for x in (x0, x1))
        lo, top = max(y_low, arch_y(cx, x0), arch_y(cx, x1)), min(y0, y1) + 0.2
        b.beam((x0, (lo + top) / 2, 8 + l0 - 0.25), (x1, (lo + top) / 2, 8 + l1 - 0.25), 0.5, top - lo, SIDE, name="side", sym=True, ext=0.12)


def around(cx, n=14):
    """Column edges over a wheel arch: evenly spaced in angle, so that the steps stay behind the lip."""
    return [cx - (ARCH_A + .02) * math.cos(math.pi * k / n) for k in range(n + 1)]


def arch(b, cx, stations, a0=3, a1=177, n=12):
    """Wheel arch: painted flare and the black liner behind it."""
    side = sorted((s[-1][0], s[-1][2] + .17) for s in stations)
    A = [math.radians(a) for a in np.linspace(a0, a1, n)]
    P, Q = ([(cx + (ARCH_A + d) * math.cos(a), 4.2 + (ARCH_B + d) * math.sin(a)) for a in A] for d in (.42, .2))
    for p, q, p2, q2 in zip(P[:-1], P[1:], Q[:-1], Q[1:]):
        nrm = (q[1] - p[1], -(q[0] - p[0]), 0)
        z0, z1 = (float(np.interp(x[0], *zip(*side))) for x in (p, q))
        b.beam((*p, z0 - .42), (*q, z1 - .42), 1.0, 0.84, FLARE_LOW if p[1] + q[1] < 13 else FLARE, up=nrm, name="lip", sym=True, ext=0.12)
        b.beam((*p2, 8 + 6.3), (*q2, 8 + 6.3), 5.4, 0.3, M.PLASTIC_BLACK, up=nrm, name="liner", sym=True, ext=0.1, skip=("east", "west"))


def belt(b, st):
    """Crease along the body side with the pinstripe on it."""
    for s0, s1 in zip(st[:-1], st[1:]):
        p, q = ((s[-1][0], s[-1][1] - .06, s[-1][2] - .1) for s in (s0, s1))
        b.beam(p, q, 0.5, 0.42, SKIN, name="belt", sym=True, ext=0.06)
        b.beam((p[0], p[1], p[2] + .16), (q[0], q[1], q[2] + .16), 0.28, 0.17, PIN, name="pin", sym=True, ext=0.03)
        b.beam((p[0], p[1] - .56, p[2] + .06), (q[0], q[1] - .56, q[2] + .06), 0.34, 0.62, IVORY_TRIM, name="band", sym=True, ext=0.03)


def shell(b):
    # ---- nose: centre hood, shoulders, fenders
    strip(b, NOSE_C, 2 * 3.4 + 0.2, HOOD, name="hood")
    loft(b, NOSE, HOOD.but(density=5), (-4.0, 6.0, 8.0))
    C_ = [v3(s[0]) for s in NOSE[:5]]
    C_[0] = C_[0] + (C_[1] - C_[0]) * .7                                           # the creases start in front of the cowl vent
    for p, q in zip(C_[:-1], C_[1:]):
        b.beam(p + (0, .06, 0), q + (0, .06, 0), 0.42, 0.20, FLARE, name="crease", sym=True, ext=0.06)
        b.beam(p + (0, .12, 0), q + (0, .12, 0), 0.17, 0.17, PIN, name="creasepin", sym=True, ext=0.02)
    belt(b, NOSE[:6])
    for x0, x1, y in ((-1.8, 0.5, 14.2), (-4.2, -1.8, 13.8), (-6.4, -4.2, 13.0), (-8.6, -6.4, 11.6), (-10.2, -8.6, 10.0)):
        b.box((x0, 7.15, 11.35), (x1, y, 11.55), M.PLASTIC_BLACK, name="wheelwell", sym=True)
    side_skin(b, NOSE, AF, [0.65, *around(AF)[:0:-1]], 5.2)
    arch(b, AF, NOSE, a1=168)
    # ---- rear shell
    loft(b, TAIL, SKIN, (18.0, 6.0, 8.0))
    belt(b, TAIL[:8])
    side_skin(b, TAIL, 99, [9.4, 11.0, 12.6, 14.1, 15.6], 5.0)
    side_skin(b, TAIL, AR, around(AR), 5.2)
    side_skin(b, TAIL, 99, [25.75, 26.3, 26.8, 27.25, 27.65, 28.05, 28.5], 5.0)
    arch(b, AR, TAIL)
    b.box((9.15, 4.9, 16.6), (9.55, 11.0, 17.7), M.PAINT, name="jamb", sym=True)      # closes the shell towards the footwell


def round_lamp(cy, cz, ring=0.22):
    """Reflector rings and ribs of a round lamp."""
    def f(c):
        l = np.abs(c.P[:, 2] - 8)
        r = np.hypot(c.P[:, 1] - cy, l - (cz - 8)) / 1.36
        return 1.08 - 0.34 * M.smooth(r, 0.2, 1.1) - ring * ((r * 3.2) % 1 < 0.3) - ring * 0.6 * ((l * 1.7) % 1 < 0.22)
    return f


def face(b, on):
    """Nose: round lamps in chrome bezels, badge, lower air slot, bumper."""
    c = v3((-11.3, 8.75, 8 + 5.35))
    b.cyl(c + (0.55, 0, 0), "x", 1.72, 2.2, SKIN, sides=16, name="lampbucket", sym=True)
    b.ring(c + (-0.62, 0, 0), "x", 1.66, 0.36, 0.5, M.CHROME, sides=16, name="bezel", sym=True)
    b.cyl(c + (-0.5, 0, 0), "x", 1.36, 0.3, M.LAMP.but(name="roundlamp", color=(246, 248, 242), ao=0, pattern=round_lamp(c[1], c[2], .15)), sides=16, name="lens", sym=True, density=6)
    on.cyl(c + (-0.6, 0, 0), "x", 1.34, 0.24, M.LAMP_ON.but(name="roundlampon", pattern=M.lit(round_lamp(c[1], c[2], 0.10))), sides=16, name="lenson", sym=True, density=6)
    # badge plate on the hood's front slope
    p0, p1 = v3((-9.15, 11.55, 8)), v3((-10.35, 10.25, 8))
    down = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = v3((down[1], -down[0], 0))
    b.beam(p0 + nrm * .02, p1 + nrm * .02, 5.0, 0.30, M.CHROME, up=nrm, name="badge", ext=0.16)
    txt = M.stamp(M.text_mask("FALX"), p0 + down * .28 + v3((0, 0, -0.25 * 7.5)), (0, 0, 1), down, .25)
    b.beam(p0 + nrm * .07, p1 + nrm * .07, 4.75, 0.36, M.Mat("badge", (26, 27, 31), grain=0.02, edge=0.0, density=8, pattern=lambda q: over(txt(q), (240, 238, 228))),
           up=nrm, name="badge")
    # cowl vent at the foot of the windshield
    q0, q1 = v3((-.42, 15.0, 8)), v3((-1.42, 14.87, 8))
    b.beam(q0, q1, 8.6, .3, M.PLASTIC_BLACK.but(name="cowlvent", density=6, dirt=.3, pattern=lambda c: np.where(
        (np.abs(c.P[:, 2] - 8) < 4.05) & (np.abs(c.P[:, 0] + .92) < .34) & (((c.P[:, 2] - 8) / .68) % 1 < .55), .3, 1.12)), name="cowlvent")
    b.beam(q1 + v3((-.04, .03, -4.35)), q1 + v3((-.04, .03, 4.35)), .16, .3, M.CHROME, name="cowltrim")
    # amber turn lamps beside the slot, side marker under the ivory band
    t_ = v3((-11.75, 6.4, 8 + 5.35))
    b.box(t_ + (-.3, -.46, -.86), t_ + (.2, .46, .86), M.CHROME, name="turnrim", sym=True)
    b.box(t_ + (-.38, -.32, -.72), t_ + (0, .32, .72), M.INDICATOR, name="turn", sym=True)
    b.box((-1.35, 9.35, 17.5), (.1, 9.95, 17.82), M.CHROME, name="markerrim", sym=True)
    b.box((-1.2, 9.5, 17.6), (-.05, 9.8, 17.88), M.INDICATOR, name="marker", sym=True)
    # little grin: air slot with two bars
    b.box((-12.2, 5.75, 4.3), (-11.7, 7.0, 11.7), M.PLASTIC_BLACK, name="slot")
    for y in (6.08, 6.55):
        b.box((-12.32, y, 4.5), (-12.1, y + .16, 11.5), M.CHROME, name="slotbar")
    # bumper: black rubber with bright insert, wrapping round the corners
    P = [(-12.55, 4.45, 8 + 5.6), (-11.9, 4.45, 8 + 7.5), (-10.75, 4.45, 8 + 8.35)]
    b.beam((-12.6, 4.45, 8 - 5.7), (-12.6, 4.45, 8 + 5.7), 0.9, 1.35, M.PLASTIC_BLACK, name="bumper")
    b.beam((-13.02, 4.5, 8 - 5.4), (-13.02, 4.5, 8 + 5.4), 0.2, 0.3, M.CHROME, name="bumpertrim")
    for q, r in zip(P[:-1], P[1:]):
        b.beam(q, r, 0.9, 1.33, M.PLASTIC_BLACK, name="bumper", sym=True, ext=0.12)
    b.box((-11.9, 3.75, 3), (-9.6, 4.15, 13), M.PLASTIC_BLACK, name="tray")


def tail(b, on, brake):
    b.box((28.75, 5.5, 2.4), (29.2, 8.2, 13.6), SKIN, name="tailpanel")
    b.box((28.6, 8.05, 2.4), (29.3, 8.5, 13.6), FLARE, name="taillip")
    txt = M.stamp(M.text_mask("FALX 42"), (0, 7.45, 8 + 27 * .0825), (0, 0, -1), (0, -1, 0), .165)
    plate = M.Mat("plate", (240, 238, 226), grain=0.01, edge=0.1, density=2 / .165, pattern=lambda c: over(txt(c) & (c.n[0] > .5), (30, 40, 70)))
    b.box((29.15, 6.25, 5.5), (29.38, 7.75, 10.5), plate, name="plate")
    for s in (5.75, 10.25):
        b.box((29.3, 7.45, s - .09), (29.46, 7.63, s + .09), M.STEEL, name="bolt")
    # lamps: round, like the front
    c = v3((28.9, 7.2, 8 + 6.85))
    b.cyl(c, "x", 1.22, 1.0, M.CHROME, sides=16, name="tailbezel", sym=True)
    b.cyl(c + (.2, 0, 0), "x", 1.0, 0.9, M.TAIL, sides=12, name="taillens", sym=True, density=6)
    on.cyl(c + (.27, 0, 0), "x", 0.99, 0.9, M.TAIL_ON, sides=12, name="tailon", sym=True, density=6)
    brake.cyl(c + (.34, 0, 0), "x", 1.02, 0.9, M.BRAKE_ON, sides=12, name="brakeon", sym=True, density=6)
    # bumper and hitch
    b.beam((29.55, 4.75, 8 - 6.6), (29.55, 4.75, 8 + 6.6), 0.9, 1.3, M.PLASTIC_BLACK, name="rbumper")
    b.beam((29.97, 4.8, 8 - 6.2), (29.97, 4.8, 8 + 6.2), 0.2, 0.3, M.CHROME, name="rbumpertrim")
    b.beam((29.5, 4.75, 8 + 6.5), (28.3, 4.75, 8 + 8.1), 0.9, 1.28, M.PLASTIC_BLACK, name="rbumper", sym=True, ext=0.1)
    b.box((28.6, 3.5, 7.3), (30.2, 3.9, 8.7), M.DARKMETAL, name="hitch")
    b.cyl((29.9, 4.05, 8), "y", 0.3, 0.6, M.STEEL, sides=8, name="hitchpin")


# ---------------------------------------------------------------- floor, frame, well
def floor(b):
    # frame: two rails with kick-ups over the axles, cross members
    rail = [(-11.6, 4.6), (-9.6, 6.75), (-1.6, 6.75), (0.6, 3.6), (14.4, 3.6), (16.4, 6.6), (27.6, 6.6), (29.2, 4.9)]
    b.path([(x, y, 8 + 3.1) for x, y in rail], 0.7, M.FRAME, h=0.75, name="rail", sym=True)
    for x, y in ((-9.8, 6.75), (-1.6, 6.75), (4.0, 3.55), (9.0, 3.55), (14.0, 3.55), (26.8, 6.6)):
        b.box((x - .35, y - .32, 5), (x + .35, y + .32, 11), M.FRAME, name="cross")
    # floor pan and mat, toe board
    b.box((0.4, 3.85, -1.3), (10.4, 4.35, 17.3), M.DARKMETAL, name="pan")
    b.box((0.9, 4.2, -0.9), (10.2, FLOOR, 7.75), MAT_RIB, name="mat")
    b.box((0.9, 4.2, 8.25), (10.2, FLOOR, 16.9), MAT_RIB, name="mat")
    b.box((0.9, 4.2, 7.7), (10.2, FLOOR + .12, 8.3), M.ALU, name="matstrip")
    b.beam((2.7, 4.3, 8), (0.75, 7.9, 8), 18.2, 0.4, MAT_RIB, up=(1, .5, 0), name="toeboard")
    b.box((0.45, 4.0, -1.1), (0.85, 15.0, 17.1), DASH, name="firewall")
    # rockers: black sill, bright scuff strip, lettering
    sill = M.PLASTIC_BLACK.but(name="sill", asym=True, density=1 / .17, pattern=lambda c: over(M.lettering("FALX ELECTRIC", (4.6, 4.15), .17)(c), (206, 208, 210)))
    b.box((0.3, 3.2, 17.1), (9.6, 5.0, 17.6), sill, name="sill", sym=True)
    b.box((0.3, 4.85, 16.7), (9.6, 5.1, 17.72), M.ALU.but(name="scuff", wear=.16, wear_color=(104, 104, 106)), name="sillstrip", sym=True)
    b.box((9.5, 3.4, 17.0), (15.2, 5.1, 17.55), M.PLASTIC_BLACK, name="sillr", sym=True)
    for x in (1.0, 8.9):
        b.box((x - .12, 5.05, 17.1), (x + .12, 5.17, 17.34), M.DARKMETAL, name="bolt", sym=True)


def seat_base(b):
    """Kick panel with a mesh window on the batteries, gear selector; partitions."""
    x = 10.1
    b.box((x, 4.4, -1.2), (x + .4, 6.2, 17.2), DASH, name="kick")
    b.box((x, 10.4, -1.2), (x + .4, 11.0, 17.2), FLARE, name="kicktop")
    b.box((x, 10.9, -0.2), (x + .4, 12.6, 16.2), FLARE, name="kicktop")
    for z0, z1 in ((-1.2, 0.6), (6.1, 9.9), (15.4, 17.2)):
        b.box((x, 6.1, z0), (x + .4, 10.5, z1), DASH, name="kickpost")
    mesh = M.Mat("mesh", (60, 62, 68), grain=0.02, edge=0.0, alpha=M.grid(0.7, 0.42), density=6)
    for z0 in (0.6, 9.9):
        b.box((x + .12, 6.2, z0), (x + .2, 10.4, z0 + 5.5), mesh, name="mesh")
        for k in range(2):
            za = z0 + .15 + k * 2.65
            b.box((x + .8, 5.4, za), (x + 4.4, 9.1, za + 2.5), M.Mat("battery", (66, 70, 78), pattern=M.louvres(1.2), grain=0.03, edge=0.2), name="battery")
            b.box((x + .9, 9.0, za + .1), (x + 4.3, 9.5, za + 2.4), REDPART, name="batterytop")
            b.box((x + 1.0, 9.45, za + .4), (x + 1.5, 9.9, za + .9), M.BRASS, name="terminal")
        b.beam((x + 1.25, 9.8, z0 + .8), (x + 1.25, 9.8, z0 + 4.2), .35, .2, CABLE, name="link")
    b.box((x + .5, 4.7, 0), (x + 5.2, 5.4, 16), M.DARKMETAL, name="batterytray")
    b.box((x + 5.4, 6.9, -0.4), (x + 5.8, 11.9, 16.4), M.PLASTIC_BLACK, name="partition")
    # forward / reverse selector between the legs
    txt = M.stamp(M.text_mask("F N R"), (0, 9.9, 8 - 9.5 * .15), (0, 0, 1), (0, -1, 0), .15)
    b.box((x - .14, 8.0, 6.55), (x + .1, 10.1, 9.45), M.Mat("fnr", (206, 206, 200), grain=0.01, edge=0.1, density=2 / .15, pattern=lambda c: over(txt(c) & (c.n[0] < -.5), (34, 34, 38))), name="fnr")
    b.box((x - .2, 8.35, 7.0), (x, 8.75, 9.0), M.BLACKMETAL, name="fnrslot")
    b.beam((x - .1, 8.55, 7.4), (x - 1.0, 8.7, 7.4), .25, .25, M.CHROME, name="fnrlever")
    b.box((x - 1.35, 8.4, 7.1), (x - .85, 9.0, 7.7), M.PLASTIC_BLACK, name="fnrknob")


def charge_port(b):
    """Driver's side: recess with a small temporal gear that tops the batteries up."""
    c = v3((10.55, 8.1, 17.62))
    b.cyl(c, "z", 0.92, 0.22, M.CHROME, sides=12, name="portring")
    b.cyl(c + (0, 0, .03), "z", 0.74, 0.22, M.BLACKMETAL, sides=12, name="port")
    b.radial(c + (0, 0, .12), "z", 6, lambda h: h.box(c + (-.11, .3, .06), c + (.11, .6, .24), GEAR_GLOW, name="tooth"))
    b.cyl(c + (0, 0, .14), "z", 0.40, 0.2, GEAR_GLOW, sides=12, name="gear")
    b.cyl(c + (0, 0, .17), "z", 0.16, 0.22, M.BLACKMETAL, sides=8, name="gearhole")
    b.box(c + (-.5, -1.35, -.1), c + (.5, -.95, .12), M.PLASTIC_BLACK, name="porthinge")


def well(b):
    b.box((19.0, 6.95, 2.6), (28.9, 7.3, 13.4), MAT_RIB, name="wellfloor")
    b.box((18.6, 7.1, 2.4), (19.0, 12.9, 13.6), M.PLASTIC_BLACK, name="wellfront")
    b.box((18.8, 7.0, 13.35), (28.8, 8.6, 13.75), M.PLASTIC_BLACK, name="wellside", sym=True)
    for x0, x1, y in ((18.8, 22.6, 12.4), (22.5, 25.4, 11.7), (25.3, 27.6, 10.3)):
        b.box((x0, 8.5, 13.36), (x1, y, 13.74), M.PLASTIC_BLACK, name="wellside", sym=True)


# ---------------------------------------------------------------- interior
def dash(b):
    b.box((0.8, 11.4, -0.9), (2.2, 14.6, 16.9), DASH, name="dash")
    b.box((0.75, 14.5, -1.0), (2.55, 15.15, 17.0), DASH, name="dashtop")
    b.tube((2.45, 14.8, -0.9), (2.45, 14.8, 16.9), 0.42, DASH, sides=8, name="dashroll")
    # wood fascia with gauge and key on the driver's side, open cubby on the other
    b.box((2.15, 11.9, 9.0), (2.36, 14.3, 16.5), WOOD, name="wood")
    b.box((2.15, 11.9, -0.5), (2.36, 14.3, 0.4), WOOD, name="wood")
    b.box((2.15, 11.9, 6.2), (2.36, 14.3, 7.0), WOOD, name="wood")
    b.box((2.18, 11.9, 0.35), (2.24, 14.3, 6.25), M.BLACKMETAL, name="cubbyback")
    b.box((2.2, 11.55, 0.2), (3.7, 11.85, 6.4), DASH, name="cubbyfloor")
    b.box((3.5, 11.8, 0.2), (3.75, 12.75, 6.4), DASH, name="cubbylip")
    for z in (0.2, 6.2):
        b.box((2.2, 11.8, z), (3.7, 12.7, z + .2), DASH, name="cubbyend")
    for z in (1.1, 1.95):                                                       # left in the cubby: two balls, a glove
        b.box((2.6, 11.9, z), (3.25, 12.55, z + .65), BALL, rot_=(10, 20, 8), name="ball")
    b.box((2.45, 11.95, 3.2), (3.35, 12.95, 5.3), CANVAS, rot_=(6, 0, 20), name="glove")
    # charge gauge
    cg = v3((2.36, 13.2, 10.4))

    def gauge(c):
        y, z = c.P[:, 1] - cg[1] + .25, c.P[:, 2] - cg[2]
        a, r = np.degrees(np.arctan2(y, -z)), np.hypot(y, z)
        out = np.full((len(y), 3), np.nan)
        dial = (r > .46) & (r < .66) & (y > 0)
        out[dial] = (92, 206, 96)
        out[dial & (a < 50)] = (226, 70, 44)
        out[(np.abs(y * math.cos(.9) - z * math.sin(.9)) < .06) & (y > 0) & (r < .6)] = (250, 244, 230)
        return out
    b.cyl(cg, "x", 0.98, 0.3, M.CHROME, sides=12, name="gaugering")
    b.cyl(cg + (.05, 0, 0), "x", 0.80, 0.3, M.Mat("gauge", (24, 25, 29), pattern=gauge, grain=0.0, edge=0.0, ao=.4, density=9), sides=12, name="gauge")
    # key switch with fob
    k = v3((2.4, 12.6, 15.6))
    b.cyl(k, "x", 0.42, 0.3, M.CHROME, sides=8, name="keyswitch")
    b.box(k + (.1, -.1, -.28), k + (.75, .1, .28), M.BRASS, name="key")
    b.beam(k + (.6, 0, 0), k + (.62, -.95, .1), .07, .07, M.STEEL, name="fobring")
    b.box(k + (.52, -1.6, -.2), k + (.72, -.85, .35), REDPART, name="fob")
    b.box((2.3, 13.5, 15.1), (2.6, 13.95, 16.1), M.PLASTIC_BLACK, name="switch")
    # cup holders on the centre shelf
    b.box((2.2, 12.1, 6.1), (4.5, 12.5, 9.1), DASH, name="shelf")
    for z in (6.85, 8.35):
        b.ring((3.65, 13.2, z), "y", 0.86, 0.2, 0.45, M.ALU, sides=8, name="cupring")
        b.box((2.2, 13.05, z - .2), (2.95, 13.35, z + .2), DASH, name="cuparm")
    cup = M.Mat("cup", (240, 238, 230), grain=0.01, edge=0.08, pattern=lambda c: over((c.P[:, 1] > 13.75) & (c.P[:, 1] < 14.35), (196, 52, 40)))
    b.cyl((3.65, 13.6, 6.85), "y", 0.60, 2.2, cup, sides=8, name="cup")
    b.cyl((3.65, 14.75, 6.85), "y", 0.68, 0.2, M.WHITE, sides=8, name="cuplid")
    b.beam((3.65, 14.7, 6.85), (3.95, 16.1, 6.8), .16, .16, REDPART, name="straw")
    b.cyl((3.65, 13.1, 8.35), "y", 0.52, 1.3, M.Mat("can", (70, 128, 96), grain=.02, edge=.1, reflect="medium"), sides=8, name="can")
    # passenger grab bar
    b.path([(2.4, 14.75, 0.9), (3.4, 15.0, 1.2), (3.4, 15.0, 5.0), (2.4, 14.75, 5.3)], 0.36, M.CHROME, name="grab")
    # pedals on the toe board: wide brake with the park latch, accelerator
    pad = M.RUBBER.but(name="pad", pattern=lambda c: np.where((c.P[:, 1] * 2.6) % 1 < .4, .7, 1.25))
    for z, w, h in ((13.6, 2.0, 1.3), (10.6, 1.25, 1.9)):
        b.beam((1.7, 7.4, z), (2.75, 6.5, z), .3, .3, M.STEEL, name="pedalarm")
        o = len(b.parts)
        b.box((2.75, 6.5 - h / 2, z - w / 2), (3.0, 6.5 + h / 2, z + w / 2), M.ALU, name="pedal")
        b.box((2.95, 6.5 - h / 2 + .12, z - w / 2 + .12), (3.12, 6.5 + h / 2 - .12, z + w / 2 - .12), pad, name="pedalpad")
        turned(b, o, rot(0, 0, 28), (2.9, 6.5, z))
    b.box((2.5, 7.15, 12.75), (3.0, 7.7, 14.45), REDPART, rot_=(0, 0, 28), name="parklatch")


def steering(b):
    """Column on the body; the wheel is its own joint inside a tilted one, so that it turns about the column."""
    c = v3(WHEEL_C)
    a = v3((math.sin(math.radians(TILT)), math.cos(math.radians(TILT)), 0))
    b.tube(c - a * 1.0, c - a * 7.2, 0.42, M.BLACKMETAL, sides=8, name="column")
    b.tube(c - a * 1.3, c - a * 3.0, 0.72, DASH, sides=8, name="shroud")
    b.tube(c - a * 2.0 + v3((0, 0, .4)), c - a * 1.8 + v3((0, .25, 2.0)), 0.14, M.CHROME, sides=4, name="stalk")
    base = b.group("SteerColumn", c, (0, 0, -TILT))
    w = base.group("SteerWheel", c)
    R = w.R = base.R
    w.ring(c, a, 2.75, 0.5, 0.48, M.PLASTIC_BLACK.but(name="rim", color=(44, 44, 48), dirt=0), sides=16, name="rim")
    for ang in (90, 210, 330):
        d = R @ v3((math.cos(math.radians(ang)), 0, math.sin(math.radians(ang))))
        w.beam(c - a * .1, c + d * 2.4, 0.55, 0.22, M.ALU, up=a, name="spoke")
    w.cyl(c, a, 0.85, 0.42, DASH, sides=12, name="hub")

    # scorecard clip on the hub: board, card, pencil
    def local(lo, hi, mat, nm):
        lo, hi = v3(lo), v3(hi)
        w._add([Part(w._name(nm), c + R @ ((lo + hi) / 2), (hi - lo) / 2, R, mat)], False)
    card = M.Mat("card", (248, 246, 236), grain=0.01, edge=0.0, density=9, pattern=lambda q: np.where(
        ((((q.P - c) @ R[:, 0]) * 3.1) % 1 < .25) | ((((q.P - c) @ R[:, 2]) * 1.9) % 1 < .16), .62, 1.0))
    local((-1.05, .20, -1.0), (1.15, .34, 1.0), M.PLASTIC_BLACK, "clip")
    local((-.85, .30, -.85), (1.0, .40, .85), card, "card")
    local((-1.1, .30, -.7), (-.75, .55, .7), M.CHROME, "clipbar")
    local((-.6, .38, .90), (1.0, .54, 1.06), M.Mat("pencil", (236, 190, 50), grain=.02, edge=.05), "pencil")


def seats(b):
    """One wide bench: cream vinyl, tan pleated inserts, brown piping, hip rests."""
    y = 13.45
    b.box((9.7, 12.3, 0.7), (17.6, 13.0, 15.3), M.PLASTIC_BLACK, name="seatpan")
    b.box((10.0, 12.6, -0.5), (17.5, y, 16.5), VINYL, name="cushion")
    b.box((9.55, 12.55, -0.4), (10.35, y - .22, 16.4), VINYL, name="cushfront")
    b.box((9.75, 12.75, -0.45), (10.65, 13.65, 16.45), VINYL, rot_=(0, 0, 38), name="cushroll")
    for s in (1, -1):
        zc = 8 + s * 4.15
        b.box((10.7, 13.2, zc - 2.9), (17.1, y + .34, zc + 2.9), VINYL_TAN, name="insert")
        for zz in (zc - 2.95, zc + 2.95):
            b.box((10.55, 13.3, zz - .13), (17.2, y + .40, zz + .13), PIPING, name="piping")
        for xx in (10.62, 17.15):
            b.box((xx - .13, 13.3, zc - 2.95), (xx + .13, y + .37, zc + 2.95), PIPING, name="piping")
    b.box((10.6, 13.2, 7.55), (17.3, y + .22, 8.45), VINYL, name="cushmid")
    b.box((10.6, 13.2, 15.2), (17.3, y + .52, 16.45), VINYL, rot_=(-5, 0, 0), name="bolster", sym=True)
    # backrest, leaning back 7 degrees, on two brackets
    o = len(b.parts)
    x = 17.5
    shellmat = M.Mat("backshell", (66, 67, 72), grain=.04, edge=.16, density=6, dirt=.2, pattern=lambda c: (
        np.where((np.abs(c.P[:, 2] - 8) > 3.2) & ((c.P[:, 2] / 1.1) % 1 < .16) & (np.abs(c.P[:, 1] - 18.2) < 2.8), .62, 1.0),
        over(M.stamp(M.text_mask("FALX"), (0, 19.6, 8 + 7.5 * .36), (0, 0, -1), (0, -1, 0), .36)(c) & (c.n[0] > .5), (216, 208, 186))))
    b.box((x + .25, 14.6, 0.2), (x + 1.4, 21.5, 15.8), VINYL, name="back")
    b.box((x + .30, 21.2, 0.6), (x + 1.3, 22.2, 15.4), VINYL, name="backtop")
    b.box((x + .45, 14.9, -0.35), (x + 1.25, 21.1, 16.35), VINYL, name="backside")
    b.box((x + 1.35, 14.9, 0.7), (x + 1.65, 21.7, 15.3), shellmat, name="backshell")
    for s in (1, -1):
        zc = 8 + s * 4.0
        b.box((x + .02, 15.5, zc - 2.75), (x + .5, 20.9, zc + 2.75), VINYL_TAN_BACK, name="binsert")
        for zz in (zc - 2.8, zc + 2.8):
            b.box((x - .03, 15.4, zz - .13), (x + .5, 21.0, zz + .13), PIPING, name="piping")
        for yy in (15.45, 20.95):
            b.box((x - .01, yy - .13, zc - 2.8), (x + .5, yy + .13, zc + 2.8), PIPING, name="piping")
    turned(b, o, rot(0, 0, -7), (x, 14.5, 8))
    b.path([(19.1, 12.6, 11.2), (19.35, 15.0, 11.2), (20.0, 20.5, 11.2)], .6, M.BLACKMETAL, name="backbracket", sym=True)
    # hip rests: chrome loop with a pad
    b.path([(11.6, 12.5, 16.95), (11.5, 15.6, 16.95), (12.2, 16.15, 16.95), (16.6, 16.15, 16.95), (17.2, 15.6, 16.95), (17.2, 12.7, 16.95)], .42, M.CHROME, name="hiploop", sym=True)
    b.box((12.2, 15.95, 16.55), (16.6, 16.65, 17.35), VINYL_TAN_PLAIN, name="hippad", sym=True)
    b.box((12.4, 16.5, 16.68), (16.4, 16.82, 17.22), VINYL_TAN_PLAIN, name="hippadtop", sym=True)


# ---------------------------------------------------------------- canopy
def canopy(b):
    b.beam((0.1, 13.4, 16.75), (1.9, 32.7, 16.75), .72, .72, SATIN, name="strutf", sym=True)
    b.beam((19.9, 12.2, 16.75), (20.6, 32.7, 16.75), .72, .72, SATIN, name="strutr", sym=True)
    b.box((-.5, 13.1, 16.3), (.9, 14.0, 17.25), SATIN, name="strutfoot", sym=True)
    b.box((19.2, 12.5, 16.3), (20.7, 13.2, 17.25), SATIN, name="strutfoot", sym=True)
    for x0, y0, x1, y1 in ((1.75, 31.2, 3.6, 32.5), (20.45, 31.2, 18.6, 32.5)):
        b.beam((x0, y0, 16.75), (x1, y1, 16.75), .42, .42, SATIN, name="gusset", sym=True)
    b.beam((20.6, 32.2, 0), (20.6, 32.2, 16), .5, .5, SATIN, name="roofbar")
    b.beam((1.9, 32.3, 0), (1.9, 32.3, 16), .5, .4, SATIN, name="roofbar")
    # windshield: two framed panes, the upper one folds down over the lower
    foot, d = v3((-.05, 15.2, 8)), v3((1.97, 16.8, 0))
    for t0, t1 in ((0.0, 0.485), (0.505, 0.985)):
        p, q = foot + d * t0, foot + d * t1
        al, pt = pane(p[1], q[1], t1 > .9)
        b.beam(p, q, 16.0, .1, M.GLASS.but(density=8, color=(178, 198, 206), alpha=al, pattern=pt), up=(-1, 0, 0), name="pane", skip=("north", "south", "east", "west"))
        for z in (-7.9, 7.9):
            b.beam(p + v3((0, 0, z)), q + v3((0, 0, z)), .36, .34, M.ALU, up=(-1, 0, 0), name="paneframe")
        for e in (p, q):
            b.beam(e + v3((0, 0, -7.95)), e + v3((0, 0, 7.95)), .36, .36, M.ALU, up=d, name="paneframe")
    h = foot + d * .495
    for z in (1.6, 14.4):
        b.box(h + v3((-.35, -.5, z - 8.6)), h + v3((.2, .5, z - 7.4)), M.BLACKMETAL, name="hinge")
    for t in (.06, .93):
        k = foot + d * t
        b.box(k + v3((-.1, -.3, 7.8)), k + v3((.5, .3, 8.75)), M.BLACKMETAL, name="clip", sym=True)
    # mirror under the roof
    b.beam((2.1, 32, 8), (2.9, 31.3, 8), .25, .25, M.BLACKMETAL, name="mirrorarm")
    b.box((2.7, 30.55, 5.2), (3.05, 31.65, 10.8), M.PLASTIC_BLACK, rot_=(0, 0, -8), name="mirror")
    b.box((3.0, 30.7, 5.4), (3.12, 31.5, 10.6), M.MIRROR, rot_=(0, 0, -8), name="mirrorglass")
    roof(b, 32.25)


def rib_shade(c):
    """Five pressed ribs along the roof: a soft shadow line round each, the top a touch brighter."""
    x, z = c.P[:, 0] - 9.7, c.P[:, 2] - 8
    k = np.clip(np.round(z / 2.3), -2, 2)
    d = np.hypot(np.maximum(np.abs(x) - 8.9, 0), z - k * 2.3) - .48
    return np.where(np.abs(d) < .13, .84, np.where(d < 0, 1.03, 1.0))


def octagon_slab(b, hx, hz, cut, y0, y1, mat, name):
    """Flat plate with cut corners: two crossed boxes and a square set at 45 degrees in each corner."""
    b.box((9.7 - hx, y0, 8 - hz + cut), (9.7 + hx, y1, 8 + hz - cut), mat, name=name)
    b.box((9.7 - hx + cut, y0 + .01, 8 - hz), (9.7 + hx - cut, y1 - .01, 8 + hz), mat, name=name)
    h = cut / math.sqrt(2)
    for sx in (-1, 1):
        c = v3((9.7 + sx * (hx - cut), (y0 + y1) / 2, 8 + hz - cut))
        b.box(c - (h, (y1 - y0) / 2 - .02, h), c + (h, (y1 - y0) / 2 - .02, h), mat, rot_=(0, 45, 0), name=name, sym=True)


def roof(b, y):
    """Moulded roof: plates stepping up to the ribbed crown, a bevel round the lowest, the drip edge below. y: the underside."""
    hx, hz, cut = 13.3, 9.9, 2.4
    octagon_slab(b, hx - .3, hz - .3, cut - .15, y, y + .3, LINER, "liner")
    octagon_slab(b, hx - .62, hz - .62, cut - .35, y + .2, y + .98, ROOF, "roof")
    octagon_slab(b, hx - 1.7, hz - 1.6, cut - .7, y + .9, y + 1.27, ROOF, "roof")
    octagon_slab(b, hx - 3.0, hz - 2.7, cut - 1.1, y + 1.2, y + 1.5, ROOF.but(pattern=rib_shade, density=5), "roof")

    def ring(d, h, w, t, mat, name, tilt=0.0):
        a, c, k = hx - d, hz - d, cut - d * (2 - math.sqrt(2))
        O = [(a, c - k), (a - k, c), (k - a, c), (-a, c - k), (-a, k - c), (k - a, -c), (a - k, -c), (a, k - c)]
        for i in range(8):
            p, q = O[i], O[(i + 1) % 8]
            e = v3((q[0] - p[0], 0, q[1] - p[1]))
            out = v3((-e[2], 0, e[0])) / np.linalg.norm(e)
            out = out if out @ (p[0] + q[0], 0, p[1] + q[1]) > 0 else -out
            up = v3((0, 1, 0)) + out * tilt
            b.beam((9.7 + p[0], h + .008 * (i % 2), 8 + p[1]), (9.7 + q[0], h + .008 * (i % 2), 8 + q[1]), w, t, mat, up=up, name=name, ext=.08)
    ring(.25, y + .3, .5, .6, ROOF_EDGE, "dripedge")
    ring(.62, y + .78, .52, .3, ROOF, "roofbevel", tilt=1.0)
    b.path([(9.4, y + .1, 16.9), (9.6, y - .85, 16.95), (13.6, y - .85, 16.95), (13.8, y + .1, 16.9)], .38, M.CHROME, name="handle", sym=True)


# ---------------------------------------------------------------- luggage
def golf_bag(g, base, r, h, body, panel, trim, collar, heads, lean, text=None):
    """Golf bag standing at base; local design upright, then leaned. heads: list of (dx, dz, height, kind)."""
    x, y, z = base
    o = len(g.parts)
    g.cyl((x, y + .45, z), "y", r * 1.04, .9, trim, sides=12, name="bagfoot", caps=False)
    g.cyl((x, y + h / 2, z), "y", r, h - .6, body, sides=12, name="bag", caps=False)
    g.cyl((x, y + h * .36, z), "y", r * 1.03, .4, trim, sides=12, name="bagband")
    g.cyl((x, y + h * .86, z), "y", r * 1.03, .35, trim, sides=12, name="bagband")
    g.ring((x, y + h + .1, z), "y", r * 1.13, .45, 1.1, collar, sides=12, name="bagcollar")
    g.cyl((x, y + h - .2, z), "y", r * .9, .6, M.Mat("bagin", (26, 26, 30), grain=.05, edge=0), sides=8, name="baginner")
    # pockets on the back (towards +x)
    g.box((x + r * .55, y + 1.3, z - r * .72), (x + r * 1.42, y + 4.6, z + r * .72), panel, name="pocket")
    g.box((x + r * .6, y + 4.5, z - r * .74), (x + r * 1.46, y + 4.95, z + r * .74), trim, name="flap")
    g.box((x + r * .6, y + 5.5, z - r * .62), (x + r * 1.3, y + h * .80, z + r * .62), body, name="pocket2")
    g.box((x + r * 1.28, y + 5.9, z - .09), (x + r * 1.36, y + h * .77, z + .09), M.BRASS, name="zip")
    g.box((x + r * 1.42, y + 3.9, z - .3), (x + r * 1.52, y + 4.3, z + .3), M.BRASS, name="buckle")
    g.path([(x - .2, y + h * .9, z + r * .95), (x + .3, y + h * .72, z + r * 1.5), (x + .3, y + h * .45, z + r * 1.45), (x, y + h * .3, z + r * .95)], .6, trim, h=.22, name="strap")
    if text:
        t, bg, fg = text
        o0 = v3((x, y, z))
        st = M.stamp(M.text_mask(t), o0 + lean @ v3((0, 3.2, (4 * len(t) - 1) * .5 * .145)), lean @ v3((0, 0, -1)), lean @ v3((0, -1, 0)), .145)
        g.box((x + r * 1.40, y + 1.7, z - r * .6), (x + r * 1.47, y + 3.6, z + r * .6), M.Mat("bagtext", bg, grain=.02, edge=0, density=2 / .145, pattern=lambda c: over(st(c), fg)), name="bagtext")
    for k, (dx, dz, hh, kind) in enumerate(heads):
        p, q = v3((x + dx * .55, y + h - .3, z + dz * .55)), v3((x + dx, y + h + hh, z + dz))
        g.beam(p, q, .17, .17, M.STEEL, name="clubshaft", skip=("east", "west"))
        if kind == "iron":
            g.box(q + (-.45, -.35, -.13), q + (.75, .55, .13), M.CHROME, rot_=(0, 35 if k % 2 else -35, 22), name="iron")
        elif kind == "putter":
            g.box(q + (-.3, -.2, -.8), q + (.2, .25, .8), M.BRASS, name="putter")
        else:
            c1, c2 = kind
            knit = M.Mat("knit", c1, grain=.05, edge=.06, pattern=lambda c, yy=q[1], c2=c2: over(np.abs((c.P[:, 1] - yy) % 1 - .5) < .22, c2))
            g.cyl(q + (0, -.9, 0), "y", .48, 1.5, knit, sides=8, name="sock")
            g.box(q + (-.95, -.35, -.72), q + (.75, .95, .72), knit, name="cover")
            g.box(q + (-.75, .85, -.5), q + (.55, 1.2, .5), knit, name="covertop")
            g.box(q + (-.45, 1.1, -.35), q + (.25, 1.75, .35), M.Mat("pompom", c2, grain=.12, edge=0), rot_=(0, 30, 0), name="pompom")
    turned(g, o, lean, (x, y, z))


def argyle(c):
    u, w = c.P[:, 2], c.P[:, 0] + c.P[:, 1]
    a, d = (u + w) / 1.5 % 2 < 1, (u - w) / 1.5 % 2 < 1
    out = np.tile(np.array([[44., 62, 108]]), (len(u), 1))
    out[a & d] = (226, 214, 186)
    out[~a & ~d] = (166, 60, 52)
    return out


def luggage(b):
    white, navy, teal, cream = (240, 238, 230), (38, 52, 92), (58, 148, 138), (238, 226, 196)
    golf_bag(b, (25.5, 7.3, 8 + 2.65), 1.95, 11.4, M.PAINT.but(name="bagpaint", wear=0, edge=.03, reflect=None, grain=.04), CANVAS, WEB, CANVAS,
             [(-.9, .8, 5.2, (navy, white)), (.7, 1.0, 4.3, ((190, 46, 40), white)), (-.5, -.9, 3.0, "iron"), (.35, -.35, 3.5, "iron"), (1.1, -.7, 2.5, "iron")],
             rot(2, 0, 6), ("FALX", (240, 238, 226), (30, 40, 70)))
    golf_bag(b, (25.5, 7.3, 8 - 2.65), 1.9, 10.8, LEATHER, LEATHER_D, LEATHER_D, M.Mat("collar", cream, grain=.06, edge=.1),
             [(-.8, -.9, 5.6, (teal, cream)), (.8, -.7, 4.4, ((226, 140, 44), (40, 36, 36))), (-.3, .8, 3.3, "iron"), (.6, .3, 2.8, "putter"), (1.1, .9, 3.6, "iron")],
             rot(-2, 0, 6))
    # rack: bar between the struts, pads and straps round the bags
    b.beam((20.5, 17.0, 0), (20.5, 17.0, 16), .5, .5, SATIN, name="rackbar")
    b.path([(20.5, 17.0, 14.0), (22.3, 17.0, 13.6), (22.3, 17.0, 2.4), (20.5, 17.0, 2.0)], .42, SATIN, name="rack")
    for zc in (8 + 2.95, 8 - 2.95):
        b.box((22.1, 16.5, zc - 1.2), (22.75, 17.5, zc + 1.2), M.RUBBER, name="rackpad")
        c = v3((24.55, 16.2, zc))
        o = len(b.parts)
        b.ring(c, "y", 2.22, .2, .6, WEB, sides=12, name="bagstrap")
        b.box(c + (2.0, -.4, -.45), c + (2.4, .4, .45), M.CHROME, name="strapbuckle")
        turned(b, o, rot(0, 0, 6), c)
        b.beam((22.3, 16.2, zc), (21.0, 16.9, zc), .6, .14, WEB, name="straptail")
    # sweater basket behind the seat
    x0, x1, y0, y1, z0, z1 = 20.1, 22.6, 12.9, 15.4, 2.0, 14.0
    b.box((x0, y0, z0), (x1, y0 + .08, z1), WICKER, name="basket", skip=("north", "south", "east", "west"))
    for x in (x0, x1):
        b.box((x - .04, y0, z0), (x + .04, y1, z1), WICKER, name="basket", skip=("north", "south", "up", "down"))
        b.beam((x, y1, z0 - .1), (x, y1, z1 + .1), .26, .26, M.CHROME, name="basketrim")
    for z in (z0, z1):
        b.box((x0, y0, z - .04), (x1, y1, z + .04), WICKER, name="basket", skip=("east", "west", "up", "down"))
        b.beam((x0, y1, z), (x1, y1, z), .26, .26, M.CHROME, name="basketrim")
    knit = M.Mat("argyle", (60, 70, 110), pattern=argyle, grain=.06, edge=.05)
    b.box((20.3, 13.0, 3.0), (22.4, 15.0, 7.6), knit, rot_=(0, 2, 0), name="sweater")
    b.box((20.25, 14.8, 3.4), (22.3, 15.7, 7.2), knit, rot_=(2, -4, 0), name="sweater")
    b.beam((21.2, 15.6, 5.6), (22.95, 14.6, 6.1), 1.3, .5, knit, name="sleeve")
    b.box((20.35, 13.0, 9.0), (22.3, 14.7, 13.0), M.Mat("towel", (226, 230, 232), grain=.08, edge=.05, pattern=lambda c: over(np.abs(c.P[:, 2] - 12.2) < .25, (60, 128, 170))), name="towel")
    # sand bottles on the rear deck, one each side
    c = v3((22.7, 12.4, 8 + 7.35))
    b.cyl(c + (0, .5, 0), "y", .85, 1.0, M.BLACKMETAL, sides=8, name="sandholder", sym=True)
    b.cyl(c + (0, 1.6, 0), "y", .68, 2.6, M.Mat("sand", (86, 142, 84), grain=.04, edge=.1, pattern=lambda q: np.where(q.P[:, 1] > 14.4, 1.25, .95)), sides=8, name="sand", sym=True)
    b.cyl(c + (0, 3.15, 0), "y", .34, .7, M.WHITE, sides=8, name="sandcap", sym=True)


# ---------------------------------------------------------------- running gear
def slots(cx, cy):
    """Vent slots and the lip shadow of a steel disc wheel."""
    def f(q):
        x, y = q.P[:, 0] - cx, q.P[:, 1] - cy
        r, a = np.hypot(x, y), np.arctan2(y, x)
        return np.where((np.abs(r - 1.95) < .2) & ((a / (2 * math.pi) * 8) % 1 < .55), .22, np.where(np.abs(r - 2.3) < .06, .85, 1.0))
    return f


def cart_wheel(g, c, s=1):
    """Turf tyre with a white line, white steel disc, chrome cap with a gear. s = +1: the outside is towards +z."""
    cx, cy, cz = c
    n, r = 20, WR

    def grooves(q):
        z = q.P[:, 2] - cz
        return np.where((np.abs((z / .72) % 1 - .5) < .16), .55, 1.12) * np.where((np.abs(z) < .95) | ((q.st[:, 0] / q.size[0]) % .5 > .12), 1, .6)
    tread = M.TREAD.but(name="turf", color=(40, 40, 43), pattern=grooves, dirt=1.6, density=5)
    side = M.RUBBER.but(name="turfside", color=(38, 38, 41), dirt=.8)

    def wall(q):
        r_ = np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy)
        return np.where(np.abs(r_ - 3.38) < .06, .7, 1.0), over((np.abs(r_ - 3.0) < .19) & ((q.P[:, 2] - cz) * s > 1.5), (226, 224, 214))
    line = side.but(name="whitewall", pattern=wall, density=8)

    def segs(h):
        t = math.tan(math.pi / n)
        for ro, ri, w, m, m2 in ((r, r - .7, 1.15, tread, side), (r - .2, r - .9, 1.5, tread, side), (r - .55, 2.55, 1.66, side, line)):
            h.box((cx - ro * t, cy + ri, cz - w), (cx + ro * t, cy + ro, cz + w), m, face_mats={"north": m2, "south": m2}, skip=("east", "west", "down"), name="tyre")
    g.radial(c, "z", n, segs)
    t12 = 2.75 * math.tan(math.pi / 12)
    g.radial(c, "z", 12, lambda h: h.box((cx - t12, cy + 2.25, cz - 1.45), (cx + t12, cy + 2.75, cz + 1.45), WHEEL_WHITE, skip=("east", "west", "up"), name="rim"))
    zf = cz + s * .75
    g.cyl((cx, cy, zf - s * .2), "z", 2.4, .5, WHEEL_WHITE.but(pattern=slots(cx, cy)), sides=16, name="disc")
    cap = M.CHROME.but(name="capchrome", pattern=lambda q: 1.04 - .28 * ((np.hypot(q.P[:, 0] - cx, q.P[:, 1] - cy) * 2.1) % 1 < .25))
    g.cyl((cx, cy, zf + s * .2), "z", 1.42, .5, cap, sides=12, name="hubcap")
    g.cyl((cx, cy, zf + s * .45), "z", 1.02, .4, M.CHROME, sides=12, name="hubcap2")
    g.radial(c, "z", 8, lambda h: h.box((cx - .13, cy + .42, zf + s * .72 - .1), (cx + .13, cy + .80, zf + s * .72 + .1), GEAR, name="gtooth", skip=("down",)))
    g.cyl((cx, cy, zf + s * .72), "z", .56, .24, GEAR, sides=8, name="gcore")
    g.cyl((cx, cy, zf + s * .76), "z", .2, .26, M.BLACKMETAL, sides=8, name="gbore")
    g.radial(c, "z", 4, lambda h: h.box((cx - .14, cy + 1.6, zf + s * .05), (cx + .14, cy + 1.88, zf + s * .25), M.STEEL, name="nut"), start=45)
    g.cyl((cx, cy, cz - s * .9), "z", 1.7, .9, M.CASTALU, sides=8, name="drum")


def leaf(b, name, eye, mid, shackle, lat, sag):
    """One leaf spring as two halves hinged at their eyes; returns the pose function d (px at the spring) -> transforms."""
    z = 8 + lat
    f, r = b.group(name + "F", (*eye, z)), b.group(name + "R", (*shackle, z))
    for g, e, sgn in ((f, eye, 1), (r, shackle, -1)):
        for k, frac in enumerate((1.0, .72, .46)):
            p = (mid[0], mid[1] - k * .2)
            m = (e[0] + (p[0] - e[0]) * .5, e[1] + (p[1] - e[1]) * .5 - sag * .5)
            if k == 0:
                g.beam((*e, z), (*m, z), .85, .17, M.DARKMETAL, name="leaf", ext=.05)
                g.beam((*m, z), (*p, z), .85, .17, M.DARKMETAL, name="leaf", ext=.05)
            else:
                q = (p[0] + (m[0] - p[0]) * frac * 1.4, p[1] + (m[1] - p[1]) * frac * 1.4)
                g.beam((*q, z), (*p, z), .85 - .04 * k, .17, M.DARKMETAL, name="leaf", ext=.05)
        g.cyl((*e, z), "z", .34, 1.1, M.DARKMETAL, sides=8, name="eye")
    return lambda d: {name + "F": dict(rot=(0, 0, arm_angle(eye, mid, d))), name + "R": dict(rot=(0, 0, arm_angle(shackle, mid, d)))}


def running_gear(v, b):
    LF, LR = 2.7, 4.35                                                   # lateral positions of the springs
    # ---- front: solid beam on two leaf springs
    fa = v.group("FrontAxle", (AF, WR, 8))
    fa.box((AF - .45, WR - .45, 8 - 4.5), (AF + .45, WR + .45, 8 + 4.5), M.BLACKMETAL, name="beam")
    fa.box((AF - .6, WR + .1, 8 + LF - .6), (AF + .6, WR + .75, 8 + LF + .6), M.DARKMETAL, name="pad", sym=True)
    for x in (-.5, .5):
        fa.box((AF + x - .1, WR - .7, 8 + LF - .62), (AF + x + .1, WR + 1.15, 8 + LF + .62), M.STEEL, name="ubolt", sym=True)
    fa.cyl((AF, WR, 8 + 4.55), "y", .5, 1.7, M.DARKMETAL, sides=8, name="kingpin", sym=True)
    st = fa.group("SteerFL", (AF, WR, 8 + 4.55))
    st.box((AF - .4, WR - .4, 8 + 4.6), (AF + .4, WR + .4, 8 + 6.4), M.DARKMETAL, name="stub")
    st.beam((AF, WR - .3, 8 + 4.6), (AF + 1.9, WR - .3, 8 + 4.2), .5, .35, M.DARKMETAL, name="arm")
    cart_wheel(st.group("WheelFL", (AF, WR, 8 + HALF)), (AF, WR, 8 + HALF))
    fa.mirror(st, lambda n: n.replace("FL", "FR"))
    tie = fa.group("TieRod", (AF + 1.9, WR - .3, 8))
    tie.tube((AF + 1.9, WR - .3, 8 - 4.2), (AF + 1.9, WR - .3, 8 + 4.2), .16, M.STEEL, sides=4, name="tierod")
    for z in (-4.2, 4.2):
        tie.box((AF + 1.65, WR - .55, 8 + z - .25), (AF + 2.15, WR - .02, 8 + z + .25), M.BLACKMETAL, name="balljoint")
    fl, fr = (leaf(b, n, (AF + 4.2, 5.35), (AF, WR + .85), (AF - 4.1, 5.35), l, .15) for n, l in (("LeafFL", LF), ("LeafFR", -LF)))
    for x in (AF + 4.2, AF - 4.1):
        b.box((x - .3, 5.2, 8 + LF - .2), (x + .3, 6.9, 8 + LF + .5), M.FRAME, name="hanger", sym=True)
    # ---- rear: solid axle with differential and motor
    ra = v.group("RearAxle", (AR, WR, 8))
    ra.tube((AR, WR, 8 - 5.6), (AR, WR, 8 + 5.6), .52, M.DARKMETAL, sides=8, name="housing")
    ra.cyl((AR, WR - .15, 8.6), "z", 1.25, 1.9, M.CASTALU, sides=12, name="diff")
    ra.cyl((AR, WR - .15, 8.6), "z", 1.05, 2.4, M.CASTALU, sides=12, name="diffcover")
    ra.radial((AR, WR - .15, 8.6), "z", 8, lambda h: h.box((AR - .1, WR + .85, 7.5), (AR + .1, WR + 1.05, 9.7), M.STEEL, name="bolt"))
    ra.beam((AR - 2.6, WR - .2, 8.6), (AR, WR - .15, 8.6), 1.7, 1.7, M.CASTALU, name="gearcase")
    ra.cyl((AR - 4.3, WR - .2, 8.6), "x", 1.45, 3.6, M.ENGINE.but(name="motor", pattern=M.fins(.5, .4, axis=0)), cap=M.CASTALU, sides=12, name="motor")
    ra.cyl((AR - 6.2, WR - .2, 8.6), "x", 1.2, .4, M.BRASS, sides=12, name="motorcap")
    for z in (8.0, 9.2):
        ra.path([(AR - 4.6, WR + 1.1, z), (AR - 5.4, WR + 2.1, z)], .28, CABLE, name="cable")
    ra.box((AR - .6, WR + .3, 8 + LR - .55), (AR + .6, WR + .75, 8 + LR + .55), M.DARKMETAL, name="pad", sym=True)
    for x in (-.5, .5):
        ra.box((AR + x - .1, WR - .7, 8 + LR - .58), (AR + x + .1, WR + 1.15, 8 + LR + .58), M.STEEL, name="ubolt", sym=True)
    wr = ra.group("WheelRL", (AR, WR, 8 + HALF))
    cart_wheel(wr, (AR, WR, 8 + HALF))
    ra.mirror(wr, lambda n: n.replace("RL", "RR"))
    rl, rr = (leaf(b, n, (AR - 4.9, 5.5), (AR, WR + .85), (AR + 4.9, 5.5), l, .15) for n, l in (("LeafRL", LR), ("LeafRR", -LR)))
    for x in (AR - 4.9, AR + 4.9):
        b.box((x - .3, 5.35, 8 + LR - .2), (x + .3, 7.1, 8 + LR + .5), M.FRAME, name="hanger", sym=True)
        b.box((x - .3, 6.2, 8 + 3.0), (x + .3, 6.9, 8 + LR + .3), M.FRAME, name="hangerarm", sym=True)

    # solid axles: one wheel up by d lifts the middle by d/2 and rolls the axle; the two sides add up
    def axle(group, lat, near, far, sgn):
        def pose(d):
            p = {group: dict(rot=(-sgn * math.degrees(math.atan(d / (2 * HALF))), 0, 0), off=(0, d / 2, 0))}
            p.update(near(d * (.5 + lat / (2 * HALF))))
            p.update(far(d * (.5 - lat / (2 * HALF))))
            return p
        return pose
    v.susp("suspfl", TRAVEL, axle("FrontAxle", LF, fl, fr, 1))
    v.susp("suspfr", TRAVEL, axle("FrontAxle", LF, fr, fl, -1))
    v.susp("susprl", TRAVEL, axle("RearAxle", LR, rl, rr, 1))
    v.susp("susprr", TRAVEL, axle("RearAxle", LR, rr, rl, -1))


def build():
    v = Vehicle("golfcart")
    b = v.group("Body", (8, 0, 8))
    on, brake = b.group("LightsOn", (8, 8, 8)), b.group("BrakeOn", (29, 7.2, 8))
    shell(b)
    face(b, on)
    tail(b, on, brake)
    floor(b)
    seat_base(b)
    charge_port(b)
    well(b)
    dash(b)
    steering(b)
    seats(b)
    canopy(b)
    luggage(b)
    running_gear(v, b)
    lock = 24
    left = {"SteerFL": dict(rot=(0, lock, 0)), "SteerFR": dict(rot=(0, lock, 0)), "SteerWheel": dict(rot=(0, 150, 0)),
            "TieRod": dict(off=(0, 0, -1.9 * math.sin(math.radians(lock))))}
    v.anim("steer", 21, {0: {k: {q: tuple(-x for x in t) for q, t in d.items()} for k, d in left.items()}, 20: left})
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR"), dirt=0.15, dirt_height=9.0)
