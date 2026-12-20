"""FALX 42 trail sled: steered skis on double A-arms, a two-up seat over the tunnel and a crawler track whose lugs really run
round the belt (see `Belt`). Bodywork of cut facets (vkit.skin)."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle, arm_angle_x, euler, rot, v3

XF, ZW = 8 - 16 * 0.95, 15.5                        # ski spindle
TRAVEL_F, TRAVEL_R = 3.0, 2.5
LOCK = 27

# ------------------------------------------------------------------ front suspension hard points, left side (y, z)
LOW_IN, LOW_OUT = (5.4, 10.4), (4.0, 14.6)
UP_IN, UP_OUT = (7.7, 10.4), (6.3, 14.6)            # parallel to the lower arm: the spindle stays upright
TIE_IN, TIE_OUT = (6.9, 10.4), (5.5, 14.6)
TIE_ARM = 1.8
FS_TOP, FS_BOT = (XF + 1.3, 11.4, 10.9), (XF, 4.75, 13.4)
POST = (-0.6, 9.2, 8.0)                             # steering post, leaning back
RAKE = 27.0


def P(x, y, h=0.0):
    """Point h px left of the centre line."""
    return (x, y, 8.0 + h)


# ------------------------------------------------------------------ the track
class Belt:
    """Closed belt round the drive sprocket D, the front bend F of the slide rails and the rear idler I. Its six segments
    (ground run, idler, top run, sprocket, ramp, front bend) are whole multiples of the lug pitch, so every lug that leaves
    one segment arrives exactly where the next one had its first lug. The numbers solve those six equations (least squares
    from the wanted layout): change them together or not at all."""
    H = 0.8                                         # belt centre line above the ground (lug height)
    D, RD = np.array([4.727859, 5.700586]), 1.723847
    FX, RF, IX, RI, PITCH = 8.93545, 3.085644, 26.436691, 2.161645, 2.187655
    COUNT = dict(Ground=8, Idler=3, Top=10, Drive=2, Ramp=2, Front=1)
    F, I = np.array([FX, RF + H]), np.array([IX, RI + H])

    @staticmethod
    def on(c, r, a):
        """Point of a wheel where the belt, running anticlockwise seen from the left, moves in direction a."""
        return np.array([c[0] + r * math.sin(a), c[1] - r * math.cos(a)])

    @staticmethod
    def tangent(a, ra, b, rb):
        """Direction of the straight run from wheel a to wheel b."""
        d = b - a
        return math.atan2(d[1], d[0]) + math.asin((ra - rb) / np.hypot(*d))

    @classmethod
    def runs(cls, idler, front):
        """Start, end and direction (degrees) of the top run and of the ramp."""
        out = []
        for a, ra, b, rb in ((idler, cls.RI, cls.D, cls.RD), (cls.D, cls.RD, front, cls.RF)):
            t = cls.tangent(a, ra, b, rb)
            out.append((cls.on(a, ra, t), cls.on(b, rb, t), math.degrees(t) % 360))
        return out


# ------------------------------------------------------------------ materials
def livery(c):
    """Hood and console graphics: 0 own colour, 2 secondary, 3 accent, 6 black."""
    x, s = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(x), int)
    if c.n[1] < -0.5:
        return np.full(len(x), 6)
    h, e = x < 0.9, 0.75 + 0.115 * (x + 11.6)       # two darts running to the nose, a thin line outside them
    w = 0.12 + 0.062 * (x + 11.6)
    g[h & (np.abs(s - e) < w) & (x > -10.6)] = 2
    g[h & (s > e + w + .22) & (s < e + w + .55) & (x > -9.6)] = 3
    g[x > 1.4] = 6                                  # console
    g[(x > 4.7) & (s < 1.5) & (x < 7.2)] = 0        # tank cover
    return g


def side_gfx(c):
    """Side panel: name on a black flash, a raked slash behind it."""
    x, y = c.P[:, 0], c.P[:, 1]
    v = x - 0.75 * (y - 10)                         # raked lines, leaning forward at the top
    g = np.select([v > 7.4, v > 6.9, v > 5.2, v > 4.75], [6, 1, 2, 3], 0)
    top = 12.95 - 0.05 * x
    g = np.where((y < top) & (y > top - 2.2) & (v > -4.6) & (v < 4.4), 6, g)
    g = np.where((y < top - 2.45) & (y > top - 2.75) & (v > -4.2) & (v < 4.4), 3, g)
    return np.where(M.lettering("FALX", (0.35, 11.85), .29)(c), 5, g)


PT = M.PAINT.but(name="sledpaint", graphics=livery, wear=0.05, edge=0.13, density=6, seamless=True)
PS = PT.but(name="sledside", graphics=side_gfx, asym=True, density=7, wear=0.03)
PP = PT.but(name="sledplain", graphics=None)
TRIM = M.ACCENT.but(name="sledtrim", wear=0.04, density=6)
PB = M.PLASTIC_BLACK.but(name="sledblack", mottle=0.03, grain=0.035, seamless=True)
GLOSS = PB.but(name="gloss", color=(26, 27, 31), reflect="mild", edge=.2)
ARM = M.PAINT.but(name="sledarm", wear=.12, density=5)
TUN = M.ALU.but(name="tunnel", color=(74, 77, 84), pattern=M.brushed(0, .06), edge=.2, dirt=.8)
RAIL = M.ALU.but(name="rail", color=(172, 175, 180), dirt=.6, density=6,
                 pattern=lambda c: np.where((np.abs(c.n[2]) > .5) & (((c.P[:, 0] - 10) / 1.5) % 1 < .5) & (np.abs(c.P[:, 1] - 2.0) < .22), .32, 1.0))
HYFAX = M.Mat("hyfax", (228, 128, 24), grain=.04, edge=.15)
BELT = M.RUBBER.but(name="belt", color=(38, 38, 41), dirt=.5, grain=.06, pattern=lambda c: np.where(np.abs(np.abs(c.P[:, 2] - 8) - 2.55) < .12, .6, 1.0))
LUG = M.RUBBER.but(name="lug", color=(52, 52, 56), edge=.35, dirt=.5)
COOL = M.ALU.but(name="cooler", color=(150, 153, 158), pattern=lambda c: np.where((c.P[:, 2] / .5) % 1 < .42, .4, 1.1))
VENT = PB.but(name="vent", pattern=lambda c: np.where(((c.P[:, 1] + .45 * c.P[:, 0]) / .95) % 1 < .42, .35, 1.15))
MESH = M.Mat("sledmesh", (34, 35, 39), grain=0.05, edge=0.0, density=6,
             alpha=lambda c: (((c.P[:, 2] + c.P[:, 1]) / .7) % 1 < .45) | (((c.P[:, 2] - c.P[:, 1]) / .7) % 1 < .45))
GRATE = M.ALU.but(name="grate", color=(104, 107, 114), density=6, dirt=.7,
                  alpha=lambda c: (np.abs(c.n[1]) < .5) | ~(((c.P[:, 0] / 1.2) % 1 < .55) & (((c.P[:, 2] - 8.0) / .95) % 1 < .55)))


def _smoke(c):
    """Tinted screen: two slanted glints."""
    q = (c.P[:, 2] + c.P[:, 1] * .9 - 1.4) % 7.5
    return 1 + .55 * (np.abs(q - 3) < .42) + .4 * (np.abs(q - 4.1) < .14)


SMOKE = M.Mat("smoke", (44, 49, 58), grain=.015, mottle=.03, edge=.25, dirt=.2, reflect="medium", density=6, pattern=_smoke)


def seat_tex(c):
    """Gripper cover with ribs where you sit, piping along the edges."""
    x, s = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    m = 1 + 0.10 * (M.vnoise(c.P, 0.45, 8) - 0.5)
    top = (c.n[1] > 0.6) & (np.abs(c.n[2]) < 0.3)
    m = m * np.where(top & (s < 1.2) & ((x / 1.1) % 1 < 0.24) & (x > 7.5), 0.62, 1.0)
    return m * np.where(top & (np.abs(s - 1.45) < 0.12), 1.9, 1.0)


SEAT = M.SEAT.but(name="sledseat", pattern=seat_tex, density=5)
SEATS = M.SEAT.but(name="sledseatside", pattern=lambda c: 1 + 0.10 * (M.vnoise(c.P, 0.45, 8) - 0.5), density=5)


def _led(c):
    """Slim LED unit: four square cells along the long side."""
    s, t = c.st[:, 0], c.st[:, 1]
    if c.size[0] < c.size[1]:
        s, t = t, s
    return np.where(((s / max(c.size) * 4) % 1 < .12) | (np.minimum(t, min(c.size) - t) < .1), .62, 1.04)


LENS = M.LAMP.but(name="led", color=(226, 230, 232), pattern=_led, ao=.1, density=8)
LENS_ON = M.LAMP_ON.but(name="ledon", pattern=M.lit(_led), density=8)


def screen(c):
    """Colour display seen from the rider's side: rev bar, speed, a small gauge."""
    w = c.st[:, 1] / c.size[1]
    out = np.full((len(w), 3), np.nan)
    if c.n[0] < .3:
        return out
    u = (8 - c.P[:, 2]) / 1.5
    out[:] = (16, 20, 28)
    bar = (w < .26) & (w > .1) & (np.abs(u) < .9)
    out[bar] = (60, 200, 235)
    out[bar & (u > .45)] = (240, 70, 50)
    m = M.text_mask("42")
    i, j = np.floor((w - .36) / .105).astype(int), np.floor((u + .8) / .13).astype(int)
    ok = (i >= 0) & (i < 5) & (j >= 0) & (j < 7)
    hit = np.zeros(len(w), bool)
    hit[ok] = m[i[ok], j[ok]]
    out[hit] = (240, 244, 248)
    out[(u > .3) & (u < .9) & (w > .4) & (((w - .4) / .16) % 1 < .5) & (w < .85)] = (110, 220, 120)
    return out


def tunnel_gfx(c):
    """Brushed side sheet with the name behind the rider's boot."""
    x, y = c.P[:, 0], c.P[:, 1]
    out = np.full((len(x), 3), np.nan)
    out[M.lettering("FALX", (19.4, 8.15), .3)(c)] = (226, 226, 222)
    out[(np.abs(y - 7.0) < .12) & (x > 17.1) & (x < 23.0)] = (150, 152, 156)
    return M.brushed(0, .06)(c), out


# ------------------------------------------------------------------ helpers
def unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


def mir(t):
    """Pose of the mirrored twin of a group."""
    d = dict(t)
    if "rot" in d:
        d["rot"] = (-d["rot"][0], -d["rot"][1], d["rot"][2])
    if "off" in d:
        d["off"] = (d["off"][0], d["off"][1], -d["off"][2])
    return d


def rigid_pose(g, pivot, tip, pivot_new, tip_new):
    """Like comps.shock_pose, but the part keeps its length: it stays on pivot and points at tip."""
    pivot, tip, pivot_new, tip_new = v3(pivot), v3(tip), v3(pivot_new), v3(tip_new)
    p = C.shock_pose(g, tip, pivot, pivot_new + unit(tip_new - pivot_new) * np.linalg.norm(tip - pivot), pivot_new)
    p.pop("stretch")
    return p


def coilover(body, tag, top, bot, r, wire, turns, reservoir):
    """Three joints: damper on the lower mount, shaft on the upper one, coil stretched between."""
    top, bot = v3(top), v3(bot)
    L = np.linalg.norm(top - bot)
    d = (top - bot) / L
    lo, up, sp = C.spring_group(body, "ShockLow" + tag, top, bot), C.spring_group(body, "ShockUp" + tag, bot, top), C.spring_group(body, "Spring" + tag, top, bot)
    lo.tube(bot + d * .25, bot + d * L * .52, r * .52, M.DARKMETAL, sides=8, name="damper")
    lo.cyl(bot + d * L * .13, d, r * 1.08, .36, M.ALU, sides=8, name="perch")
    e = np.array([.75, .45, .45]) * r
    lo.box(bot - e, bot + e, M.STEEL, name="eye")
    up.tube(bot + d * L * .34, top - d * .25, r * .28, M.CHROME, sides=4, name="shaft")
    up.tube(top - d * L * .30, top - d * .5, r * .50, M.DARKMETAL, sides=8, name="body")
    up.cyl(top - d * L * .125, d, r * 1.08, .36, M.ALU, sides=8, name="perch")
    o = v3(reservoir)
    up.tube(top - d * L * .12 + o, top - d * L * .50 + o, r * .44, M.BRASS, sides=8, cap=M.DARKMETAL, name="reservoir")
    C.spring(sp, top, bot, r=r * .9, wire=wire, turns=turns, inset=.15, segs=5)
    return lo, up, sp


# ------------------------------------------------------------------ bodywork
# (x, y, half width), nose -> console: edge of the hood's spine (A), lower edge of the hood (E), of the lamp band (L), chin (K),
# crease of the side panel (C) and its lower edge (B)
ROWS = dict(
    A=[(-11.7, 7.9, .5), (-9.4, 10.5, .95), (-6.3, 12.5, 1.3), (-3.1, 14.0, 1.7), (0.5, 14.9, 1.95), (4.3, 14.95, 1.7), (7.0, 14.7, 1.6)],
    E=[(-11.1, 7.3, 1.35), (-8.7, 9.5, 3.0), (-5.7, 11.5, 4.1), (-2.6, 13.1, 4.6), (0.8, 13.9, 4.6), (4.4, 13.8, 4.1), (7.2, 13.3, 3.2)],
    L=[(-11.0, 6.1, 1.3), (-8.3, 7.9, 3.6), (-5.2, 9.9, 4.9)],
    K=[(-10.0, 5.2, 1.3), (-7.9, 6.5, 3.0)],
    C=[(-4.3, 8.5, 5.4), (-1.8, 10.1, 6.0), (1.2, 10.3, 6.1), (4.6, 10.2, 5.7), (7.4, 10.2, 4.6)],
    B=[(-3.8, 6.3, 4.9), (-1.6, 4.9, 5.0), (1.4, 4.4, 5.2), (3.8, 5.5, 5.1), (5.4, 7.6, 4.8)])


def shell(b):
    """Hood, lamp band, chin and side panels: one mesh, so that all seams close. Returns name -> point."""
    ix, V = {}, []
    for tag, row in ROWS.items():
        for k, (x, y, h) in enumerate(row):
            for s, m in ((1, ""), (-1, "-")):
                ix[f"{tag}{k}{m}"] = len(V)
                V.append(P(x, y, s * h))

    def two(*facets):
        return [[n + m for n in f.split()] for f in facets for m in ("", "-")]
    hood = two(*[f"A{k} A{k+1} E{k+1} E{k}" for k in range(6)]) + [f"A{k} A{k+1} A{k+1}- A{k}-".split() for k in range(6)] + ["A0 E0 E0- A0-".split()]
    band = two("E0 E1 L1 L0", "E1 E2 L2 L1", "E2 E3 L2")
    chin = two("L0 L1 K1 K0")
    side = two("L2 E3 C1 C0", "E3 E4 C2 C1", "E4 E5 C3 C2", "E5 E6 C4 C3", *[f"C{k} C{k+1} B{k+1} B{k}" for k in range(4)])
    V = K.planarize(V, [[ix[n] for n in f] for f in hood + band + chin + side])

    def put(facets, mat, **kw):
        use = sorted({ix[n] for f in facets for n in f})
        K.skin(b, [V[i] for i in use], [tuple(use.index(ix[n]) for n in f) for f in facets], mat, flat=False, back=PB, **kw)

    def outw(c):
        return c - np.array([np.clip(c[0], -6, 4), 8.5, 8])
    put(hood, PT, out=lambda c: (-.6 if c[0] < -8 else 0, 1, 0), name="hood")
    put(side, PS, out=lambda c: (0, 0, c[2] - 8), name="side", rimmat=PB)
    put(band, GLOSS, out=outw, name="band", rim=False)
    put(chin, PP, out=outw, name="chin", rimmat=PB)
    return lambda n: V[ix[n]]


def bodywork(b, on):
    p = shell(b)
    # nose: black intake under the hood lip, painted lower lip
    K.poly(b, [p("E0"), p("L0"), p("L0-"), p("E0-")], MESH, out=(-1, 0, 0), name="intake", rimmat=GLOSS, back=False)
    b.box(P(-10.7, 5.4, -1.2), P(-9.9, 7.6, 1.2), M.BLACKMETAL, name="intakeback")
    K.poly(b, [p("L0"), p("K0"), p("K0-"), p("L0-")], PP, out=(-1, -.4, 0), name="lip", rimmat=PB)
    # slim LED lamps in the black band, inner ends low; a thin running light behind them
    e0, e1, l0, l1 = p("E0"), p("E1"), p("L0"), p("L1")
    q0, q1 = (e0 + (e1 - e0) * .10) * .62 + (l0 + (l1 - l0) * .10) * .38, (e0 + (e1 - e0) * .97) * .58 + (l0 + (l1 - l0) * .97) * .42
    n = unit(np.cross(q1 - q0, (l0 + l1 - e0 - e1) / 2))
    n = -n if n[0] > 0 else n
    r0, r1 = p("E1") * .70 + l1 * .30 + [.35, .25, .1], p("E2") * .60 + p("L2") * .40
    kw = dict(up=tuple(n), sym=True, skip=("down",))
    b.beam(q0 + n * .05, q1 + n * .05, 1.12, .3, M.BLACKMETAL, up=tuple(n), name="lamphousing", sym=True, ext=.14)
    b.beam(q0 + n * .14, q1 + n * .14, .80, .3, M.BLACKMETAL, face_mats={"up": LENS}, name="lens", **kw)
    on.beam(q0 + n * .17, q1 + n * .17, .82, .3, LENS_ON, name="lenson", **kw)
    b.beam(r0 + n * .03, r1 + n * .03, .26, .3, M.BLACKMETAL, face_mats={"up": LENS}, name="drl", **kw)
    on.beam(r0 + n * .06, r1 + n * .06, .28, .3, LENS_ON, name="drlon", **kw)
    # louvred vent in the front of the side panel, gills above it
    q = [p(k) for k in ("C0", "C1", "B1", "B0")]
    m = sum(q) / 4
    q = [m + (x - m) * .72 for x in q]
    n = unit(np.cross(q[1] - q[0], q[3] - q[0]))
    n = n if n[2] > 0 else -n
    K.poly(b, [x + n * .12 for x in q], VENT, out=tuple(n), sym=True, name="vent", rimmat=GLOSS, back=False)
    # number board
    q = p("C1") * .10 + p("C2") * .50 + p("B2") * .40 + [-.35, 0, 0]
    n = unit(np.cross(p("C2") - p("C1"), p("B1") - p("C1")))
    n = n if n[2] > 0 else -n
    e = unit(np.cross((1, 0, 0), n))
    e = e if e[1] > 0 else -e
    digits = M.lettering("42", (q[0] + .02, q[1] + .10), .40)
    board = M.PAINT.but(name="board42", graphics=lambda c: np.where(digits(c), 6, 5), wear=0, density=8, mottle=.015, edge=.05, asym=True)
    K.poly(b, [q + n * .14 + v3((x, 0, 0)) + e * y for x, y in ((-1.75, 1.45), (1.75, 1.45), (1.75, -.85), (1.25, -1.35), (-1.25, -1.35), (-1.75, -.85))], board, out=tuple(n),
           sym=True, name="board", rimmat=GLOSS, back=False)
    for x, y in ((-1.48, 1.2), (1.48, 1.2)):
        o = q + n * .16 + v3((x, 0, 0)) + e * y
        b.box(o - .13, o + .13, M.STEEL, name="dzus", sym=True)
    # belly pan, and dark cores that close the engine bay
    V = []
    for k in range(4):
        o = p(f"B{k}")
        V += [o, v3(P(o[0] + .3, max(3.6, o[1] - 1.5), 3.0))]
    K.skin(b, V, K.grid(4, 2), PB, out=(0, -1, .3), sym=True, name="belly", back=False)
    b.box(P(-4.0, 3.5, -3.1), P(3.6, 3.9, 3.1), M.BLACKMETAL, name="pan")
    b.box(P(-4.2, 4.2, -4.5), P(3.6, 12.0, 4.5), M.BLACKMETAL, name="core")
    b.box(P(3.0, 7.9, -4.3), P(6.4, 13.0, 4.3), M.BLACKMETAL, name="core")
    b.box(P(-8.4, 7.9, -2.4), P(-4.0, 10.2, 2.4), M.BLACKMETAL, name="core")
    # low visor: smoked, wrapped round the dash
    rows = [[(-3.9, 13.85, 0), (-3.2, 13.7, 2.0), (-1.0, 13.9, 3.6), (1.5, 14.05, 4.15)],
            [(-2.0, 15.9, 0), (-1.5, 15.7, 1.75), (0.4, 15.4, 3.2), (2.5, 14.9, 3.9)],
            [(-0.6, 17.0, 0), (-0.2, 16.75, 1.4), (1.5, 16.1, 2.85), (3.3, 15.2, 3.75)]]
    V = [P(x, y, s * h) for r in rows for s, cols in ((-1, r[:0:-1]), (1, r)) for x, y, h in cols]
    K.skin(b, V, K.grid(3, 7), SMOKE, out=(-1, .6, 0), back=PB, name="visor", rimmat=GLOSS, th=.2, ew=.2)
    # dash: binnacle with the display, key, filler cap
    b.box(P(0.4, 14.6, -2.2), P(1.7, 16.1, 2.2), PB, rot_=(0, 0, -24), name="binnacle")
    scr = M.Mat("sledscreen", (20, 24, 30), pattern=screen, grain=0, mottle=0, edge=0, ao=0, dirt=0, glow=90, density=9)
    b.box(P(1.6, 14.75, -1.5), P(1.78, 15.95, 1.5), scr, rot_=(0, 0, -24), pivot=P(1.05, 15.35), name="screen")
    b.cyl(P(3.6, 15.05, -2.6), "y", .34, .5, M.STEEL, sides=8, name="key")
    b.cyl(P(5.6, 15.1), "y", .85, .5, M.DARKMETAL, sides=12, name="cap")
    b.cyl(P(5.6, 15.38), "y", .5, .25, M.ALU, sides=8, name="captop")
    # exhaust outlet, low on the right
    b.cyl(P(-2.6, 5.4, -5.35), (0, -.35, -1), .62, 1.1, M.STEEL, cap=M.BLACKMETAL.but(name="bore", color=(12, 12, 14)), sides=8, name="outlet")
    b.cyl(P(-2.6, 5.5, -5.1), (0, -.35, -1), .85, .5, M.DARKMETAL, sides=8, name="outletring")
    # front bumper
    T = M.BLACKMETAL.but(name="bumper", color=(48, 50, 56), wear=.2)
    b.path([P(-7.0, 5.0, 2.2), P(-9.9, 4.6, 2.3), P(-11.5, 5.2, 1.9), P(-12.2, 6.3, 1.3)], .55, T, round_=True, sym=True, name="bumper")
    b.tube(P(-12.2, 6.35, -1.4), P(-12.2, 6.35, 1.4), .28, T, name="bumperbar")
    b.tube(P(-11.5, 5.25, -1.9), P(-11.5, 5.25, 1.9), .22, T, name="bumperbar")


def chassis(b):
    F = M.FRAME
    # bulkhead between the A-arms
    b.box(P(-9.6, 4.5, -1.9), P(-3.8, 8.4, 1.9), M.BLACKMETAL, name="bulkhead")
    for x in (-9.2, -5.0):
        b.beam(P(x, 4.9, -2.3), P(x, 4.9, 2.3), .7, .8, F, name="cross")
        b.beam(P(x, 7.7, -2.3), P(x, 7.7, 2.3), .6, .7, F, name="cross")
        b.beam(P(x, 4.9, 2.1), P(x, 7.9, 2.1), .5, .6, F, name="post", sym=True)
        b.beam(P(x, 5.0, 2.15), P(-7.1 + (x + 7.1) * .1, 7.6, 2.15), .4, .4, F, name="brace", sym=True)
        for y, z in (LOW_IN, UP_IN):
            b.box((x - .5, y - .5, z - .7), (x + .5, y + .5, z - .1), M.DARKMETAL, name="tab", sym=True)
    b.beam(P(-9.8, 4.4), P(-4.0, 3.75), 4.2, .3, M.ALU.but(name="skid", color=(140, 143, 148), dirt=1.2), name="skid")
    b.beam(P(-5.6, 9.2, 2.2), P(FS_TOP[0], FS_TOP[1] + .2, 2.9), .7, .6, F, name="tower", sym=True)
    # tunnel: folded sheet, open below
    b.box(P(3.6, 9.5, -4.1), P(29.2, 9.8, 4.1), TUN, name="tunneltop")
    side = TUN.but(name="tunnelside", asym=True, density=6, pattern=tunnel_gfx)
    b.box(P(5.2, 5.5, 3.9), P(23.6, 9.75, 4.15), side, name="tunnelside", sym=True)
    b.beam(P(23.5, 8.1, 4.02), P(29.2, 8.5, 4.02), .24, 2.6, side, name="tunnelside", sym=True)
    b.beam(P(22.8, 5.75, 4.06), P(24.6, 7.2, 4.06), .3, .5, TUN, name="tunnelgusset", sym=True)
    for x in (7.4, 10.4, 13.4, 16.4, 19.4, 22.4, 25.4, 28.2):
        b.box(P(x - .13, 9.2, 4.1), P(x + .13, 9.46, 4.24), M.STEEL, name="rivet", sym=True)
    # heat exchanger behind the seat and along the edges of the tunnel
    b.box(P(23.6, 9.75, -2.9), P(28.4, 10.15, 2.9), COOL, name="cooler")
    b.box(P(5.5, 9.75, 3.2), P(28.6, 10.05, 4.0), M.ALU.but(name="coolrail", color=(140, 143, 149)), name="coolrail", sym=True)
    b.path([P(28.2, 10.1, 2.4), P(28.9, 10.5, 1.6), P(28.9, 10.5, -1.6), P(28.2, 10.1, -2.4)], .4, M.RUBBER, name="hose")
    # running boards: grip holes, rolled outer edge, toe hold, teeth
    b.box(P(4.4, 5.0, 4.1), P(22.6, 5.32, 7.0), GRATE, name="board", sym=True)
    b.beam(P(22.4, 5.16, 5.2), P(25.6, 5.9, 4.4), 1.9, .3, TUN, name="boardtail", sym=True)
    b.path([P(4.2, 5.3, 7.05), P(22.5, 5.3, 7.05), P(26.0, 6.1, 4.6)], .56, M.ALU.but(name="boardedge", color=(150, 153, 158)), round_=True, sym=True, name="boardedge")
    for k in range(9):
        x = 6.6 + k * 1.75
        b.box(P(x, 5.3, 4.55), P(x + .22, 5.55, 5.3), M.STEEL, name="tooth", sym=True, skip=("down",))
        b.box(P(x + .7, 5.3, 5.75), P(x + .92, 5.55, 6.5), M.STEEL, name="tooth", sym=True, skip=("down",))
    b.path([P(4.3, 5.4, 7.0), P(3.5, 7.0, 6.9), P(3.9, 8.6, 6.5), P(5.0, 9.4, 5.6)], .5, M.BLACKMETAL, round_=True, sym=True, name="toehold")
    b.box(P(3.4, 4.9, 4.6), P(4.6, 6.6, 6.9), PB, rot_=(0, 0, 14), name="toekick", sym=True)


def seat(b):
    prof = [(6.4, 14.6, 1.5), (8.0, 14.75, 2.0), (10.6, 14.3, 2.5), (14.0, 14.3, 2.75), (15.7, 14.6, 2.75), (16.9, 15.5, 2.65), (20.2, 15.6, 2.6), (22.6, 16.0, 2.2), (23.4, 15.6, 1.9)]
    for (x0, y0, w0), (x1, y1, w1) in zip(prof[:-1], prof[1:]):
        b.beam(P(x0, y0 - .6), P(x1, y1 - .6), w0 + w1 - 1.0, 1.2, SEAT, ext=.08, name="seat")
        b.beam(P(x0, y0 - .42, w0 - .33), P(x1, y1 - .42, w1 - .33), .95, .62, SEATS, roll=36, ext=.06, name="seatroll", sym=True)
        b.beam(P(x0, y0 - 1.25, w0 + .02), P(x1, y1 - 1.25, w1 + .02), .5, 1.5, SEATS, ext=.06, name="seatside", sym=True)
    # painted side pods under the cushion, black base
    V = [P(*q) for q in ((7.0, 13.3, 2.5), (12.0, 12.9, 3.1), (16.8, 13.2, 3.15), (21.4, 14.0, 2.9), (23.9, 14.6, 2.4),
                         (7.4, 11.3, 3.2), (12.0, 10.9, 3.7), (17.0, 11.2, 3.7), (21.8, 12.2, 3.3), (24.6, 13.2, 2.5),
                         (8.2, 9.9, 3.1), (12.2, 9.9, 3.3), (17.2, 9.9, 3.3), (21.0, 10.0, 3.0))]
    facets = [(k, k + 1, k + 6, k + 5) for k in range(4)] + [(k + 5, k + 6, k + 11, k + 10) for k in range(3)] + [(8, 9, 13)]

    def pod(c):
        u = c.P[:, 0] + 1.1 * (c.P[:, 1] - 12)
        return np.select([u > 22.4, u > 21.9, u > 19.8, u > 19.4], [0, 6, 2, 3], 0)
    K.skin(b, V, facets, PT.but(name="pod", graphics=pod), out=(0, 0, 1), sym=True, name="pod", back=PB, rimmat=PB)
    b.box(P(7.2, 9.8, -3.0), P(21.0, 13.5, 3.0), PB, name="seatbase")
    b.beam(P(20.0, 12.2), P(23.8, 14.2), 4.4, 1.8, PB, name="seattail")
    b.box(P(22.9, 13.4, -2.0), P(23.7, 15.5, 2.0), SEATS, rot_=(0, 0, 10), name="seatend")
    # passenger strap and grab handles
    b.beam(P(16.1, 14.5, -2.85), P(16.1, 14.5, 2.85), .9, 1.5, M.RUBBER, name="strap")
    b.path([P(17.6, 13.6, 3.1), P(18.0, 14.6, 3.7), P(21.4, 14.9, 3.6), P(22.0, 14.1, 2.8)], .45, M.BLACKMETAL, round_=True, sym=True, name="handle")


def tail(b, on, br):
    T = M.BLACKMETAL.but(name="racktube", color=(50, 52, 58), wear=.2)
    # rack: two rails, slats, stays to the tunnel, raised grab bar
    b.path([P(22.6, 12.0, 3.2), P(23.6, 12.6, 3.4), P(30.0, 12.7, 3.4), P(30.8, 13.9, 3.1), P(30.9, 14.2, 2.4)], .6, T, round_=True, sym=True, name="rack")
    b.tube(P(30.9, 14.2, -2.6), P(30.9, 14.2, 2.6), .32, T, name="grabbar")
    b.tube(P(30.9, 14.2, -1.7), P(30.9, 14.2, 1.7), .42, M.GRIP, name="grabgrip")
    for x in (24.6, 26.2, 27.8, 29.4):
        b.box(P(x - .4, 12.5, -3.3), P(x + .4, 12.78, 3.3), M.ALU.but(name="slat", color=(120, 123, 130)), name="slat")
    b.beam(P(29.0, 9.7, 3.5), P(29.8, 12.6, 3.4), .5, .5, T, name="stay", sym=True)
    b.beam(P(25.4, 9.8, 3.5), P(24.2, 12.5, 3.4), .5, .5, T, name="stay", sym=True)
    b.beam(P(25.5, 9.9, 3.5), P(29.6, 12.4, 3.5), .35, .35, T, name="stay", sym=True)
    # tail lamp under the rack
    q = P(30.15, 11.15)
    b.box(P(28.8, 10.2, -2.9), P(29.8, 12.1, 2.9), PB, name="tailbox")
    C.lamp(b, None, q, 4.6, .85, depth=.6, face="east", lens=M.TAIL.but(name="tail", color=(176, 26, 22), ao=.1), bezel=.2, rot_=(0, 0, -8))
    t = on.box(P(30.1, 10.98, -2.25), P(30.3, 11.3, 2.25), M.TAIL_ON, rot_=(0, 0, -8), pivot=q, name="tailon")
    t += br.box(P(30.1, 10.76, -2.2), P(30.36, 11.54, 2.2), M.BRAKE_ON, rot_=(0, 0, -8), pivot=q, name="brakeon")
    for s in t:                                     # the lit lenses enclose the unlit one
        s.h += .035
    b.box(P(29.3, 10.75, 3.0), P(29.95, 11.55, 3.7), M.INDICATOR, name="reflector", sym=True)
    # tunnel end and snow flap
    b.box(P(28.8, 7.3, -4.15), P(29.3, 9.8, 4.15), TUN, name="tunnelend")
    FL = M.RUBBER.but(name="flap", dirt=.5, density=7, grain=.05)
    a, e = v3(P(29.6, 9.9)), v3(P(32.0, 1.7))
    d = unit(e - a)
    word = M.stamp(M.text_mask("FALX"), a + d * 2.55 + v3((0, 0, 2.63)), (0, 0, -1), d, .35)
    logo = FL.but(name="flaplogo", pattern=lambda c: np.where((word(c) & (c.n[0] > .5))[:, None], (226, 226, 222), np.nan))
    k = a + d * 5.2
    b.beam(a, k, 7.6, .3, logo, up=(1, 0, 0), name="flap")
    b.beam(k - d * .05, e, 7.2, .26, FL.but(name="flaprib", pattern=lambda c: np.where((c.P[:, 2] / .9) % 1 < .25, .6, 1.0)), up=(1, 0, 0), name="flaplow")
    b.beam(a + v3((.15, -.1, -3.7)), a + v3((.15, -.1, 3.7)), .3, .7, M.ALU, name="flapbar")
    for z in (-3.2, -1.1, 1.1, 3.2):
        b.box(a + v3((.2, -.25, z - .16)), a + v3((.42, .07, z + .16)), M.STEEL, name="flapbolt")
    # hitch: bars from the tunnel corners round the flap, receiver and ball
    H = M.FRAME
    b.path([P(27.6, 8.2, 4.3), P(30.2, 7.2, 4.4), P(32.2, 5.4, 3.0), P(32.6, 5.1, 1.0)], .6, H, sym=True, name="hitch")
    b.beam(P(32.6, 5.1, -1.2), P(32.6, 5.1, 1.2), .8, .7, H, name="hitchbar")
    b.beam(P(32.6, 4.95), P(34.1, 4.95), 1.1, .4, M.STEEL, name="tongue")
    b.cyl(P(33.5, 5.35), "y", .3, .6, M.STEEL, sides=8, name="ballneck")
    for r, h in ((.66, .5), (.5, .9), (.3, 1.14)):
        b.cyl(P(33.5, 6.0), "y", r, h, M.CHROME, sides=8, name="ball")


# ------------------------------------------------------------------ controls
def handlebars(v):
    a = math.radians(RAKE)
    ax, px = np.array([math.sin(a), math.cos(a), 0]), np.array([math.cos(a), -math.sin(a), 0])
    s = v3(POST)
    g = v.group("Bars", POST, (0, 0, -RAKE))
    top = s + ax * 8.0
    g.tube(s, top, .42, M.DARKMETAL, sides=8, name="post")
    q = top + ax * .9                               # bar centre, on a riser
    g.beam(top - ax * .3, q, 1.6, 1.1, M.ALU, up=tuple(px), name="riser")
    g.beam(q + v3((0, 0, -1.2)), q + v3((0, 0, 1.2)), 1.0, 1.0, M.ALU, up=tuple(px), name="clamp")
    B = M.BLACKMETAL.but(name="bar", color=(52, 54, 60))

    def at(u, w, h):
        """u back, w up along the post, h to the left of the bar centre."""
        return q + px * u + ax * w + v3((0, 0, h))

    def block(u, w, h, half, mat, name, **kw):
        c = at(u, w, h)
        g.box(c - v3(half), c + v3(half), mat, rot_=(0, 0, -RAKE), name=name, **kw)
    g.tube(at(0, 0, -1.8), at(0, 0, 1.8), .32, B, name="bar")
    g.path([at(0, 0, 1.7), at(-.1, .75, 2.5), at(.35, .8, 3.4), at(.9, .7, 6.6)], .58, B, round_=True, sym=True, name="bar")
    g.tube(at(.38, .8, 3.5), at(.9, .7, 6.5), .46, M.GRIP, sides=8, name="grip", sym=True)
    g.cyl(at(.36, .8, 3.35), "z", .68, .2, M.RUBBER, sides=8, name="flange", sym=True)
    g.cyl(at(.92, .7, 6.65), "z", .55, .22, M.ALU, sides=8, name="barend", sym=True)
    # pad with the mountain strap
    word = M.stamp(M.text_mask("FALX"), at(-.25, 1.3, 1.2), (0, 0, -1), tuple(px), .16)
    block(.15, .9, 0, (.65, .45, 1.6), M.PAINT.but(name="barpad", density=8, asym=True, wear=0, graphics=lambda k: np.where(word(k) & (k.n[1] > .5), 5, 6)), "barpad")
    g.path([at(-.3, 1.3, -1.2), at(-.3, 2.0, -1.0), at(-.3, 2.0, 1.0), at(-.3, 1.3, 1.2)], .3, M.RUBBER, round_=True, name="strap")
    # hand guards: shell ahead of the grips on an alloy bow
    G = [at(*t) for t in ((-1.5, -.8, 3.0), (-1.75, -1.0, 4.9), (-.95, -.7, 6.9), (-1.9, .6, 2.9), (-2.2, .55, 4.9), (-1.2, .5, 7.2),
                          (-1.5, 1.75, 3.1), (-1.75, 1.75, 4.8), (-.95, 1.35, 6.8))]

    def guard(k):
        h = np.abs(k.P[:, 2] - 8)
        return np.where((h > 5.6) & (h < 6.1), 3, np.where(h >= 6.1, 2, 0))
    K.skin(g, G, K.grid(3, 3), PT.but(name="guard", graphics=guard), out=tuple(-px), sym=True, name="guard", back=PB, rimmat=PB)
    g.path([at(-.1, .4, 2.4), at(-1.4, .3, 3.0), at(-1.95, .3, 4.9), at(-.9, .4, 7.0), at(.85, .7, 6.9)], .32, M.ALU, h=.45, sym=True, name="bow")
    # levers, switch blocks, thumb throttle, cables
    block(.2, .8, 2.9, (.45, .42, .3), M.DARKMETAL, "perch", sym=True)
    g.path([at(-.5, .7, 3.0), at(-1.0, .6, 3.7), at(-.75, .55, 5.9)], .3, M.ALU, h=.2, name="lever", sym=True)
    g.path([at(.7, .3, -3.3), at(1.1, 0, -3.8), at(1.3, 0, -4.8)], .36, PB, h=.22, name="thumb")
    block(.35, 1.3, 2.9, (.22, .2, .2), M.Mat("kill", (200, 32, 26), edge=.15), "kill")
    R = M.RUBBER.but(name="cable", dirt=.4)
    for h in (2.7, -2.7):
        g.path([at(-.4, .7, h), at(-1.0, -.5, h * .9), at(-.7, -2.2, h * .5), at(-.2, -3.6, h * .25)], .22, R, name="cable")


# ------------------------------------------------------------------ skis and front suspension
def ski_gfx(c):
    x, h = c.P[:, 0], np.abs(c.P[:, 2] - ZW)
    w = x + .8 * h
    return np.select([(w > -13.6) & (w < -12.4), (w > -12.1) & (w < -11.8), (np.abs(h - .62) < .12) & (w > -11.4)], [2, 3, 6], 0)


def front(v, body):
    low, up = body.group("ArmLowFL", (XF, *LOW_IN)), body.group("ArmUpFL", (XF, *UP_IN))
    for g, i, o, r in ((low, LOW_IN, LOW_OUT, .38), (up, UP_IN, UP_OUT, .32)):
        for s in (-1, 1):
            g.tube((XF + s * 2.1, *i), (XF + s * .34, o[0], o[1] - .35), r, ARM, sides=8, name="arm")
            g.box((XF + s * 2.1 - .34, i[0] - r * 1.3, i[1] - r * 1.3), (XF + s * 2.1 + .34, i[0] + r * 1.3, i[1] + r * 1.3), M.STEEL, name="bush")
        g.box((XF - .55, o[0] - .34, o[1] - .75), (XF + .55, o[0] + .34, o[1] + .05), M.STEEL, name="balljoint")
    f = .66
    y = LOW_IN[0] + (LOW_OUT[0] - LOW_IN[0]) * f
    z = LOW_IN[1] + (LOW_OUT[1] - LOW_IN[1]) * f
    low.beam((XF - .95, y, z), (XF + .95, y, z), .5, .42, ARM, name="gusset")
    for s in (-.52, .52):
        low.beam((XF + s, FS_BOT[1] + .1, FS_BOT[2]), (XF + s, y - .1, z), .5, .24, M.DARKMETAL, name="clevis")
    tx = XF + TIE_ARM
    ties = body.group("TieSteerFL", (tx, *TIE_IN))
    tie = ties.group("TieFL", (tx, *TIE_IN))
    tie.tube((tx, *TIE_IN), (tx, *TIE_OUT), .2, M.STEEL, sides=8, name="tie")
    for e in (TIE_IN, TIE_OUT):
        tie.box((tx - .3, e[0] - .25, e[1] - .3), (tx + .3, e[0] + .25, e[1] + .3), M.DARKMETAL, name="rodend")
    slo, sup, spr = coilover(body, "FL", FS_TOP, FS_BOT, .82, .27, 6, reservoir=(1.2, -.1, .2))
    # ---- spindle and ski
    zs = LOW_OUT[1] + .35
    su = v.group("SuspFL", (XF, 4, LOW_OUT[1]))
    k = su.group("SteerFL", (XF, 4, zs))
    AL = M.CASTALU
    k.beam((XF, 1.6, zs + .25), (XF, 6.9, zs), .85, 1.15, AL, name="spindle")
    k.box((XF - .75, 3.6, zs - .4), (XF + .75, 4.4, zs + .5), AL, name="knuckle")
    k.box((XF - .7, 5.95, zs - .4), (XF + .7, 6.65, zs + .5), AL, name="knuckle")
    k.box((XF - .3, 6.8, zs - .25), (XF + .3, 7.1, zs + .35), M.STEEL, name="nut")
    k.beam((XF, TIE_OUT[0] - .42, zs), (tx + .2, TIE_OUT[0] - .42, zs - .2), .55, .34, AL, name="steerarm")
    ski = M.PAINT.but(name="ski", graphics=ski_gfx, wear=.16, density=6, dirt=.5, seamless=True)
    prof = [(-15.1, 4.5, .75), (-14.6, 3.1, 1.15), (-13.6, 1.85, 1.4), (-12.0, .95, 1.5), (-10.0, .62, 1.5), (-6.5, .58, 1.5), (-2.9, .62, 1.45), (-1.4, .95, 1.2)]
    V = [(x, y + dy, ZW + s * w) for x, y, w in prof for s, dy in ((-1, .28), (-.62, 0), (.62, 0), (1, .28))]
    K.skin(k, V, K.grid(len(prof), 4), ski, out=(0.2, 1, 0), th=.3, ew=.26, name="ski", back=ski.but(graphics=None), rimmat=PB)
    # keel, carbide runner, stiffening ribs
    k.path([(-13.2, 1.15, ZW), (-11.6, .42, ZW), (-9.8, .25, ZW), (-2.6, .25, ZW)], .8, PB, h=.4, name="keel")
    k.path([(-11.0, .2, ZW), (-9.9, .09, ZW), (-3.2, .09, ZW)], .22, M.STEEL, h=.18, name="carbide")
    for s in (-1, 1):
        k.beam((-12.2, 1.15, ZW + s * .85), (-2.4, .72, ZW + s * .85), .22, .34, PB, name="rib")
    # saddle with bolt and rubber
    for s in (-1, 1):
        for e in (-1, 1):
            k.beam((XF + e * 1.5, .95, ZW + s * .62), (XF, 2.05, ZW + s * .62), .26, .8, M.DARKMETAL, name="saddle")
        k.box((XF - .7, .8, ZW + s * .62 - .14), (XF + .7, 2.2, ZW + s * .62 + .14), M.DARKMETAL, name="saddle")
    k.box((XF - 1.6, .7, ZW - .85), (XF + 1.6, 1.0, ZW + .85), M.DARKMETAL, name="saddlebase")
    k.box((XF - .6, 1.1, ZW - .5), (XF + .6, 2.2, ZW + .5), M.RUBBER, name="skirubber")
    k.cyl((XF, 1.75, ZW), "z", .36, 1.9, M.STEEL, sides=8, name="skibolt")
    # loop handle on the tip
    for s in (-1, 1):
        k.path([(-14.95, 4.1, ZW + s * .6), (-14.3, 4.7, ZW + s * .55), (-13.3, 4.2, ZW + s * .5), (-12.2, 2.5, ZW + s * .55), (-11.5, .95, ZW + s * .6)], .34, TRIM, name="loop")
    k.beam((-13.9, 4.5, ZW - .55), (-13.9, 4.5, ZW + .55), .5, .34, TRIM, name="loopbar")

    def nm(s):
        return s.replace("FL", "FR")
    for g in (low, up, ties, slo, sup, spr):
        body.mirror(g, nm)
    v.mirror(su, nm)

    # ---- animations
    def pose(d):
        r = arm_angle_x((LOW_IN[1], LOW_IN[0]), (LOW_OUT[1], LOW_OUT[0]), d)
        Q, p = rot(r, 0, 0), np.array([XF, *LOW_IN])
        dz = (Q @ np.array([0, LOW_OUT[0] - LOW_IN[0], LOW_OUT[1] - LOW_IN[1]]))[2] - (LOW_OUT[1] - LOW_IN[1])
        b = p + Q @ (v3(FS_BOT) - p)
        arm = dict(rot=(r, 0, 0))
        return {"SuspFL": dict(off=(0, d, dz)), "ArmLowFL": arm, "ArmUpFL": arm, "TieFL": arm,
                "ShockLowFL": rigid_pose(slo, FS_BOT, FS_TOP, b, FS_TOP), "ShockUpFL": rigid_pose(sup, FS_TOP, FS_BOT, FS_TOP, b),
                "SpringFL": C.shock_pose(spr, FS_TOP, FS_BOT, FS_TOP, b)}
    v.susp("suspfl", TRAVEL_F, pose)
    v.susp("suspfr", TRAVEL_F, lambda d: {nm(n): mir(t) for n, t in pose(d).items()})
    keys, rest = {}, np.array([0, 0, -RAKE])
    for fr in range(21):
        q = LOCK * (fr - 10) / 10
        t = math.radians(q)
        o = dict(off=(TIE_ARM * (math.cos(t) - 1), 0, -TIE_ARM * math.sin(t)))
        turn = dict(rot=(0, q, 0))
        keys[fr] = {"Bars": dict(rot=tuple(np.array(euler(rot(*rest) @ rot(0, q, 0))) - rest)), "SteerFL": turn, "SteerFR": turn, "TieSteerFL": o, "TieSteerFR": o}
    v.anim("steer", 21, keys)


# ------------------------------------------------------------------ crawler
def idler(g, c, r, w, h):
    """Wheel pair on one axle at +-h: rubber rim, face with lightening holes."""
    x, y = c

    def holes(k):
        q, a = np.hypot(k.P[:, 0] - x, k.P[:, 1] - y) / r, np.arctan2(k.P[:, 1] - y, k.P[:, 0] - x) / (2 * math.pi)
        return np.where((np.abs(q - .56) < .17) & ((a * 5) % 1 < .55), .28, np.where(q > .9, .5, 1.0))
    face = M.ALU.but(name="idlerface" + g.name, pattern=holes, density=7)
    g.ring(P(x, y, h), "z", r, r * .24, w, M.RUBBER, sides=12, name="rim", sym=True)
    g.cyl(P(x, y, h), "z", r * .82, w * .62, face, sides=12, name="face", sym=True)
    g.cyl(P(x, y, h), "z", r * .26, w * 1.15, M.DARKMETAL, sides=8, name="hub", sym=True)
    g.tube(P(x, y, -h), P(x, y, h), .26, M.STEEL, sides=4, name="axle")


def track(v, body):
    T = Belt
    W, p, D, F, I = 3.2, T.PITCH, T.D, T.F, T.I
    mid = np.array([(T.FX + T.IX) / 2, 0.0])
    skid, drive = v.group("Skid", P(*mid)), v.group("BeltDrive", P(*D))
    runs = T.runs(I, F)
    t1, t2 = runs[0][2], runs[1][2]
    straights = [v.group(n, P(*s), (0, 0, t)) for n, (s, e, t) in zip(("RunTop", "RunRamp"), runs)]

    def carcass(g, a, b, k=0):
        g.beam(P(*a), P(*b), 2 * W - .02 * k, .44, BELT, name="belt", ext=.1)

    def bend(g, c, r, a0, a1, n):
        an = np.radians(np.linspace(a0, a1, n + 1))
        for i in range(n):
            carcass(g, T.on(c, r, an[i]), T.on(c, r, an[i + 1]), 1 + i % 2)
    carcass(skid, (F[0], T.H), (I[0], T.H))
    for g, (s, e, t) in zip(straights, runs):
        carcass(g, s, e)
    over = 7.0                                      # the bends reach a little into the runs, so that they close at any travel
    bend(skid, I, T.RI, 0, t1 + over, 8)
    bend(skid, F, T.RF, t2 - over, 360, 3)
    bend(drive, D, T.RD, t1 - over, t2 + over, 6)

    # ---- lugs: one master, copied along the belt; each segment has a joint of its own for `track`
    ground = skid.group("LugsGround", P(*mid))
    x0, y0 = F[0], T.H
    master = []
    for z0, z1, dx in ((-3.1, -1.25, .22), (-1.0, 1.0, -.22), (1.25, 3.1, .22)):
        master += ground.box(P(x0 + dx - .2, 0, z0), P(x0 + dx + .2, .62, z1), LUG, name="lug")
    master += ground.box(P(x0 - .5, .45, -3.12), P(x0 + .5, .6, 3.12), LUG, name="lugbase")
    for z in (-2.0, 2.0):                           # drive windows with their steel clips
        master += ground.box(P(x0 - .28, .5, z - .3), P(x0 + .28, 1.12, z + .3), M.STEEL, name="clip", skip=("down", "north", "south"))
    for z in (-3.0, 3.0):
        master += ground.box(P(x0 - .24, 1.0, z - .18), P(x0 + .24, 1.24, z + .18), LUG, name="guide", skip=("down",))

    def place(g, at, ang, tag):
        """Copy of the master lug with its belt point at `at`, the belt running in direction ang (degrees)."""
        R = rot(0, 0, ang)
        for m in master:
            c = m.copy(m.name + tag)
            c.c, c.R = v3(P(*at)) + R @ (m.c - v3(P(x0, y0))), R @ m.R
            g.parts.append(c)
    for k in range(1, T.COUNT["Ground"]):
        place(ground, (x0 + k * p, y0), 0, f"g{k}")
    move = {"LugsGround": dict(off=(p, 0, 0))}
    for g, name, (s, e, t) in zip(straights, ("Top", "Ramp"), runs):
        h = g.group("Lugs" + name, P(*s), (0, 0, t))
        n = T.COUNT[name]
        for k in range(n):
            place(h, s + (e - s) * k / n, t, f"{name}{k}")
        move["Lugs" + name] = dict(off=(p, 0, 0))
    for parent, name, c, r, a0 in ((skid, "Idler", I, T.RI, 0.0), (drive, "Drive", D, T.RD, t1), (skid, "Front", F, T.RF, t2)):
        h = parent.group("Lugs" + name, P(*c))
        st = math.degrees(p / r)
        for k in range(T.COUNT[name]):
            place(h, T.on(c, r, math.radians(a0 + k * st)), a0 + k * st, f"{name}{k}")
        move["Lugs" + name] = dict(rot=(0, 0, st))
    v.anim("track", 11, {0: {n: {k: (0, 0, 0) for k in t} for n, t in move.items()}, 10: move})

    # ---- wheels
    spin = []
    inner = T.H + .22                               # inside of the belt on the ground
    bogies = [(12.3, 1.05), (17.2, 1.05), (21.9, 1.05)]
    for name, c, r, w, h in [(f"WheelBogie{k + 1}", (x, inner + r), r, .62, 2.45) for k, (x, r) in enumerate(bogies)] + [("WheelIdler", I, T.RI - .24, .7, 2.3)]:
        idler(skid.group(name, P(*c)), c, r, w, h)
        spin.append(name)
    sp = drive.group("WheelDrive", P(*D))
    spin.append("WheelDrive")
    rs = T.RD - .24
    sp.cyl(P(*D), "z", .5, 8.2, M.STEEL, sides=8, name="shaft")
    for h in (1.0, 2.5):
        sp.cyl(P(*D, h), "z", rs - .22, .4, PB, sides=12, name="sprocket", sym=True)
    sp.radial(P(*D), "z", 8, lambda g: [g.box(P(D[0] - .2, D[1] + rs - .5, z - .2), P(D[0] + .2, D[1] + rs, z + .2), PB, name="tooth") for z in (-2.5, 2.5)])
    v.spin("wheelspinrear", spin)

    # ---- slide rails with their orange wear strips, curved up at the front
    skid.beam(P(F[0] + .2, 1.95, 1.45), P(I[0] + .9, 1.95, 1.45), .42, 1.15, RAIL, name="rail", sym=True)
    skid.beam(P(F[0], 1.18, 1.45), P(I[0] + .3, 1.18, 1.45), .5, .34, HYFAX, name="hyfax", sym=True)
    an = np.radians([360, 345, 330, 314])
    for r, w, h, mat, ext in ((T.RF - 1.1, .42, 1.0, RAIL, .12), (T.RF - .4, .5, .3, HYFAX, .08)):
        pts = [T.on(F, r, t) for t in an]
        for a, b in zip(pts[:-1], pts[1:]):
            skid.beam(P(*a, 1.45), P(*b, 1.45), w, h, mat, name="railnose", sym=True, ext=ext)
    for x in (10.6, 15.0, 19.6, 24.2):
        skid.tube(P(x, 2.1, -1.5), P(x, 2.1, 1.5), .28, M.STEEL, sides=4, name="cross")
    for x, r in bogies:
        skid.beam(P(x, 2.25, 1.7), P(x, inner + r, 2.1), .4, .5, M.DARKMETAL, name="bogiebracket", sym=True)
    skid.beam(P(24.0, 2.3, 1.75), P(*I, 1.75), .36, .9, RAIL.but(name="adjuster", pattern=None), name="adjuster", sym=True)

    # ---- scissor arms and shocks between tunnel and rails
    links = []
    for name, a, b, r, h in (("SkidArmFront", (9.4, 5.7), (13.6, 2.3), .34, 2.0), ("SkidArmRear", (15.8, 5.7), (21.2, 2.3), .36, 1.95)):
        g = C.spring_group(body, name, P(*b), P(*a))
        g.tube(P(*a, h), P(*b, h - .35), r, ARM, sides=8, name="arm", sym=True)
        g.tube(P(*a, -4.0), P(*a, 4.0), .34, M.DARKMETAL, sides=8, name="armshaft")
        g.tube(P(*b, -1.3), P(*b, 1.3), .3, M.STEEL, sides=4, name="armfoot")
        links.append((g, a, b, True))
        body.box(P(a[0] - .6, a[1] - .6, 3.85), P(a[0] + .6, a[1] + .6, 4.25), M.DARKMETAL, name="armmount", sym=True)
    for name, a, b in (("SkidShockFront", (11.0, 5.5), (14.9, 2.5)), ("SkidShockRear", (18.0, 5.6), (22.6, 2.6))):
        g = C.spring_group(body, name, P(*b), P(*a))
        A_, B_ = v3(P(*a)), v3(P(*b))
        g.tube(A_, B_, .34, M.CHROME, sides=8, name="shaft")
        g.tube(A_ + (B_ - A_) * .5, B_, .5, M.DARKMETAL, sides=8, name="damper")
        C.spring(g, B_, A_, r=.85, wire=.3, turns=5, inset=.08, segs=5)
        links.append((g, a, b, False))

    # ---- travel: the skid rises by d under its middle and tilts by half the angle the body pitches, the runs follow
    def pose(d):
        th = math.degrees(math.atan(.5 * d / (mid[0] - XF)))
        Q = rot(0, 0, th)

        def new(q):
            return mid + np.array([0, d]) + (Q @ np.array([*(np.asarray(q) - mid), 0]))[:2]
        out = {"Skid": dict(rot=(0, 0, th), off=tuple(Q.T @ np.array([0, d, 0])))}
        for g, (s, e, t), (s_, e_, t_) in zip(straights, runs, T.runs(new(I), new(F))):
            k = np.linalg.norm(e_ - s_) / np.linalg.norm(e - s)
            R1 = rot(0, 0, t_) @ np.diag([k, 1, 1])
            out[g.name] = dict(rot=(0, 0, t_ - t), off=tuple(np.linalg.inv(R1) @ np.array([*(s_ - s), 0])), stretch=(k, 1, 1))
        for g, a, b, rigid in links:
            if rigid:
                out[g.name] = rigid_pose(g, P(*a), P(*b), P(*a), P(*new(b)))
            else:
                out[g.name] = C.shock_pose(g, P(*b), P(*a), P(*new(b)), P(*a))
        return out
    v.susp("susprear", TRAVEL_R, pose)
    return spin


# ------------------------------------------------------------------ the vehicle
def build():
    v = Vehicle("snowmobile")
    body = v.group("Body", (8, 0, 8))
    on, br = body.group("LightsOn", (8, 10, 8)), body.group("BrakeOn", (30, 11, 8))
    chassis(body)
    bodywork(body, on)
    seat(body)
    tail(body, on, br)
    handlebars(v)
    front(v, body)
    spin = track(v, body)
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=tuple(spin), dirt=0.2, dirt_height=7.0)
