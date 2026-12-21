"""The clunker: the starter bike. An old air-cooled twin-shock scrambler that somebody keeps alive with scrap, wire and tape.

Steering geometry, axles, wheel radius and seat are the dirt bike's (imported), so the ride and the rider's pose fit; everything
else is its own. The paint sheets use a sun-bleached palette (FADED): primary = the old colour, accent = the same bleached,
dark = where the sun never got to it, secondary = the lettering."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit.shape import Vehicle, aim, arm_angle, v3
from vkit.skin import grid, planarize, skin

from .dirtbike import FA, OFF, RA, RAKE, REST, TR, TRAVEL, UP, F, W, fbox, r2, side_text

FADED = {
    "red":    dict(primary=(172, 42, 32),  secondary=(214, 204, 176), accent=(192, 82, 62),   dark=(112, 24, 20)),
    "blue":   dict(primary=(42, 92, 152),  secondary=(214, 204, 176), accent=(92, 134, 172),  dark=(24, 52, 98)),
    "green":  dict(primary=(80, 130, 50),  secondary=(214, 204, 176), accent=(124, 158, 86),  dark=(40, 76, 28)),
    "orange": dict(primary=(208, 98, 28),  secondary=(38, 36, 36),    accent=(216, 136, 72),  dark=(134, 56, 14)),
    "yellow": dict(primary=(212, 168, 42), secondary=(42, 42, 48),    accent=(218, 192, 104), dark=(142, 104, 20)),
    "black":  dict(primary=(52, 52, 55),   secondary=(204, 194, 168), accent=(88, 86, 84),    dark=(28, 28, 31)),
}
P2, AC, DK, BK = 2, 3, 4, 6
S = 8


# ------------------------------------------------------------------ decay: rust, flaking paint, oil, spray paint
def field(P, scale, seed):
    """Blotches with ragged borders, mean 0.5."""
    return .68 * M.fbm(P, scale, seed) + .32 * M.fbm(P, scale * .28, seed + 9)


def rust_color(P, seed=0):
    t = M.smooth(M.fbm(P, 1.0, seed + 31), .30, .72)[:, None]
    u = M.vnoise(P, .35, seed + 3)[:, None]
    return (np.array([[84., 45, 27]]) * (1 - t) + np.array([[158., 88, 44]]) * t) * (.82 + .36 * u)


def nan3(n):
    return np.full((n, 3), np.nan)


def rusted(mat, amt=.4, scale=2.2, seed=0, bias=None, **kw):
    """The material with rust breaking through on about `amt` of it; bias(ctx) adds to that locally."""
    old, th = mat.pattern, .5 + (.5 - amt) * .42

    def pat(c):
        mult, over = 1.0, nan3(len(c.P))
        if old is not None:
            q = old(c)
            mult, over = q if isinstance(q, tuple) else (q, over)
        f = field(c.P, scale, seed) + (0 if bias is None else bias(c))
        m = f > th
        over = np.where(m[:, None], rust_color(c.P, seed), over)
        return np.where((f > th - .025) & ~m, .72, mult) * np.ones(len(m)), over
    d = dict(pattern=pat, reflect=None, wear=0.0)
    d.update(kw)
    return mat.but(**d)


def flaking(name, amt=.3, scale=2.6, seed=0, bias=None, gfx=None, **kw):
    """Old paint: bleached towards the sky, flaked to grey primer, bare metal and rust."""
    th = .5 + (.5 - amt) * .42

    def pat(c):
        f = field(c.P, scale, seed) + (0 if bias is None else bias(c))
        out = nan3(len(f))
        out[f > th] = (142, 138, 128)                                   # primer
        out[f > th + .022] = (120, 116, 112)                            # bare steel
        r = f > th + .040
        out[r] = rust_color(c.P, seed)[r]
        streak = M.vnoise(c.P * [1, .16, 1], .42, seed + 2) > .80       # rust running down the sides
        scratch = np.abs(M.vnoise(c.P @ [[.8, .6, 0], [-.6, .8, 0], [0, 0, 1]], 1.7, seed + 6) - .5) < .012
        return np.where(scratch & (f <= th), 1.35, 1 - .16 * (streak & (abs(c.n[1]) < .7))), out

    def graphics(c):
        s = M.fbm(c.P, 3.4, seed + 14) + .20 * c.n[1] + .035 * (c.rnd - .5)
        g = np.where(s > .60, AC, np.where(s < .36, DK, 0))
        if gfx is not None:
            q = gfx(c)
            g = np.where(q > 0, q, g)
        return g
    d = dict(name=name, pattern=pat, graphics=graphics, density=S, edge=.12, wear=0.0, grain=.035, mottle=.06)
    d.update(kw)
    return M.PAINT.but(**d)


def oily(mat, seed=0, top=9.0, amt=.5):
    """Oil weeping from the seams: dark runs that get denser downwards."""
    old = mat.pattern

    def pat(c):
        mult = 1.0 if old is None else old(c)
        over = nan3(len(c.P))
        run = M.vnoise(c.P * [1, .13, 1], .9, seed) * .7 + M.fbm(c.P, 1.6, seed + 4) * .3 + .05 * (top - c.P[:, 1])
        m = run > 1.0 - amt * .6
        over[m] = np.array([[34., 28, 22]]) * (.7 + .8 * M.vnoise(c.P[m], .5, 8))[:, None]
        return mult * np.where(run > .93 - amt * .6, .7, 1.0), over
    return mat.but(pattern=pat, reflect=None)


SCRAWL = [[(.42, 1.02), (.02, .36), (.78, .42)], [(.60, .74), (.52, -.06)],
          [(1.02, .74), (1.14, .98), (1.40, 1.0), (1.55, .80), (1.42, .50), (1.0, .03), (1.66, .08)]]


def scrawl(u, v, h, P, thick=.105, drips=True):
    """Brushed 42, u right / v up from the middle, h = height of the figures. -> bool"""
    x, y = u / h + .83, v / h + .5
    n = (M.vnoise(P, .45, 77) - .5) * .06
    d = np.full(len(x), 9.0)
    for line in SCRAWL:
        for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / L2, 0, 1)
            d = np.minimum(d, np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)) + .03 * t)
    m = d + n < thick
    if drips:
        for dx, y0, y1 in ((.30, .36, .08), (1.12, .05, -.24), (.53, 0, -.17)):
            m |= (np.abs(x - dx) < .035) & (y < y0) & (y > y1)
    return m & (M.vnoise(P, .3, 5) > .10)


def side_scrawl(x, y, h, ang=0.0):
    """The 42 on a side panel, centred at (x, y)."""
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))

    def f(c):
        d = 1.0 if c.n[2] > 0 else -1.0
        u, v = d * (c.P[:, 0] - x), c.P[:, 1] - y
        return scrawl(u * ca + v * sa, v * ca - u * sa, h, c.P) & (abs(c.n[2]) > .5)
    return f


def eat(parts, f):
    """Cuts holes or ragged edges (f(ctx) -> True = gone) into finished skin parts."""
    done = {}

    def cut(m):
        if m is None:
            return m
        if id(m) not in done:
            a = m.alpha
            done[id(m)] = m.but(alpha=(lambda c: ~f(c)) if a is None else (lambda c: np.asarray(a(c), bool) & ~f(c)))
        return done[id(m)]
    for p in parts:
        p.mat = cut(p.mat)
        p.face_mats = {k: cut(m) for k, m in p.face_mats.items()}


# ------------------------------------------------------------------ materials
IRON = rusted(M.FRAME.but(name="iron", color=(56, 56, 60), edge=.2), .34, 2.0, 3)
STEELR = rusted(M.STEEL.but(name="steelr", color=(134, 134, 134), pattern=M.brushed(0, .06)), .30, 1.8, 11)
SHEET = rusted(M.STEEL.but(name="sheet", color=(146, 147, 146), grain=.05), .27, 2.4, 23, density=6)
SCREW = M.Mat("screw", (128, 122, 114), grain=.08, edge=.2)
RUST = M.Mat("rust", (120, 66, 36), pattern=lambda c: (np.ones(len(c.P)), rust_color(c.P, 2)), edge=.18, grain=.05)
RUSTDARK = M.Mat("rustdark", (76, 48, 34), pattern=lambda c: (np.ones(len(c.P)), rust_color(c.P, 6) * .68), edge=.2, grain=.05)
REBAR = M.Mat("rebar", (112, 66, 42), density=6, edge=.12, pattern=lambda c: (np.where(((c.P @ [1., 1.3, .9]) / .42) % 1 < .36, 1.32, .88), rust_color(c.P * .6, 17)))
WELD = M.Mat("weld", (104, 98, 96), grain=.16, edge=.3, density=6)
CASE = oily(M.CASTALU.but(name="case", color=(112, 110, 105), grain=.07, mottle=.10), 1, 7.4, .5)
COVER = oily(M.CASTALU.but(name="cover", color=(138, 132, 120), grain=.05, mottle=.09), 5, 6.6, .42)
FIN = oily(M.CASTALU.but(name="fin", color=(104, 101, 96), grain=.07, mottle=.10, edge=.24), 9, 9.8, .34)
DEEP = M.ENGINE.but(name="deep", color=(44, 42, 40))
BLACKP = M.PLASTIC_BLACK.but(name="blackp", color=(46, 45, 46), dirt=1.3)
RUBBERO = M.RUBBER.but(name="oldrubber", color=(48, 46, 45), mottle=.12)
TREADA = M.TREAD.but(name="treada", color=(42, 40, 39), dirt=2.2)
TREADB = M.TREAD.but(name="treadb", color=(58, 54, 50), dirt=2.4, mottle=.12)
LEATHER = M.Mat("leather", (112, 68, 38), grain=.07, mottle=.14, edge=.18, dirt=.8, density=6)
FOAM = M.Mat("foam", (172, 144, 92), grain=.14, mottle=.12, edge=.05, dirt=.7, density=6)
WIRE = M.Mat("wire", (150, 140, 128), grain=.1, edge=.2)
CLOTH = M.Mat("cloth", (128, 44, 40), grain=.06, mottle=.12, edge=.10, density=6,
              pattern=lambda c: 1 - .28 * ((c.P[:, 1] / .5) % 1 < .3) + .35 * ((c.P[:, 0] / .7) % 1 < .16))
CANVAS = M.Mat("canvas", (112, 106, 74), grain=.07, mottle=.13, edge=.10, dirt=.9, density=5)
OLIVE = M.Mat("olive", (82, 88, 54), grain=.05, mottle=.08, edge=.2, density=8)
CREAM = M.Mat("cream", (192, 182, 150), grain=.04, mottle=.08, edge=.14, density=S)
CHAIN = M.CHAIN.but(name="chain2", color=(118, 82, 56), density=6, pattern=lambda c: np.where((c.P[:, 0] / .42) % 1 < .4, .45, 1.15))
BUCKLE = M.Mat("buckle", (146, 114, 62), grain=.09, mottle=.10, edge=.2)
SOOT = M.Mat("soot", (14, 13, 13), grain=.1, edge=0.0)


def _tape(c):
    out = nan3(len(c.P))
    out[M.fbm(c.P, .9, 41) > .63] = (112, 104, 94)                       # grime sticking to it
    return 1 + .16 * (M.vnoise(c.P * [.5, 1.6, 1], .5, 3) - .5), out


TAPE = M.Mat("tape", (168, 170, 170), pattern=_tape, grain=.04, edge=.16, density=6)


# ------------------------------------------------------------------ small helpers
def welds(g, a, b, n, size=.24):
    """A lumpy bead from a to b."""
    a, b = v3(a), v3(b)
    for k in range(n):
        q = a + (b - a) * (k + .5) / n
        s = size * (1.0 if k % 2 else .82) / 2
        g.box(q - s, q + s, WELD, rot_=(20 * k, 31 * k, 17 * k), name="weld")


def wraps(g, a, b, r, n, mat=WIRE, w=.12, sides=8, lean=.12):
    """n turns of wire or tape round the bar a -> b."""
    a, b = v3(a), v3(b)
    d = (b - a) / np.linalg.norm(b - a)
    for k in range(n):
        g.cyl(a + (b - a) * ((k + .5) / n), d + np.array([0, lean, -lean]) * (1 if k % 2 else -.6), r + .02 * (k % 2), w, mat, sides=sides, name="wrap")


def rebar(g, pts, r=.24, **kw):
    for a, b in zip(pts[:-1], pts[1:]):
        g.tube(W(*a), W(*b), r, REBAR, sides=8, ext=r * .5, name="rebar", **kw)


# ------------------------------------------------------------------ rear suspension: two shocks side by side
PIV = np.array([10.7, 6.8])
TOP, BOT, SW = np.array([17.3, 14.6]), np.array([18.05, 6.95]), 2.45


# ------------------------------------------------------------------ wheels
def wheel(g, c, width, rim_r, knobs, tread, rim, side, block, worn, hub_r=1.45, hub_w=1.7, spokes=14):
    """Laced drum-brake wheel. block: f(h, pitch, body) makes one set of tread blocks; worn {index: height left} for torn ones."""
    n = 20
    cx, cy, cz = c
    body = TR - .5
    g.ring(c, "z", body, body - rim_r, width * .80, tread, cap=side, sides=n, name="carcass", skip=("down",))
    g.ring(c, "z", body - .24, (body - rim_r) * .60, width, side, sides=n, name="sidewall", skip=("down",))
    g.ring(c, "z", rim_r + .16, .45, width * .66, rim, sides=n, name="rim")
    p = 2 * math.pi * TR / knobs
    out = g.radial(c, "z", knobs, lambda h: block(h, p, body))
    m = len(out) // knobs
    for k, left in worn.items():
        for q in out[k * m:(k + 1) * m]:
            q.c = q.c - q.R[:, 1] * q.h[1] * (1 - left)
            q.h = q.h * [1, left, 1]
    g.cyl(c, "z", hub_r, hub_w, COVER, sides=12, name="drum")
    g.cyl(c, "z", hub_r + .16, hub_w * .22, STEELR, sides=12, name="drumrib")
    g.cyl((cx, cy, cz + hub_w * .40), "z", hub_r + .2, .16, STEELR, sides=12, name="flange", sym=True)

    def spoke(h):
        for s in (-1, 1):
            h.beam((cx + s * .5, cy + hub_r + .05, cz + s * hub_w * .38), (cx - s * rim_r * .17, cy + rim_r - .15, cz + s * .12), .16, .16, STEELR, name="spoke", skip=("east", "west"))
    gone = g.radial(c, "z", spokes, spoke)[5]                            # one broke long ago
    g.parts = [q for q in g.parts if q is not gone]


def wheels(front, rear):
    def knobby(h, p, body, w=1.85):
        cx, cy, cz = W(*FA)
        h.box((cx - p * .27, cy + body - .2, cz - w * .20), (cx + p * .17, cy + TR, cz + w * .20), TREADA, name="knob", skip=("down",))
        for s in (-1, 1):
            h.box((cx + p * .30, cy + body - .6, cz + s * w * .38 - w * .15), (cx + p * .72, cy + TR - .16, cz + s * w * .38 + w * .15), TREADA, rot_=(s * 9, 0, 0), name="shoulder", skip=("down",))

    def blocky(h, p, body, w=2.5):
        """A road-trail tyre off something else: broad worn blocks in a chevron."""
        cx, cy, cz = W(*RA)
        for s in (-1, 1):
            h.box((cx - p * .30, cy + body - .2, cz + s * w * .125 - w * .11), (cx + p * .30, cy + TR - .05, cz + s * w * .125 + w * .11), TREADB, rot_=(0, s * 24, 0), name="knob", skip=("down",))
            h.box((cx + p * .06, cy + body - .75, cz + s * w * .41 - w * .10), (cx + p * .66, cy + TR - .35, cz + s * w * .41 + w * .10), TREADB, rot_=(s * 11, 0, 0), name="shoulder", skip=("down",))
    rimf = rusted(M.STEEL.but(name="rimf", color=(158, 158, 156)), .42, 1.5, 5)
    rimr = flaking("rimr", .42, 1.5, 8, density=5)
    wheel(front, W(*FA), 1.85, 4.15, 21, TREADA, rimf, RUBBERO, knobby, {3: .35, 4: .7, 11: .45, 17: .6}, hub_w=1.6, hub_r=1.4)
    wheel(rear, W(*RA), 2.5, 3.75, 14, TREADB, rimr, RUBBERO.but(name="rubberb", color=(66, 62, 57)), blocky, {2: .5, 9: .35, 10: .6}, hub_w=1.9, hub_r=1.5)
    # boots bolted over splits in the tyres
    for g, c, a, w, rr in ((front, FA, 38, .97, 4.75), (rear, RA, 205, 1.3, 4.6)):
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        for s in (-1, 1):
            q = W(c[0] + rr * ca, c[1] + rr * sa, s * w)
            g.box(q - v3((.75, .38, .07)), q + v3((.75, .38, .07)), LEATHER if g is front else TREADA, rot_=(0, 0, a - 90), name="boot")
            for t in (-.5, .5):
                k = q + v3((-sa * t, ca * t, s * .1))
                g.box(k - .12, k + .12, SCREW, rot_=(0, 0, a), name="bootbolt")
    sp = W(*RA, 1.6)

    def teeth(c):
        a = np.arctan2(c.P[:, 1] - RA[1], c.P[:, 0] - RA[0]) / (2 * math.pi) * 36 % 1
        return (np.hypot(c.P[:, 0] - RA[0], c.P[:, 1] - RA[1]) < 1.98) | (a < .5)
    rear.ring(sp, "z", 2.2, .62, .16, RUSTDARK.but(name="sprocket", density=8, alpha=teeth), sides=12, name="sprocket", skip=("up", "down"))
    rear.radial(sp, "z", 5, lambda h: h.beam(sp + v3((0, .5, 0)), sp + v3((.2, 1.7, 0)), .42, .2, IRON, up=(0, 0, 1), name="sarm"))


# ------------------------------------------------------------------ front end
LAMP = W(-2.35, 17.75)
LAMP_R = 1.62
LEG, TUBE = .35, 1.7


def _lens(on):
    def f(c):
        q = c.P - LAMP
        r = np.hypot(q[:, 1], q[:, 2]) / LAMP_R
        k = (1.06 - .30 * M.smooth(r, .2, 1.0)) * (.9 + .16 * ((q[:, 2] / .42) % 1 < .5))
        crack = (np.abs(q[:, 1] * .8 + q[:, 2] * .5 + .22 * np.sin(q[:, 2] * 5) - .25) < .05) | ((np.abs(q[:, 2] - .35 * q[:, 1] - .3) < .045) & (q[:, 1] < .3))
        return np.where(crack, .55, .64 + .4 * k if on else k)
    return f


LENS = M.LAMP.but(name="lens", pattern=_lens(False), color=(226, 220, 192), density=8, ao=.15)
LENS_ON = M.LAMP_ON.but(name="lenson", pattern=_lens(True), color=(255, 240, 196), density=8)


def headlamp(steer, on):
    bucket = rusted(M.STEEL.but(name="bucket", color=(70, 68, 68)), .40, 1.6, 33)
    steer.cyl(LAMP + v3((.95, 0, 0)), "x", LAMP_R, 1.5, bucket, sides=16, name="bucket")
    steer.cyl(LAMP + v3((1.95, 0, 0)), "x", LAMP_R * .74, .8, bucket, sides=12, name="bucket")
    steer.ring(LAMP + v3((.06, 0, 0)), "x", LAMP_R + .16, .34, .5, STEELR, sides=16, name="lampring")
    steer.cyl(LAMP + v3((.16, 0, 0)), "x", LAMP_R - .08, .3, LENS, sides=16, name="lens")
    on.cyl(LAMP + v3((-.02, 0, 0)), "x", LAMP_R - .10, .2, LENS_ON, sides=16, name="lenson")
    # tape over the crack
    for a, o in ((38, .1), (-52, -.25)):
        steer.box(LAMP + v3((-.20, o - .16, -1.42)), LAMP + v3((-.16 + .01 * (a > 0), o + .16, 1.42)), TAPE, rot_=(a, 0, 0), pivot=tuple(LAMP), name="lamptape")
    # stone guard: bent wire mesh standing off the lens
    mesh = rusted(M.BLACKMETAL.but(name="mesh", color=(74, 70, 68)), .45, 1.0, 4)
    for t in (-.88, 0, .88):
        e = math.sqrt((LAMP_R + .1) ** 2 - t * t)
        for i, (a, ot) in enumerate(((v3((0, 1, 0)), v3((0, 0, 1))), (v3((0, 0, 1)), v3((0, 1, 0))))):
            x = -.52 - .08 * i
            p = [LAMP + ot * t + a * e * f + v3((xx, 0, 0)) for f, xx in ((-1, -.1), (-.72, x), (.72, x), (1, -.1))]
            for a_, b_ in zip(p[:-1], p[1:]):
                steer.beam(a_, b_, .12, .12, mesh, name="mesh", ext=.05)
    steer.ring(LAMP + v3((-.2, 0, 0)), "x", LAMP_R + .24, .2, .18, mesh, sides=16, name="meshring")
    # brackets, and a tape bandage round the bucket
    for s in (-1, 1):
        steer.beam(LAMP + v3((1.1, 0, s * 1.6)), F(12.4, LEG + .3, s * TUBE), .16, .5, IRON, name="ear", ext=.15)
        steer.cyl(LAMP + v3((1.0, 0, s * 1.72)), "z", .26, .3, SCREW, sides=6, name="earbolt")
    steer.cyl(LAMP + v3((1.2, .02, 0)), (1, .06, .04), LAMP_R + .05, .55, TAPE, sides=16, name="bandage", caps=False)

    # hand-cut fly screen with the number
    def num(c):
        q = c.P - LAMP
        out = nan3(len(q))
        if c.n[0] < -.3:
            out[scrawl(q[:, 2] - .05, (q[:, 1] - 2.85) / math.cos(math.radians(24)), 1.35, c.P, .125, False)] = (150, 34, 26)
        return np.ones(len(q)), out
    fly = rusted(CREAM.but(name="fly", pattern=num, density=10), .20, 1.5, 53)
    V = [LAMP + v3(p) for p in ((.35, 1.62, -1.75), (.35, 1.62, 1.75), (1.35, 3.75, 1.75), (1.55, 4.05, .6), (1.42, 3.85, -1.45), (.95, 2.75, -2.05), (.95, 2.75, 2.05))]
    skin(steer, V, [(5, 0, 1, 6), (5, 6, 2, 3, 4)], fly, out=(-1, .4, 0), th=.14, ew=.14, name="fly", back=SHEET, along=(0, 0, 1), flat=False)
    for s in (-1, 1):
        steer.beam(LAMP + v3((1.2, 2.6, s * 1.2)), LAMP + v3((2.2, .9, s * 1.35)), .12, .34, IRON, up=(0, 0, 1), name="flystay")
        b = LAMP + v3((.86, 2.62, s * 1.2))
        steer.box(b - .13, b + .13, SCREW, rot_=(0, 0, -24), name="flybolt")


GAUGE = W(1.75, 19.0, .75)


def _dial(c):
    q = c.P - GAUGE
    r = np.hypot(q[:, 0], q[:, 2])
    a = np.arctan2(q[:, 0], q[:, 2])
    out = nan3(len(r))
    out[(r > .42) & (r < .6) & ((a * 12 / math.pi) % 1 < .4)] = (206, 200, 180)
    out[(np.abs(q[:, 0] * .8 + q[:, 2] * .6) < .06) & (q[:, 2] > -.1) & (r < .5)] = (196, 60, 36)
    return np.ones(len(r)), out


def _shard(m):
    def f(c):
        q = c.P - m
        y, z = q[:, 1], q[:, 2]
        k = .8 + .3 * M.smooth(z * .6 - y * .5 + .5, 0, 1.2)
        for a, b in ((.9, .2), (-.4, .1), (.2, -.15), (-1.7, .0)):
            k = np.where(np.abs(y - a * z - b) < .05, .35, k)
        return k
    return f


def _crack(x, w):
    return x + 5.68 + .28 * np.sin(w * 4.2) + .12 * np.sin(w * 11)


def _fender_gfx(c):
    x, w = c.P[:, 0], c.P[:, 2] - 8
    out = np.zeros(len(x), int)
    out[(np.abs(np.abs(w) - .62) < .17) & (x < -.2) & (M.vnoise(c.P, .7, 66) > .30)] = P2
    out[(np.abs(_crack(x, w)) < .09) & (w > -.95)] = BK
    return out


def _bite(c):
    """A corner of the fender is gone, and a notch where the crack runs out."""
    x, w = c.P[:, 0], c.P[:, 2] - 8
    n = (M.vnoise(c.P, .8, 90) - .5) * .7
    return ((x + 8.6 + n - (w - .55) * 1.5 < 0) & (w > .1)) | ((x + n < -8.6) & (w < -.75)) | (np.abs(_crack(x, w)) < (w - .9) * .5)


def front(steer, lower, gait):
    clamp = rusted(M.CASTALU.but(name="clamp", color=(92, 90, 88)), .25, 1.5, 9)
    steer.tube(F(10.45), F(13.9), .42, IRON, sides=8, name="stem")
    for s, t in ((10.95, .5), (13.1, .42)):
        fbox(steer, (s - t / 2, s + t / 2), (-.45, .55), (-1.25, 1.25), clamp, name="clamp")
        steer.cyl(F(s, LEG, TUBE), UP, .74, t - .04, clamp, sides=8, name="clampeye", sym=True)
        fbox(steer, (s - .09, s + .09), (-.44, -.30), (TUBE - .25, TUBE + .45), SCREW, name="pinch", sym=True)
    steer.cyl(F(13.5), UP, .5, .3, SCREW, sides=8, name="stemnut")
    stan = rusted(M.CHROME.but(name="stanchion", color=(176, 178, 180)), .22, 1.0, 15)
    steer.tube(F(4.4, LEG, TUBE), F(13.45, LEG, TUBE), .40, stan, sides=8, name="stanchion", sym=True)
    lower.tube(F(4.6, LEG, TUBE), F(9.0, LEG, TUBE), .37, stan, sides=8, name="stanchion", sym=True)      # bridges the gap when the fork is fully out
    steer.cyl(F(13.5, LEG, TUBE), UP, .44, .24, SCREW, sides=8, name="forkcap", sym=True)
    # sliders: cast, round, with a clamped axle
    sl = oily(M.CASTALU.but(name="slider", color=(124, 121, 114), mottle=.1), 13, 6, .3)
    lower.tube(F(-.2, LEG, TUBE), F(4.7, LEG, TUBE), .56, sl, sides=8, name="slider", sym=True)
    lower.cyl(F(4.75, LEG, TUBE), UP, .66, .4, IRON, sides=8, name="collar", sym=True)
    fbox(lower, (-.6, .65), (LEG - .4, OFF + .5), (TUBE - .4, TUBE + .4), sl, name="lug", sym=True)
    fbox(lower, (2.6, 3.0), (LEG - .8, LEG - .45), (TUBE - .3, TUBE + .3), sl, name="boss", sym=True)
    lower.cyl(F(0, OFF, 0), "z", .28, 4.5, SCREW, sides=8, name="axle")
    lower.cyl(F(0, OFF, 2.2), "z", .46, .28, SCREW, sides=8, name="axlenut", sym=True)
    # brake plate, arm, torque arm of rebar, cable
    lower.cyl(F(0, OFF, -.98), "z", 1.36, .14, CASE, sides=12, name="brakeplate")
    lower.beam(F(.5, OFF - .7, -1.12), F(1.0, OFF - 2.0, -1.12), .14, .3, STEELR, name="brakearm", ext=.1)
    lower.beam(F(-.1, OFF - .9, -1.1), F(1.6, LEG - .3, -1.4), .16, .34, REBAR, name="torquearm")
    # bellows. Left: complete. Right: torn, the rest is tape
    for side, n in ((1, 7), (-1, 3)):
        for k in range(n):
            s = 10.45 - k * .87
            gait.cyl(F(s, LEG, side * TUBE), UP, .80, .42, RUBBERO, sides=8, name="bellow")
            gait.cyl(F(s - .42, LEG, side * TUBE), UP, .60, .5, RUBBERO, sides=8, name="bellow", caps=False)
    gait.cyl(F(7.6, LEG, -TUBE), UP + v3((.1, 0, .05)), .72, .8, TAPE, sides=8, name="tape", caps=False)
    gait.cyl(F(6.95, LEG, -TUBE), UP + v3((-.1, 0, .1)), .66, .8, TAPE, sides=8, name="tape", caps=False)
    # rag tied round the left tube, its ends hanging out
    steer.cyl(F(12.1, LEG, TUBE), UP + v3((0, .0, .14)), .62, .7, CLOTH, sides=8, name="rag")
    steer.box(F(12.1, LEG - .1, TUBE + .55) - .3, F(12.1, LEG - .1, TUBE + .55) + .3, CLOTH, rot_=(20, 30, 10), name="knot")
    steer.path([F(12.0, LEG - .2, TUBE + .7), F(11.2, LEG - .6, TUBE + 1.0), F(10.1, LEG - .75, TUBE + .95)], .5, CLOTH, h=.1, name="ragend")
    steer.path([F(12.0, LEG + .1, TUBE + .7), F(11.1, LEG + .1, TUBE + 1.1), F(10.4, LEG - .05, TUBE + 1.3)], .42, CLOTH, h=.1, name="ragend")

    # ---- bars: braced, the right end bent in a fall
    bar = rusted(M.DARKMETAL.but(name="bar", color=(108, 104, 100), edge=.24), .34, 1.4, 19)
    for p in ([(3.15, 18.0, 0), (3.15, 18.0, 1.0), (3.75, 18.95, 2.2), (4.22, 18.80, 2.9)],
              [(3.15, 18.0, 0), (3.15, 18.0, -1.0), (3.80, 19.05, -2.15), (4.35, 18.95, -2.9)]):
        steer.path([W(*q) for q in p], .44, bar, round_=True, name="bar")
    steer.tube(W(3.55, 18.72, 1.75), W(3.6, 18.78, -1.75), .17, bar, sides=8, name="crossbar")
    wraps(steer, W(3.56, 18.73, .95), W(3.58, 18.76, -.6), .30, 4, TAPE, w=.42)
    lg = W(4.22, 18.80, 2.85), W(4.85, 18.45, 6.0)
    rg = W(4.35, 18.95, -2.85), W(5.05, 17.75, -5.75)
    steer.tube(*lg, .35, M.GRIP, sides=8, name="grip", cap=RUBBERO)
    steer.cyl(lg[0], lg[1] - lg[0], .52, .2, RUBBERO, sides=8, name="flange")
    d = (rg[1] - rg[0]) / np.linalg.norm(rg[1] - rg[0])
    steer.tube(*rg, .27, bar, sides=8, name="barend", cap=RUST)
    thong = LEATHER.but(name="wound", color=(150, 104, 62), pattern=lambda c: np.where(((c.P[:, 2] + .3 * c.P[:, 1]) / .36) % 1 < .3, .6, 1.12))
    steer.tube(rg[0] + d * .45, rg[1] - d * .35, .39, thong, sides=8, name="oddgrip")       # leather thong instead of rubber
    steer.path([rg[1] - d * .4 + v3((0, -.2, 0)), rg[1] - d * .3 + v3((.1, -1.1, -.1)), rg[1] - d * .5 + v3((0, -1.8, 0))], .13, thong, name="thong")
    for w in (-.7, .7):
        fbox(steer, (13.3, 14.6), (-.55, .10), (w - .25, w + .25), clamp, name="mount")
        steer.box(W(3.15, 18.28, w) - v3((.3, .1, .25)), W(3.15, 18.28, w) + v3((.3, .1, .25)), clamp, rot_=REST, name="mountcap")
    # levers: a whole one left, a stump right
    steer.beam(W(3.95, 18.85, 2.75), W(4.2, 18.8, 3.1), .5, .46, M.BLACKMETAL, name="perch")
    steer.path([W(3.5, 18.65, 3.15), W(3.6, 18.45, 4.3), W(3.85, 18.35, 5.5)], .2, STEELR, h=.26, name="lever")
    steer.beam(W(4.05, 18.95, -2.75), W(4.4, 18.85, -3.15), .5, .46, M.BLACKMETAL, name="perch")
    steer.path([W(3.72, 18.8, -3.1), W(3.85, 18.45, -3.95)], .2, STEELR, h=.26, name="lever")
    steer.cyl(W(3.86, 18.43, -4.0), (.1, -.35, -.9), .19, .5, TAPE, sides=8, name="levertape")
    # cables, wires
    steer.path([W(3.5, 18.7, 3.0), W(2.2, 19.3, 2.3), W(1.0, 18.9, 1.0), F(12.0, -.5, .8), F(11.3, -.6, .8)], .15, M.RUBBER, name="cable")
    steer.path([W(3.72, 18.8, -3.0), W(2.0, 19.5, -2.5), W(.6, 18.7, -2.1), F(10.2, 1.2, -2.5)], .15, M.RUBBER, name="cable")
    for col, w, dy in (((176, 40, 32), .35, 0), ((196, 160, 44), -.1, .25), ((44, 70, 120), .1, -.3)):
        steer.path([LAMP + v3((2.3, .2 + dy * .5, w)), LAMP + v3((3.1, .5 + dy, w * 2.2)), F(12.2, .55, w * 1.6), F(11.0, -.8, w)], .13, M.Mat("lead%d" % col[0], col, grain=.05, edge=.1), name="lead")
    # speedometer: glass gone, needle stuck
    dial = M.Mat("dial", (40, 40, 42), density=10, edge=0, pattern=_dial)
    steer.cyl(GAUGE, (-.35, 1, 0), .72, .7, rusted(M.STEEL.but(name="gaugecup", color=(120, 118, 114)), .4, .8, 2), cap=dial, sides=12, name="gauge")
    steer.beam(GAUGE - v3((-.1, .3, 0)), F(13.2, .5, .5), .2, .3, IRON, name="gaugestay")
    # a round mirror, cracked, on a bent stalk
    steer.path([W(4.1, 19.0, 2.95), W(3.95, 19.9, 3.6), W(4.1, 20.35, 4.5)], .18, bar, name="stalk")
    m = W(4.15, 20.7, 5.0)
    steer.cyl(m, (1, .05, -.18), .82, .22, IRON, sides=12, name="mirror")
    steer.cyl(m + v3((.10, 0, -.02)), (1, .05, -.18), .69, .14, M.MIRROR.but(name="crackmirror", density=8, reflect="medium", pattern=_shard(m)), sides=12, name="mirrorglass")

    # ---- front fender: old plastic, cracked across and laced with wire
    st = [(1.85, 13.8, .9, .1), (.6, 14.98, 1.2, .2), (-1.5, 15.7, 1.6, .65), (-4.3, 15.88, 1.85, .9), (-7.0, 15.42, 1.75, .85), (-9.2, 14.25, 1.25, .5)]
    V = []
    for x, y, w, dr in st:
        V += [W(x, y - dr, -w), W(x, y, -w * .5), W(x, y, w * .5), W(x, y - dr, w)]
    fend = flaking("ffender", .17, 2.2, 61, gfx=_fender_gfx, grain=.03)
    eat(skin(steer, V, grid(len(st), 4), fend, out=(0, 1, 0), th=.2, ew=.2, name="ffender", back=M.PAINT_DARK.but(density=5)), _bite)
    for x, w in ((-5.55, .95), (-5.75, .45), (-5.6, -.05), (-5.85, -.55)):        # wire stitches over the crack
        a, b = x - .42, x + .42
        y = [np.interp(t, [q[0] for q in st[::-1]], [q[1] for q in st[::-1]]) + .02 for t in (a, b)]
        steer.beam(W(a, y[0], w - .06), W(b, y[1], w + .06), .10, .12, WIRE, name="stitch")
    steer.beam(W(-3.9, 15.90, -.62), W(-1.75, 15.69, -.35), .7, .08, TAPE, name="fendertape")
    for w in (-.45, .45):
        steer.box(W(-.35, 15.27, w) - .16, W(-.35, 15.27, w) + .16, SCREW, rot_=(0, 0, 30), name="fbolt")


# ------------------------------------------------------------------ engine: a big finned single
CYL = dict(rot_=(0, 0, 9), pivot=(7.1, 7.4, 8))


def cq(x, y, w=0.0):
    """Point in the cylinder's axes: x along the fins, y up from the pivot (7.1, 7.4)."""
    a = np.array([7.1, 7.4]) + r2(9) @ np.array([x, y])
    return W(a[0], a[1], w)


def _cover_l(c):
    """FALX cast into the cover, half worn off, and a scrape."""
    q = c.P - W(6.5, 5.9)
    r = np.hypot(q[:, 0], q[:, 1])
    k = np.where((r > 1.22) & (r < 1.34), .72, 1.0)
    k = np.where(side_text("FALX", 6.5, 6.0, .065, 0)(c), .5, k)
    return np.where(np.abs(q[:, 1] + .55 - .35 * q[:, 0] + .1 * np.sin(q[:, 0] * 6)) < .07, 1.35, k)


def _can(c):
    x = c.P[:, 0]
    a = np.arctan2(c.P[:, 1] - 11.85, c.P[:, 2] - 8) * 1.35
    holes = (np.hypot((x / .52) % 1 - .5, ((a / .52 + .5 * (np.floor(x / .52) % 2)) % 1) - .5) < .26) & (np.abs(x - 12.25) < .78) & (abs(c.n[0]) < .5)
    return np.where(holes, .16, 1 - .12 * ((x / .32) % 1 < .4))


def engine(g):
    g.box(W(4.9, 4.0, -1.6), W(10.6, 7.3, 1.6), CASE, name="case")
    g.box(W(9.2, 6.2, -1.4), W(11.0, 8.2, 1.4), CASE, name="gearcase", rot_=(0, 0, 8))
    g.cyl(W(6.5, 5.9), "z", 2.15, 3.5, CASE, sides=16, name="crankcase")
    g.box(W(7.0, 3.92, -1.72), W(7.2, 7.4, 1.72), RUSTDARK, name="seam")
    # left: round generator cover, front sprocket, shifter
    g.cyl(W(6.5, 5.9, 1.95), "z", 1.75, .7, COVER, sides=16, name="cover", cap=oily(M.CASTALU.but(name="covercap", color=(138, 132, 120), density=8, pattern=_cover_l), 5, 6.6, .42))
    g.radial(W(6.5, 5.9, 2.28), "z", 5, lambda h: h.box(W(6.38, 7.32, 2.2), W(6.62, 7.56, 2.42), SCREW, name="cbolt"), start=20)
    g.cyl(W(9.5, 6.95, 1.6), "z", .66, .14, RUSTDARK, sides=12, name="frontsprocket")
    g.path([W(8.6, 4.9, 1.6), W(8.6, 4.9, 2.4), W(7.7, 5.05, 2.6), W(6.9, 5.25, 2.9)], .26, STEELR, name="shifter")
    g.cyl(W(6.9, 5.25, 3.25), "z", .24, .75, TAPE, sides=8, name="shifttip")
    # right: clutch cover, patched with a riveted plate, kick starter
    g.cyl(W(8.6, 6.0, -1.9), "z", 1.8, .8, COVER, sides=16, name="cover")
    g.box(W(5.4, 4.5, -2.15), W(8.6, 7.4, -1.6), COVER, name="cover", rot_=(0, 0, -3))
    g.cyl(W(6.2, 6.0, -2.0), "z", 1.35, .6, COVER, sides=16, name="cover")
    g.box(W(5.4, 5.3, -2.42), W(7.1, 6.8, -2.28), SHEET, name="patch", rot_=(0, 0, 14))
    for x, y in ((5.6, 5.4), (6.85, 5.7), (5.45, 6.4), (6.7, 6.72)):
        g.box(W(x, y, -2.5) - .1, W(x, y, -2.5) + .1, SCREW, name="rivet")
    g.radial(W(8.6, 6.0, -2.26), "z", 6, lambda h: h.box(W(8.48, 7.45, -2.4), W(8.72, 7.69, -2.2), SCREW, name="cbolt"), start=15)
    g.cyl(W(9.7, 7.3, -1.95), "z", .42, 1.0, STEELR, sides=8, name="kickboss")
    g.path([W(9.7, 7.3, -2.35), W(10.2, 8.6, -2.6), W(9.9, 10.0, -2.75)], .3, STEELR, name="kicker")
    g.box(W(9.55, 9.95, -3.95), W(10.2, 10.35, -2.6), RUBBERO, name="kicktip", rot_=(0, 0, -12))
    # barrel and head with real fins, some chipped
    g.box(W(5.6, 7.36, -1.35), W(8.6, 12.0, 1.35), DEEP, name="barrel", **CYL)
    g.box(W(5.3, 7.3, -1.6), W(8.9, 7.7, 1.6), CASE, name="base", **CYL)
    for k in range(6):
        y = 8.0 + k * .5
        g.box(W(5.05, y, -1.85), W(9.15, y + .20, 1.85), FIN, name="fin", **CYL)
    g.box(W(5.35, 10.95, -1.6), W(8.85, 11.1, 1.6), RUSTDARK, name="gasket", **CYL)
    for k in range(4):
        y = 11.2 + k * .42
        e = .16 * (k % 2)
        g.box(W(4.85 + e, y, -2.0), W(9.2 - e, y + .20, 2.0 - (.35 if k == 2 else 0)), FIN, name="headfin", **CYL)
    g.box(W(5.6, 12.0, -1.45), W(8.5, 13.0, 1.45), COVER, name="rocker", **CYL)
    for x in (6.0, 8.1):
        g.cyl(cq(x - 7.1, 12.75 - 7.4), "z", .5, 3.1, COVER, sides=8, name="rockershaft")
    for x in (5.9, 8.25):
        for w in (-1.62, 1.62):
            q = cq(x - 7.1, 12.62 - 7.4, w)
            g.box(q - .14, q + .14, SCREW, rot_=(0, 0, 9), name="headnut")
    g.cyl(cq(-1.1, 4.4, 1.85), (-.4, .2, 1), .24, 1.1, CREAM, sides=8, name="plug")
    g.path([cq(-1.35, 4.5, 2.35), cq(-1.7, 5.3, 2.55), W(4.8, 14.0, 1.7), W(5.6, 14.3, 1.0)], .2, M.Mat("plugwire", (150, 44, 30), grain=.06), name="plugwire")
    # carburettor, a tin can with holes for a filter, fuel line with a tap
    g.tube(cq(1.4, 4.2), W(9.9, 11.6), .55, RUBBERO, sides=8, name="intake")
    g.box(W(9.5, 10.7, -.75), W(11.0, 12.5, .75), CASE, name="carb", rot_=(0, 0, 6))
    g.cyl(W(10.25, 10.4), "y", .62, .9, COVER, sides=8, name="floatbowl")
    g.cyl(W(10.2, 12.7), "y", .5, .5, M.BRASS, sides=8, name="carbtop")
    g.cyl(W(12.25, 11.85), (1, .1, 0), 1.35, 1.7, rusted(M.STEEL.but(name="can", color=(168, 166, 160), density=8, pattern=_can), .22, 1.1, 71), sides=16, name="can")
    g.cyl(W(11.25, 11.75), (1, .1, 0), .82, .5, TAPE, sides=8, name="cantape")
    for x in (-.9, .9):
        g.cyl(W(12.25 + x, 11.85 + x * .1), (1, .1, 0), 1.42, .14, STEELR, sides=16, name="canrim")
    g.path([W(9.2, 13.8, 1.3), W(9.6, 12.9, 1.55), W(9.9, 11.8, 1.3), W(10.1, 11.0, .7)], .24, M.Mat("fuelhose", (176, 128, 52), grain=.05, edge=.2, dirt=.6), name="fuelhose")
    g.cyl(W(9.35, 13.4, 1.42), (.3, -.8, .1), .26, .5, M.BRASS, sides=8, name="tap")


# ------------------------------------------------------------------ exhaust
PW = -4.05
PIPE = [(5.35, 11.35, -1.0), (4.45, 11.3, -1.7), (4.05, 10.75, -2.5), (4.1, 9.9, -3.05), (4.75, 9.2, -3.35), (6.1, 9.1, -3.5), (8.2, 9.75, -3.6), (10.6, 10.55, -3.7), (13.2, 11.4, -3.95)]
P0, P9 = (12.9, 11.3, PW), (23.7, 14.1, PW)


def exhaust(g):
    pts = [W(*p) for p in PIPE]
    acc = np.concatenate([[0], np.cumsum([np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:])])])

    def wrap(c):
        """Fibreglass bandage: overlapping turns, scorched towards the head."""
        P, best, along = c.P, np.full(len(c.P), 1e9), np.zeros(len(c.P))
        for a, b, s in zip(pts[:-1], pts[1:], acc):
            d = b - a
            t = np.clip((P - a) @ d / (d @ d), 0, 1)
            e = np.linalg.norm(P - a - t[:, None] * d, axis=1)
            along = np.where(e < best, s + t * np.linalg.norm(d), along)
            best = np.minimum(best, e)
        ph = ((along + .28 * (P[:, 1] - 10 + P[:, 2] * .3)) / .62) % 1
        k = np.where(ph < .16, .50, 1.10 - .22 * ph)
        hot = M.smooth(along, 5.5, 0)[:, None] * .55 + .42 * (M.fbm(P, 1.3, 12) > .58)[:, None]
        col = np.array([[172., 158, 128]]) * (1 - hot) + np.array([[78., 58, 44]]) * hot
        return k, np.where((M.fbm(P, 1.0, 44) > .665)[:, None], rust_color(P, 4) * .8, col)
    WRAP = M.Mat("wrap", (172, 158, 128), pattern=wrap, grain=.07, edge=.06, density=6, dirt=.7)
    for a, b in zip(pts[:-1], pts[1:]):
        g.cyl((a + b) / 2, b - a, .56, np.linalg.norm(b - a) + .22, WRAP, sides=8, name="pipe", caps=False)
    g.cyl((pts[0] + pts[1]) / 2 + v3((.15, 0, .1)), pts[1] - pts[0], .74, .24, RUST, sides=8, name="flange")
    for k in (2.6, 7.1, 11.6):                                          # wire holding the wrap
        i = min(int(np.searchsorted(acc, k)) - 1, len(pts) - 2)
        d = (pts[i + 1] - pts[i]) / np.linalg.norm(pts[i + 1] - pts[i])
        q = pts[i] + d * (k - acc[i])
        wraps(g, q - d * .2, q + d * .2, .66, 2)
    e = pts[5]
    g.path([e + v3((.4, -.4, -.3)), e + v3((.9, -1.3, -.55)), e + v3((.7, -2.0, -.4))], .42, WRAP, h=.08, name="loose")
    # straight pipe: rusty tube with holes, soot, slash cut
    a, b = W(*P0), W(*P9)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    up = np.cross(np.array([0, 0, 1.0]), d)
    holes = [(3.2, .9), (3.75, .35), (4.5, 1.1), (6.4, .2), (7.0, .75), (7.6, -.15), (8.3, .55), (9.3, 1.0), (9.0, -.3)]

    def pipe(c):
        q = c.P - a
        s = q @ d
        t = np.arctan2(q @ up, -q[:, 2]) * .8                           # round the outside, from its middle
        n = M.fbm(c.P, 1.0, 3)
        blue = M.smooth(M.fbm(c.P, 2.2, 28), .50, .66)[:, None] * .55
        col = rust_color(c.P, 8) * (1 - blue) + np.array([[104., 100, 112]]) * blue
        hd, trail = np.full(len(s), 9.0), np.zeros(len(s))
        for hs, ht in holes:
            hd = np.minimum(hd, np.hypot(s - hs, t - ht) + (n - .5) * .3)
            trail = np.maximum(trail, (s > hs) * np.exp(-((t - ht - .05 * (s - hs)) / .22) ** 2) * np.exp(-(s - hs) / 1.3))
        soot = np.clip(np.maximum(trail, M.smooth(s, L - 2.4, L - .1) * (.55 + .9 * n)), 0, 1)[:, None] * .86
        col = col * (1 - soot) + np.array([[22., 20, 19]]) * soot
        col = np.where((hd < .30)[:, None], np.array([[168., 96, 48]]), col)
        return np.ones(len(s)), np.where((hd < .20)[:, None], np.array([[8., 7, 7]]), col)
    BIG = M.Mat("bigpipe", (120, 80, 54), pattern=pipe, grain=.06, edge=.08, density=8)
    g.cyl(a + d * .15, d, .66, .9, STEELR, sides=12, name="collar")
    g.cyl((a + b) / 2, d, .74, L - .7, BIG, sides=12, name="silencer", cap=SOOT)
    wraps(g, a + d * .75, a + d * 1.35, .86, 2, TAPE.but(name="exhaustfoil", color=(150, 150, 150)), w=.36, sides=12)
    # slash-cut tail: staves sticking out round the opening, longer at the top
    for k in range(12):
        t = math.radians(30 * k)
        o = up * math.cos(t) + np.cross(d, up) * math.sin(t)
        g.beam(b - d * .5 + o * .67, b + d * (.05 + .38 * math.cos(t)) + o * .67, .39, .12, BIG, up=o, name="slash")
    # clamps, a coat-hanger stay, the shield of drilled plate
    for q in (2.0, 5.55, 9.9):
        g.cyl(a + d * q, d, .84, .26, STEELR, sides=12, name="band")
        g.box(a + d * q + up * .9 - .17, a + d * q + up * .9 + .17, SCREW, rot_=(0, 0, 14), name="bandbolt")
    g.beam(a + d * 5.55 + up * .8, W(18.0, 15.0, -1.7), .4, .14, IRON, up=(1, 0, 0), name="hanger")
    q = a + d * 9.9
    g.path([q + up * .8, q + up * 1.6 + v3((0, 0, .5)), W(22.6, 16.0, -2.15)], .14, WIRE, name="hangwire")

    def drilled(c):
        s, t = c.st[:, 0], c.st[:, 1]
        return np.where((np.abs(s / .75 % 1 - .5) < .26) & (np.abs((t + .02) / .575 % 1 - .5) < .30) & (abs(c.n[2]) > .5), .18, 1.0)
    sh = rusted(M.STEEL.but(name="shield", color=(134, 134, 132), pattern=drilled, density=8), .3, 1.6, 14)
    p, q = pts[6] + v3((.1, .02, -.72)), pts[8] + v3((-.35, .02, -.78))
    g.beam(p, q, .12, 1.15, sh, name="shield")
    for t in (.12, .88):
        g.box(p + (q - p) * t - .15, p + (q - p) * t + .15, SCREW, name="shieldbolt")


# ------------------------------------------------------------------ frame
def frame(g):
    g.tube(F(11.35), F(12.8), .72, IRON, sides=12, name="headtube")
    g.tube(W(2.0, 15.6), W(4.6, 14.5), .45, IRON, sides=8, name="backbone", ext=.1)
    g.tube(W(4.5, 14.5), W(11.4, 14.35), .42, IRON, sides=8, name="backbone", ext=.1)
    for a, b in (((2.1, 15.3), (3.7, 11.2)), ((3.7, 11.2), (4.1, 9.6)), ((4.1, 9.6), (4.3, 8.1))):
        g.tube(W(*a), W(*b), .44, IRON, sides=8, name="downtube", ext=.1)
    g.box(W(2.2, 13.2, -.12), W(4.2, 15.2, .12), IRON, rot_=(0, 0, -22), name="gusset")
    welds(g, W(1.9, 15.1, .62), W(2.7, 14.9, .5), 4)
    g.path([W(4.2, 8.3, .2), W(4.45, 6.6, 1.0), W(4.6, 4.3, 1.25), W(5.4, 3.55, 1.35), W(10.4, 3.55, 1.45), W(11.1, 4.4, 1.7), W(11.0, 9.2, 1.8), W(11.4, 14.2, 1.55)], .62, IRON, round_=True, sym=True, name="cradle")
    g.box(W(9.95, 5.5, 1.5), W(11.9, 8.4, 1.88), IRON, name="pivotplate", sym=True)
    g.cyl(W(*PIV), "z", .32, 4.9, SCREW, sides=8, name="pivotbolt")
    g.cyl(W(*PIV, 2.4), "z", .55, .3, SCREW, sides=8, name="pivotnut", sym=True)
    g.tube(W(2.60, 14.00), W(3.03, 12.90), .57, RUSTDARK, sides=8, name="sleeve")             # a repaired crack
    # rear loop
    g.tube(W(11.2, 14.35, 1.55), W(23.0, 15.35, 1.6), .30, IRON, sides=8, sym=True, name="rail")
    g.tube(W(11.2, 8.2, 1.85), W(16.6, 14.6, 1.7), .28, IRON, sides=8, sym=True, name="strut")
    g.beam(W(11.6, 14.35, -1.6), W(11.6, 14.35, 1.6), .5, .4, IRON, name="cross")
    g.beam(W(TOP[0], 15.6, -1.6), W(TOP[0], 15.6, 1.6), .5, .35, IRON, name="cross")
    g.cyl(W(*TOP, 2.25), "z", .24, 1.4, SCREW, sides=8, name="shockbolt", sym=True)
    g.box(W(TOP[0] - .4, TOP[1] - .35, 1.4), W(TOP[0] + .4, TOP[1] + .5, 1.8), IRON, name="shocktab", sym=True)
    # belly plate: hammered sheet with holes
    belly = rusted(M.STEEL.but(name="belly", color=(110, 110, 110), grain=.07, mottle=.12, density=5), .44, 1.8, 37)
    bp = skin(g, [W(x, y, s * w) for x, y, w in ((3.75, 6.6, .95), (4.05, 4.1, 1.5), (5.3, 3.05, 1.7), (9.7, 3.05, 1.7)) for s in (-1, 1)], grid(4, 2), belly, out=(-.5, -1, 0), th=.16, rim=False, name="belly")
    eat(bp, lambda c: ((np.hypot(c.P[:, 0] - 4.8, c.P[:, 2] - 8.6) < .3) & (c.P[:, 1] < 4.4)) | (np.hypot(c.P[:, 1] - 5.4, c.P[:, 2] - 7.65) < .3))
    skin(g, [W(5.3, 3.05, 1.7), W(9.7, 3.05, 1.7), W(9.5, 4.0, 1.95), W(5.0, 4.4, 1.95)], [(0, 1, 2, 3)], belly, out=(0, -.3, 1), th=.16, ew=.16, sym=True, name="bellyside")
    # rebar crash bars; the right one has been pushed in and cut short
    rebar(g, [(3.8, 10.9, .4), (3.8, 9.8, 2.4), (3.95, 7.4, 3.3), (4.35, 5.5, 2.8), (4.9, 4.0, 1.4)])
    rebar(g, [(4.5, 7.6, -1.0), (4.0, 7.2, -2.4), (4.2, 5.7, -2.7), (4.9, 4.0, -1.4)])
    welds(g, W(3.6, 11.2, .45), W(3.95, 10.5, .45), 3, .28)
    # pegs: left folding steel, right a rebar stump in a piece of hose
    g.box(W(10.7, 5.0, 1.9), W(12.1, 5.9, 2.6), IRON, name="pegbracket", sym=True)
    for x in (10.75, 11.85):
        g.box(W(x, 5.45, 2.55), W(x + .22, 5.85, 5.4), STEELR, name="peg")
    for w in (3.4, 4.3, 5.2):
        g.box(W(10.78, 5.5, w), W(12.03, 5.92, w + .2), STEELR, name="peg")
    g.tube(W(11.4, 5.65, -2.4), W(11.4, 5.65, -5.4), .30, REBAR, sides=8, name="peg")
    g.cyl(W(11.4, 5.65, -4.2), "z", .46, 1.9, RUBBERO, sides=8, name="pegtube")
    welds(g, W(11.1, 5.95, -2.62), W(11.7, 5.95, -2.62), 3)
    # brake pedal (right), side stand (left, folded)
    g.path([W(11.0, 4.8, -2.3), W(9.4, 4.4, -2.75), W(8.0, 4.7, -3.0)], .24, STEELR, h=.4, name="brakepedal")
    g.box(W(7.4, 4.65, -3.45), W(8.1, 4.95, -2.8), STEELR, name="pedaltip")
    g.path([W(10.4, 4.0, 1.9), W(14.6, 3.7, 2.5), W(16.4, 3.8, 2.6)], .34, IRON, round_=True, name="stand")
    g.box(W(16.0, 3.5, 2.3), W(17.2, 3.75, 3.0), IRON, name="standfoot")
    # inner mudguard: rubber sheet
    cx, cy, R = 19.15, 9.6, 5.95
    arc = [(cx - R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a))) for a in (0, 22, 44, 66, 84)]
    skin(g, [W(x, y, w) for x, y in arc for w in (-1.4, 1.4)], grid(len(arc), 2), BLACKP, out=lambda c: (c[0] - cx, c[1] - cy, 0), th=.14, rim=False, name="mudflap", along=(0, 1, 0))
    # loom taped to the frame
    g.path([W(4.9, 14.0, -.8), W(8.5, 13.7, -.8), W(11.0, 13.6, -1.7), W(13.6, 13.9, -1.75)], .22, M.RUBBER, name="loom")
    for x in (6.4, 9.6):
        g.cyl(W(x, 13.85, -.8), "x", .24, .5, TAPE, sides=8, name="loomtape")


# ------------------------------------------------------------------ tank, seat, panels
TANK = [[(3.7, 16.65, 0), (3.7, 16.45, 1.0), (3.6, 15.45, 1.75), (3.7, 14.3, 1.4)],
        [(5.0, 17.45, 0), (5.0, 17.10, 1.6), (4.8, 15.75, 2.95), (4.9, 13.95, 2.4)],
        [(7.0, 17.40, 0), (7.0, 17.00, 1.65), (7.0, 15.50, 3.05), (7.0, 13.75, 2.5)],
        [(9.0, 16.90, 0), (9.0, 16.55, 1.35), (9.1, 15.20, 2.45), (9.0, 13.95, 2.0)],
        [(10.8, 16.20, 0), (10.8, 16.00, .95), (10.9, 15.15, 1.6), (10.8, 14.4, 1.35)]]


def tank(g):
    rows = [[(x, y, -w) for x, y, w in r[:0:-1]] + list(r) for r in TANK]           # right low ... centre ... left low
    V = np.array([W(*p) for r in rows for p in r])
    V[2 * 7 + 1] += (.2, -.1, .75)                                       # dent in the right flank
    fs = grid(5, 7)                                                      # facet r * 6 + c
    V = planarize(V, fs, 120)
    low = [r * 6 + 5 for r in (1, 2, 3)]                                 # the strip that rusted out, replaced

    def bias(c):
        return .09 * M.smooth(-c.P[:, 1], -15.4, -13.9) + .05 * M.smooth(c.P[:, 1], 16.9, 17.5) - .035 * (np.hypot((c.P[:, 0] - 6.75) / 2.4, c.P[:, 1] - 16.2) < 1)
    word = side_text("FALX", 6.75, 16.18, .138, .2, ang=-3)
    paint = flaking("tank", .36, 2.6, 0, bias=bias, gfx=lambda c: np.where(word(c), P2, 0), asym=True)

    def out(c):
        return 0, c[1] - 15.0, (c[2] - 8) * 1.3
    skin(g, V, [f for k, f in enumerate(fs) if k not in low], paint, out=out, name="tank", back=False, flat=False)
    patch = rusted(CREAM.but(name="patchpanel", pattern=lambda c: np.where(np.abs(c.P[:, 1] - 14.35) < .10, .62, 1.0)), .30, 1.7, 81, bias=lambda c: .07 * M.smooth(-c.P[:, 1], -14.6, -13.8))
    V2 = V + np.array([0, -.02, .10]) * (V[:, 2:] > 8)
    skin(g, V2, [fs[k] for k in low], patch, out=out, name="patch", back=False, flat=False, rimmat=RUSTDARK)
    row = [V2[r * 7 + 5] for r in (1, 2, 3, 4)]
    for a, b in zip(row[:-1], row[1:]):
        welds(g, a + v3((0, .02, .03)), b + v3((0, .02, .03)), 5, .24)
    welds(g, V2[1 * 7 + 5], V2[1 * 7 + 6], 4, .24)
    ends = paint.but(name="tankend")
    skin(g, V[:7], [(0, 1, 2, 3, 4, 5, 6)], ends, out=(-1, 0, 0), name="tanknose", back=False, rim=False, along=(0, 0, 1))
    skin(g, V[-7:], [(0, 1, 2, 3, 4, 5, 6)], ends, out=(1, 0, 0), name="tanktail", back=False, rim=False, along=(0, 0, 1))
    g.box(W(4.9, 13.75, -2.1), W(9.4, 14.3, 2.1), RUSTDARK, name="tankfloor")
    # knee rubber on the right, a rusty gear brazed on as filler cap
    q = W(8.1, 15.0, -2.72)
    g.box(q - v3((1.0, .55, .10)), q + v3((1.0, .55, .10)), RUBBERO, rot_=(14, 14, 6), name="kneepad")
    c, ax = W(5.9, 17.55), v3((.02, 1, 0))
    g.cyl(c, ax, .78, .3, STEELR, sides=12, name="fillerneck")
    g.cyl(c + ax * .28, ax, .62, .34, RUST, sides=12, name="gearcap")
    g.radial(c + ax * .28, "y", 8, lambda h: h.box(c + v3((-.17, .13, .5)), c + v3((.17, .42, .98)), RUST, name="tooth"))
    g.cyl(c + ax * .46, ax, .24, .14, SOOT, sides=8, name="gearhole")


SEATST = [(10.2, 15.95, 1.0, 1.45, 15.1), (12.0, 16.25, 1.35, 1.95, 14.85), (15.4, 16.25, 1.45, 2.15, 14.85), (19.2, 16.45, 1.4, 2.1, 15.1), (22.2, 16.80, 1.2, 1.85, 15.5), (23.7, 16.95, .85, 1.4, 16.0)]


def seat_ring(x, e=0.0):
    """The seat's outline at x, grown by e: low right, edge right, top right, top left, edge left, low left."""
    y, a, b, lo = (np.interp(x, [s[0] for s in SEATST], [s[k] for s in SEATST]) for k in (1, 2, 3, 4))
    return [W(x, lo - e, -b - e), W(x, y - .42 + e * .4, -b - e), W(x, y + e, -a - e * .4), W(x, y + e, a + e * .4), W(x, y - .42 + e * .4, b + e), W(x, lo - e, b + e)]


def band_over(g, x0, x1, w, mat, th=.09, name="band"):
    """Tape or strap across the seat, from its left edge at x0 to its right edge at x1."""
    pts = [seat_ring(x1 + (x0 - x1) * k / 5, .03)[k] for k in range(6)]
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        m = (a + b) / 2
        g.beam(a, b, w, th, mat, up=(0, .1, m[2] - 8) if k in (0, 4) else (0, 1, (m[2] - 8) * .35), name=name, ext=.05)


def _rip(c):
    """Where the cover has burst (< 1): a long tear on the left shoulder and a hole near the back."""
    x, w = c.P[:, 0], c.P[:, 2] - 8
    n = (M.vnoise(c.P, .7, 14) - .5) * 1.5 + (M.vnoise(c.P, .28, 15) - .5) * .8
    a = np.hypot((x - 14.3) / 1.9, (w - 1.45) / .62) + n * .45
    b = np.hypot((x - 20.9) / .8, (w + .6) / .6) + n * .5
    return np.minimum(a, b) + np.where(c.P[:, 1] < 15.55, (15.55 - c.P[:, 1]) * 1.2, 0)


def _seat(c):
    x = c.P[:, 0]
    k = np.where((x / 1.05) % 1 < .16, .62, 1.0 + .10 * np.sin((x / 1.05) % 1 * math.pi))
    k = np.where(np.abs(M.vnoise(c.P, 1.1, 19) - .5) < .02, 1.4, k)      # crazed vinyl
    out = nan3(len(x))
    r = _rip(c)
    foam = np.array([[172., 144, 92]]) * (.78 + .44 * M.vnoise(c.P, .4, 33))[:, None]
    out[r < 1.18] = (20, 18, 18)
    out[r < 1] = foam[r < 1]
    out[r < .30] = (150, 112, 56)
    return k, out


def _seatside(c):
    _, out = _seat(c)
    lo = np.interp(c.P[:, 0], [s[0] for s in SEATST], [s[4] for s in SEATST])
    out[(np.abs(c.P[:, 1] - lo - .22) < .09) & np.isnan(out[:, 0])] = (142, 130, 104)      # piping
    return np.full(len(lo), .92), out


def seat(g):
    vinyl = M.SEAT.but(name="vinyl", color=(74, 50, 38), pattern=_seat, density=7, edge=.05, mottle=.10, dirt=.7)
    V = [p for s in SEATST for p in seat_ring(s[0])]
    fs = grid(len(SEATST), 6)
    skin(g, V, [f for k, f in enumerate(fs) if k % 5 in (1, 2, 3)], vinyl, out=lambda c: (0, c[1] - 14.8, (c[2] - 8) * 1.2), name="seat", th=.3, rim=False, back=False)
    skin(g, V, [f for k, f in enumerate(fs) if k % 5 in (0, 4)], vinyl.but(name="vinylside", pattern=_seatside, color=(62, 42, 33)), out=lambda c: (0, 0, c[2] - 8), name="seatside", th=.3, back=False)
    n = (len(SEATST) - 1) * 6
    for i, d in ((0, -1), (n, 1)):
        skin(g, V, [(i, i + 1, i + 2, i + 3, i + 4, i + 5)], vinyl.but(name="vinylend", pattern=None), out=(d, 0, 0), name="seatend", th=.2, back=False, rim=False, along=(0, 0, 1))
    g.box(W(11.2, 15.35, -1.6), W(21.8, 15.6, 1.6), BLACKP, name="seatpan")
    for x, w, r in ((13.3, 1.42, .18), (13.75, 1.62, .26), (14.2, 1.50, .33), (14.65, 1.68, .24), (15.0, 1.45, .27), (15.4, 1.60, .16)):    # foam bulging out of the tear
        q, h = W(x, 16.0, w), v3((r * 1.1, r * .7, r))
        g.box(q - h, q + h, FOAM, rot_=(-22, 67 * x, 15), name="foam")
    flap = vinyl.but(name="flap", pattern=None, edge=.2)                 # curled edges of the cover
    for x, w, a, ln in ((13.35, 1.02, -30, .55), (14.35, .92, -42, .8), (15.25, 1.0, -26, .5), (14.0, 2.02, 40, .5)):
        q = W(x, 16.32 if w < 1.5 else 15.92, w)
        g.box(q - v3((ln / 2, .05, .2)), q + v3((ln / 2, .05, .2)), flap, rot_=(a, 12 * (x - 14), 0), name="flap")
    band_over(g, 17.7, 17.3, 1.15, TAPE, .08, "tapeA")
    band_over(g, 18.15, 18.75, .95, TAPE, .13, "tapeB")
    band_over(g, 12.25, 12.25, .62, LEATHER, .12, "strap")
    q = seat_ring(12.25, .12)
    m = (q[4] + q[5]) / 2 + v3((0, .1, 0))
    g.ring(m, "z", .48, .14, .16, BUCKLE, sides=8, name="buckle")
    g.box(m - v3((.06, .4, .02)), m + v3((.06, .4, .14)), BUCKLE, name="pin")


def panels(g):
    # ---- left: a cut-down old number board, wired on
    def board(c):
        out = nan3(len(c.P))
        out[side_scrawl(14.05, 13.35, 2.55, 4)(c)] = (30, 28, 28)
        return np.where(np.abs(c.P[:, 1] - 9.3 - .22 * c.P[:, 0] + .1 * np.sin(c.P[:, 0] * 5)) < .05, .45, 1.0), out
    lb = rusted(M.Mat("board", (206, 200, 180), pattern=board, grain=.03, mottle=.07, edge=.12, density=10), .24, 1.8, 91,
                bias=lambda c: .06 * M.smooth(-c.P[:, 1], -12.6, -11.2))
    pts = [(11.75, 14.95), (16.35, 15.15), (16.5, 13.3), (15.7, 11.6), (13.3, 11.15), (11.85, 12.3)]
    bp = skin(g, [W(x, y, 2.45 + .02 * (15 - y)) for x, y in pts], [tuple(range(6))], lb, out=(0, 0, 1), name="board", back=BLACKP, th=.18, ew=.2)
    eat(bp, lambda c: np.hypot(c.P[:, 0] - 16.7, c.P[:, 1] - 12.5) < .75 + .5 * (M.vnoise(c.P, .5, 7) - .5))
    for x, y in ((12.15, 14.55), (15.95, 14.75), (13.35, 11.6)):
        g.cyl(W(x, y, 2.6), "z", .20, .16, SCREW, sides=8, name="boardbolt")
    g.path([W(13.35, 11.6, 2.68), W(12.9, 10.9, 2.4), W(12.6, 10.3, 2.05)], .13, WIRE, name="boardwire")
    # ---- right: painted sheet metal above the pipe
    num = side_scrawl(13.75, 13.85, 1.6, -3)
    rb = flaking("rightpanel", .34, 2.0, 95, asym=True, density=10, gfx=lambda c: np.where(num(c), P2, 0))
    pts = [(11.75, 14.95), (16.35, 15.15), (16.4, 13.2), (15.5, 12.6), (11.9, 12.3)]
    skin(g, [W(x, y, -2.5) for x, y in pts], [tuple(range(5))], rb, out=(0, 0, -1), name="rboard", back=BLACKP, th=.18, ew=.2)
    for x, y in ((12.15, 14.55), (15.95, 14.75)):
        g.cyl(W(x, y, -2.62), "z", .20, .16, SCREW, sides=8, name="boardbolt")

    # ---- rear fender: cut from a barrier sign, folded over the wheel
    def sign(c):
        s = ((c.P[:, 0] * .8 + (c.P[:, 2] - 8) * .95) / 2.3) % 1 < .5
        return np.ones(len(s)), np.where(s[:, None], np.array([[190., 146, 44]]), np.array([[44., 42, 42]]))
    sg = rusted(M.Mat("sign", (190, 146, 44), pattern=sign, grain=.04, mottle=.10, edge=.14, density=7), .33, 1.7, 101)
    V = []
    for x, y, w, dr in [(19.6, 15.7, 1.75, .35), (22.0, 15.72, 1.8, .55), (24.6, 15.25, 1.75, .7), (26.7, 14.2, 1.6, .75)]:
        V += [W(x, y - dr, -w), W(x, y, -w * .62), W(x, y, w * .62), W(x, y - dr, w)]
    fp = skin(g, V, grid(4, 4), sg, out=(0, 1, 0), name="rfender", th=.14, rim=False, back=SHEET)
    eat(fp, lambda c: (c.P[:, 0] > 26.45 + .55 * (M.vnoise(c.P, .9, 6) - .5) + .25 * np.sin((c.P[:, 2] - 8) * 3)) | (np.hypot(c.P[:, 0] - 25.4, c.P[:, 2] - 9.0) < .26))


TAIL = W(28.35, 15.75)


def _red(c):
    q = c.P - TAIL
    return 1.08 - .3 * M.smooth(np.hypot(q[:, 1], q[:, 2]), .1, .7) - .16 * (((q[:, 1] + q[:, 2]) / .28) % 1 < .3)


TAILM = M.TAIL.but(name="tailr", pattern=_red, density=8)
TAILM_ON = M.TAIL_ON.but(name="tailron", pattern=_red, density=8)
BRAKEM = M.BRAKE_ON.but(name="braker", pattern=_red, density=8)


def rack(g, tail_on, brake_on):
    # rebar rack, welded to the rails
    for s in (-1, 1):
        rebar(g, [(20.6, 15.0, s * 1.95), (22.6, 16.1, s * 2.15), (24.0, 17.05, s * 2.1), (27.6, 17.2, s * 1.9)])
        rebar(g, [(23.0, 15.35, s * 1.6), (25.2, 16.95, s * 1.85)], .2)
        rebar(g, [(24.9, 14.9, s * 1.75), (26.6, 17.0, s * 1.9)], .2)      # stay down to the fender
        welds(g, W(20.4, 15.15, s * 1.95), W(21.2, 15.5, s * 2.0), 4)
    rebar(g, [(27.6, 17.2, -1.9), (28.1, 17.25, -1.2), (28.1, 17.25, 1.2), (27.6, 17.2, 1.9)])
    for x in (24.3, 25.5, 26.7):
        rebar(g, [(x, 17.1, -2.0), (x, 17.1, 2.0)], .19)
        for s in (-1, 1):
            g.box(W(x, 17.2, s * 1.95) - .17, W(x, 17.2, s * 1.95) + .17, WELD, rot_=(30, 20, 10), name="weld")

    # bedroll
    c = W(25.75, 18.75, .1)

    def roll(k):
        q = k.P - c
        r = np.hypot(q[:, 0], q[:, 1])
        a = np.arctan2(q[:, 1], q[:, 0]) / (2 * math.pi)
        if abs(k.n[2]) > .5:
            return np.where(((r + a * .5) / .5) % 1 < .27, .45, 1.08)
        out = nan3(len(r))
        p = (np.abs(q[:, 2] + 1.1) < .75) & (np.abs(a * 9 - 2.0) < .9)     # a sewn-on patch
        out[(np.abs(q[:, 2] + 1.1) < .85) & (np.abs(a * 9 - 2.0) < 1.05) & ((q[:, 2] / .3 + a * 20) % 1 < .55)] = (196, 184, 150)
        out[p] = (134, 84, 58)
        return 1 + .22 * (M.vnoise(k.P * [1, 1, .35], .6, 3) - .5), out
    can = CANVAS.but(name="roll", pattern=roll, density=7)
    g.cyl(c, "z", 1.5, 5.8, can, sides=16, name="bedroll")
    for w in (-1.75, 1.75):
        g.cyl(c + v3((0, 0, w)), "z", 1.55, .42, LEATHER, sides=16, name="rollstrap")
        q, h = c + v3((1.1, 1.12, w)), v3((.28, .1, .3))
        g.box(q - h, q + h, BUCKLE, rot_=(0, 0, -45), name="rollbuckle")

    # ---- ammunition box, strapped to the left of the rack
    def stencil(k):
        out = nan3(len(k.P))
        if k.n[2] > .5:
            out[side_text("FALX", 23.55, 13.95, .088, 0)(k) & (M.vnoise(k.P, .45, 3) > .24)] = (208, 176, 62)
            out[(np.abs(k.P[:, 1] - 13.1) < .09) & (np.abs(k.P[:, 0] - 23.55) < 1.35) & (M.vnoise(k.P, .4, 4) > .3)] = (208, 176, 62)
        return np.ones(len(k.P)), out
    box = rusted(OLIVE.but(name="ammo", pattern=stencil), .22, 1.9, 111)
    lid = rusted(OLIVE.but(name="ammolid"), .30, 1.5, 113)
    g.box(W(21.5, 12.4, 2.5), W(25.6, 15.4, 4.4), box, name="ammo")
    g.box(W(21.4, 15.3, 2.42), W(25.7, 15.85, 4.5), lid, name="ammolid")
    for x in (21.62, 25.2):
        g.box(W(x, 12.5, 4.35), W(x + .28, 15.3, 4.5), lid, name="ammorib")
    g.box(W(25.55, 13.8, 3.1), W(25.85, 15.6, 3.8), STEELR, name="latch")
    g.path([W(22.7, 15.85, 3.45), W(22.8, 16.25, 3.45), W(24.3, 16.25, 3.45), W(24.4, 15.85, 3.45)], .18, STEELR, name="ammohandle")
    for x in (22.15, 24.95):
        g.path([W(x, 15.9, 4.0), W(x + .05, 16.75, 3.1), W(x + .1, 17.15 if x > 24 else 16.4, 2.2)], .36, LEATHER, h=.12, name="hangstrap")
        g.beam(W(x, 15.92, 4.1), W(x, 14.55, 4.52), .36, .1, LEATHER, up=(0, 0, 1), name="hangstrap")
        g.box(W(x - .22, 14.72, 4.46), W(x + .22, 15.1, 4.62), BUCKLE, name="hangbuckle")

    # ---- tail lamp on a bent strip, licence plate off some car
    g.path([W(28.1, 17.1), W(28.15, 16.3), W(28.0, 15.7)], .7, IRON, h=.14, name="lampstrip")
    g.cyl(TAIL - v3((.25, 0, 0)), "x", .78, .5, rusted(M.STEEL.but(name="tailcup", color=(96, 94, 92)), .4, 1.0, 3), sides=12, name="tailcup")
    g.cyl(TAIL, "x", .62, .2, TAILM, sides=12, name="taillens")
    tail_on.cyl(TAIL + v3((.10, 0, 0)), "x", .60, .2, TAILM_ON, sides=12, name="tailon")
    brake_on.cyl(TAIL + v3((.20, 0, 0)), "x", .61, .2, BRAKEM, sides=12, name="brakelens")
    g.box(TAIL + v3((.33, -.12, -.72)), TAIL + v3((.37, .10, .72)), TAPE, rot_=(28, 0, 0), pivot=tuple(TAIL), name="tailtape")
    text = M.stamp(M.text_mask("FALX"), W(27.05, 13.37, 1.24), (0, 0, -1), (0, -1, 0), .165)

    def plate(k):
        out = nan3(len(k.P))
        if k.n[0] > .3:
            out[text(k) & (M.vnoise(k.P, .5, 9) > .22)] = (40, 58, 92)
        return np.ones(len(out)), out
    lp = rusted(M.Mat("licence", (190, 188, 176), pattern=plate, grain=.04, mottle=.08, edge=.16, density=9), .28, 1.2, 121)
    g.box(W(26.97, 12.15, -1.65), W(27.07, 13.75, 1.65), lp, rot_=(6, 0, -9), name="licence")
    for w in (-1, 1):
        g.path([W(26.4, 14.35, w), W(26.95, 13.65, w * 1.05)], .12, WIRE, name="lpwire")


# ------------------------------------------------------------------ rear end
def swingarm(g):
    arm = rusted(M.DARKMETAL.but(name="arm", color=(78, 78, 80)), .36, 2.0, 27)
    for s in (-1, 1):
        g.tube(W(10.6, 6.8, s * 2.15), W(20.2, 5.6, s * 2.15), .40, arm, sides=8, name="arm")
        g.box(W(18.9, 5.05, s * 2.15 - .32), W(20.9, 6.15, s * 2.15 + .32), arm, name="dropout", rot_=(0, 0, -5))
        g.beam(W(17.3, 6.0, s * 2.15), W(BOT[0], BOT[1], s * 2.15), .3, .9, arm, name="shocklug", ext=.35)
        g.box(W(20.85, 5.3, s * 2.15 - .2), W(21.3, 5.75, s * 2.15 + .2), SCREW, name="adjuster")
        g.cyl(W(*BOT, s * 2.4), "z", .24, 1.0, SCREW, sides=8, name="shockbolt")
    g.beam(W(12.9, 6.5, -2.2), W(12.9, 6.5, 2.2), .9, .6, arm, name="armbridge")
    g.cyl(W(*PIV), "z", .55, 4.36, arm, sides=8, name="pivottube")
    # cracked left tube: splinted with rebar, welded and wired
    rebar(g, [(13.6, 6.95, 2.32), (16.7, 6.55, 2.32)], .2)
    welds(g, W(13.4, 6.92, 2.42), W(14.2, 6.82, 2.46), 4)
    welds(g, W(16.1, 6.6, 2.46), W(16.9, 6.5, 2.42), 4)
    wraps(g, W(14.7, 6.4, 2.22), W(15.6, 6.3, 2.22), .56, 4)
    g.cyl(W(*RA), "z", .28, 5.2, SCREW, sides=8, name="axle")
    g.cyl(W(*RA, 2.62), "z", .46, .3, SCREW, sides=8, name="axlenut", sym=True)
    # passenger pegs, welded on
    g.box(W(16.35, 5.4, 2.4), W(17.45, 6.0, 2.9), IRON, name="pasbracket", sym=True)
    for s in (-1, 1):
        g.tube(W(16.9, 5.75, s * 2.85), W(16.9, 5.75, s * 5.1), .27, REBAR, sides=8, name="paspeg")
    # chain; the lower run sags
    w = 1.6
    g.beam(W(9.5, 7.55, w), W(19.4, 7.7, w), .22, .3, CHAIN, name="chain")
    g.beam(W(9.6, 6.35, w), W(14.6, 4.6, w), .22, .3, CHAIN, name="chain")
    g.beam(W(14.5, 4.63, w), W(19.4, 3.55, w), .22, .3, CHAIN, name="chain")
    # brake plate, arm and rod
    g.cyl(W(*RA, -1.12), "z", 1.42, .16, CASE, sides=12, name="brakeplate")
    g.beam(W(18.9, 6.4, -1.3), W(18.5, 7.9, -1.35), .16, .32, STEELR, up=(1, 0, 0), name="brakearm")
    g.path([W(18.5, 7.8, -1.42), W(14.8, 7.3, -1.7), W(12.2, 6.3, -1.75)], .16, STEELR, name="brakerod")


def shocks(top, spr):
    t2, b2 = W(*TOP), W(*BOT)
    L = np.linalg.norm(t2 - b2)
    d = (t2 - b2) / L
    # left: a tired red spring; right: one from another bike, thinner wire
    for s, mat, wire, r, turns in ((1, rusted(M.SPRING.but(name="springl", color=(150, 52, 38)), .34, 1.0, 5), .30, .62, 7), (-1, rusted(M.STEEL.but(name="springr", color=(196, 170, 70)), .32, .9, 6), .24, .60, 9)):
        o = v3((0, 0, s * SW))
        t, b = t2 + o, b2 + o
        top.cyl(t, "z", .42, .8, IRON, sides=8, name="eye")
        top.tube(t - d * .2, t - d * 3.9, .40, IRON if s > 0 else STEELR, sides=8, name="damper")
        top.cyl(t - d * .75, d, .74, .4, IRON if s > 0 else M.DARKMETAL, sides=12, name="cup")
        spr.cyl(b, "z", .40, .8, IRON, sides=8, name="eye")
        spr.tube(b + d * .2, b + d * L * .74, .20, M.CHROME.but(name="shaft", color=(150, 148, 144), reflect=None), sides=8, name="shaft")
        spr.cyl(b + d * .85, d, .74, .36, IRON, sides=12, name="perch")
        C.spring(spr, t, b, r=r, wire=wire, turns=turns, inset=.135, segs=6, mat=mat.but(ao=.55))


# ------------------------------------------------------------------ assembly
def build():
    v = Vehicle("clunker")
    fr = v.group("Frame", (8, 0, 8))
    steer = v.group("Head", F(11), REST).group("Steer", F(11), REST)
    lower = steer.group("ForkLower", F(0), REST)
    gait = steer.group("Gaiters", F(10.7), REST)
    wf = lower.group("WheelFront", W(*FA), REST)
    swing = v.group("Swingarm", W(*PIV))
    wr = swing.group("WheelRear", W(*RA))
    lon = steer.group("LightsOn", LAMP, REST)
    tail, brk = fr.group("LightsOnTail", TAIL), fr.group("BrakeOn", TAIL)
    stop = v.group("ShockTop", W(*TOP))
    spr = C.spring_group(stop, "ShockSpring", W(*TOP), W(*BOT))

    wheels(wf, wr)
    front(steer, lower, gait)
    headlamp(steer, lon)
    engine(fr)
    exhaust(fr)
    frame(fr)
    tank(fr)
    seat(fr)
    panels(fr)
    rack(fr, tail, brk)
    swingarm(swing)
    shocks(stop, spr)

    l0 = np.linalg.norm(BOT - TOP)

    def rear(d):
        th = arm_angle(PIV, RA, d)
        b = PIV + r2(th) @ (BOT - PIV)
        l1 = np.linalg.norm(b - TOP)
        return {"Swingarm": dict(rot=(0, 0, th)), "ShockTop": dict(rot=(0, 0, aim(TOP, BOT, b))),
                "ShockSpring": dict(off=(0, (l0 - l1) * l0 / l1, 0), stretch=(1, l1 / l0, 1))}

    def fork(d):
        k = d / math.cos(RAKE)
        return {"ForkLower": dict(off=(0, k, 0)), "Gaiters": dict(stretch=(1, (5.72 - k) / 5.72, 1))}
    v.susp("susprear", TRAVEL, rear)
    v.susp("suspfront", TRAVEL, fork)
    v.spin("wheelspinfront", ["WheelFront"])
    v.spin("wheelspinrear", ["WheelRear"])
    v.steer(["Steer"], 28)
    v.toggle("lights", "LightsOn", "LightsOnTail")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=("WheelFront", "WheelRear"), dirt=.52, colors=FADED)
