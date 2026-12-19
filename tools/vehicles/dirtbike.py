"""The dirt bike: a 250 four-stroke motocross machine with a small headlamp and tail lamp.

Real proportions at 16 px = 1 m: wheelbase 24 px, rake 27 degrees, trail 1.85 px. Parts are placed by w = distance from the
centre plane (z = 8 + w); the bodywork is faceted skin (vkit/skin.py)."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit.shape import Vehicle, aim, arm_angle, v3
from vkit.skin import grid, skin

FA, RA, TR = (-4.48, 5.6), (19.52, 5.6), 5.6        # axles, tyre radius
TRAVEL = 4.0

# ------------------------------------------------------------------ steering axis: F(s, f, w) = s up the fork, f forward of it
RAKE = math.radians(27)
UP, FWD = np.array([math.sin(RAKE), math.cos(RAKE), 0]), np.array([-math.cos(RAKE), math.sin(RAKE), 0])
OFF = 0.92                                          # axle offset from the steering axis
A0 = np.array([FA[0], FA[1], 8.0]) - OFF * FWD
REST = (0, 0, -27)


def F(s, f=0.0, w=0.0):
    return A0 + s * UP + f * FWD + np.array([0, 0, w])


def W(x, y, w=0.0):
    return np.array([x, y, 8.0 + w])


def fbox(g, s, f, w, mat, **kw):
    """Box in fork axes: s, f, w are (from, to)."""
    fm, wm = sum(f) / 2, sum(w) / 2
    return g.beam(F(s[0], fm, wm), F(s[1], fm, wm), w[1] - w[0], f[1] - f[0], mat, up=FWD, **kw)


# ------------------------------------------------------------------ graphics
BIG = {"F": "1111111 1111111 1100000 1100000 1111110 1111110 1100000 1100000 1100000 1100000",
       "A": "0011100 0111110 1110111 1100011 1100011 1111111 1111111 1100011 1100011 1100011",
       "L": "1100000 1100000 1100000 1100000 1100000 1100000 1100000 1100000 1111111 1111111",
       "X": "1100011 1100011 0110110 0111110 0011100 0011100 0111110 0110110 1100011 1100011",
       "4": "0001110 0011110 0011110 0110110 0110110 1100110 1111111 1111111 0000110 0000110",
       "2": "0111110 1111111 1100011 0000011 0000111 0001110 0011100 0111000 1111111 1111111"}


def word(text):
    """Bold 7x10 capitals as a boolean array."""
    return np.array([[q == "1" for q in "0".join(BIG[ch].split()[r] for ch in text)] for r in range(10)])


def lookup(m, i, j):
    i, j = np.floor(i).astype(int), np.floor(j).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < m.shape[0]) & (j < m.shape[1])
    out = np.zeros(len(i), bool)
    out[ok] = m[i[ok], j[ok]]
    return out


def side_text(text, x, y, px, slant=0.25, ang=0.0):
    """f(ctx) -> bool: bold slanted capitals on the bike's sides, centred at (x, y), reading correctly on both sides, baseline
    rising towards the rear by ang degrees."""
    m = word(text)
    h, w = m.shape
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))

    def f(c):
        d = 1.0 if c.n[2] > 0 else -1.0
        u, v = c.P[:, 0] - x, c.P[:, 1] - y
        r, t = d * (u * ca + v * sa), u * sa - v * ca       # right, down as seen from that side
        return lookup(m, t / px + h / 2, (r + slant * t) / px + w / 2)
    return f


def band(a, b):
    """f(ctx) -> signed distance from the side-view line a -> b (positive above it when walking rearwards)."""
    d = np.array([b[0] - a[0], b[1] - a[1]], float)
    d /= np.linalg.norm(d)
    return lambda c: (c.P[:, 1] - a[1]) * d[0] - (c.P[:, 0] - a[0]) * d[1]


def pick(*rules, default=0):
    """Later rules win."""
    def f(c):
        out = np.full(len(c.P), default)
        for mask, slot in rules:
            out[np.asarray(mask(c))] = slot
        return out
    return f


P1, P2, AC, DK, WH, BK = 1, 2, 3, 4, 5, 6
B1 = band((1.5, 9.0), (12.2, 15.4))
B2 = band((10.4, 11.75), (18.4, 13.8))
shroud_gfx = pick(
    (lambda c: B1(c) < 1.45, BK), (lambda c: B1(c) < 1.2, P2), (lambda c: B1(c) < 0.15, BK), (lambda c: B1(c) < -0.15, P1),
    (lambda c: (np.abs(B1(c) - 1.85) < 0.15) & (c.P[:, 0] > 3.2), AC),
    (side_text("FALX", 3.5, 14.42, 0.14, ang=3), P2))
plate_gfx = pick(
    (lambda c: B2(c) < 0.13, BK), (lambda c: B2(c) < -0.13, P1),
    (lambda c: c.P[:, 0] > 16.5 + (c.P[:, 1] - 14) * 0.6, BK), (lambda c: c.P[:, 0] > 16.75 + (c.P[:, 1] - 14) * 0.6, P1),
    (side_text("42", 13.7, 13.95, 0.19, 0.0), BK), default=WH)


def ffender_gfx(c):
    x, w = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    out = np.zeros(len(x), int)
    k = 0.28 + 0.085 * (x + 11.5)
    out[(w < k + 0.18) & (x > -9.6) & (x < -0.2)] = BK
    out[(w < k) & (x > -9.4) & (x < -0.2)] = P2
    out[(w < 0.16) & (x > -8.4) & (x < -2)] = AC
    return out


def rfender_gfx(c):
    x, w = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    out = np.zeros(len(x), int)
    k = 0.095 * (28.4 - x) + 0.1
    out[(w > k + 0.58) & (x > 22)] = BK
    out[(w > k + 0.86) & (x > 22)] = P2
    return out


def plate_front(c):
    q = c.P - A0
    s, w = q @ UP, c.P[:, 2] - 8
    out = np.full(len(s), WH)
    e = s - 12.35 - .35 * np.abs(w)
    out[e < .1] = BK
    out[e < -.1] = P1
    out[np.abs(w) > 1.72] = P1
    m, px = word("42"), .145
    out[lookup(m, (14.72 - s) / px, w / px + m.shape[1] / 2)] = BK
    return out


def pad_gfx(c):
    """FALX along the bar pad, readable from the front and from the saddle."""
    q = c.P - F(14.85, -.15)
    w = c.P[:, 2] - 8
    m, px = word("FALX"), .08
    if c.n @ FWD > .5:
        return np.where(lookup(m, -(q @ UP) / px + 5, w / px + m.shape[1] / 2), P2, 0)
    if c.n @ UP > .5 or c.n @ FWD < -.5:
        t = (q @ FWD) if c.n @ UP > .5 else (q @ UP)
        return np.where(lookup(m, -t / px + 5, -w / px + m.shape[1] / 2), P2, 0)
    return np.zeros(len(w), int)


# ------------------------------------------------------------------ materials
S = 8                                                # texels per px on the painted panels
PAINT = M.PAINT.but(density=S, edge=0.14, wear=0.0)
SHROUD = PAINT.but(name="shroud", graphics=shroud_gfx, asym=True)
SIDEPL = PAINT.but(name="sideplate", graphics=plate_gfx, asym=True)
FFEND = PAINT.but(name="ffender", graphics=ffender_gfx)
RFEND = PAINT.but(name="rfender", graphics=rfender_gfx)
UNDER = M.PLASTIC_BLACK.but(edge=0.0)
GRIPPER = M.SEAT.but(name="gripper", density=6, edge=0.05, pattern=lambda c: np.where((c.P[:, 0] / 0.62) % 1 < 0.22, 1.32, 0.94))


SEATSIDE = M.SEAT.but(name="seatside", density=6, edge=0.05, color=(38, 38, 42), pattern=lambda c: 1.0 + 0.0 * c.rnd)
SPAR = M.ALU.but(name="spar", pattern=M.brushed(0, 0.08), edge=0.18, wear=0.0, color=(176, 179, 184))
MAG = M.CASTALU.but(name="magnesium", color=(134, 127, 112), grain=0.04, mottle=0.05)
CASE = M.CASTALU.but(name="case", color=(92, 94, 100), grain=0.05)
CYL = M.CASTALU.but(name="cylinder", color=(122, 125, 131), grain=0.05)
RADCORE = M.BLACKMETAL.but(name="radcore", color=(84, 87, 92), wear=0, density=6, pattern=lambda c: np.where((c.P[:, 1] / 0.34) % 1 < 0.42, 0.45, 1.1) * np.where((c.P[:, 2] / 0.5) % 1 < 0.2, 1.25, 1.0))
CHAIN = M.CHAIN.but(density=6, pattern=lambda c: np.where((c.P[:, 0] / 0.42) % 1 < 0.4, 0.45, 1.15))
STANCHION = M.CHROME.but(name="stanchion", color=(214, 170, 86), dirt=.3, reflect="medium")      # titanium-nitride gold


def heat(c):
    """Header colours: straw, purple and blue near the head, grey further along."""
    d = np.hypot(c.P[:, 0] - 4.2, c.P[:, 1] - 11.0) + 0.9 * np.abs(c.P[:, 2] - 8) + 0.8 * M.vnoise(c.P, 1.2, 4)
    stops = np.array([0, 1.6, 2.6, 3.6, 5.0, 8.0])
    cols = np.array([(96, 92, 100), (84, 92, 138), (118, 88, 128), (178, 136, 84), (168, 152, 126), (150, 146, 142)], float)
    return np.stack([np.interp(d, stops, cols[:, k]) for k in range(3)], 1)


def muffler_word(c):
    t = side_text("FALX", 18.6, 12.68, 0.11, 0.0, ang=15.5)(c) & (np.abs(c.n[2]) > 0.8)
    return M.brushed(0, 0.06)(c), np.where(t[:, None], np.array([[188., 40, 34]]), np.nan)


HEADER = M.EXHAUST.but(name="header", pattern=heat)
MUFF = M.TITANIUM.but(name="muffler", asym=True, density=8, color=(146, 146, 154), pattern=muffler_word)

# ------------------------------------------------------------------ rear suspension geometry (side view)
PIV = np.array([10.7, 6.8])                          # swingarm pivot
TOP = np.array([11.6, 13.0])                         # shock on the frame
# bottom link: a rocker on the frame (ROCK) carries the shock (S0) and is pulled up by tie rods (T0 -> Q0) from the swingarm
ROCK, T0, S0, Q0 = np.array([10.7, 4.1]), np.array([13.0, 4.05]), np.array([12.85, 4.6]), np.array([12.9, 6.35])


def r2(a):
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return np.array([[c, -s], [s, c]])


def linkage(d):
    """Wheel up by d -> arm angle, rocker angle, tie rod angle relative to the arm, shock bottom."""
    th = arm_angle(PIV, RA, d)
    q = PIV + r2(th) @ (Q0 - PIV)
    rr, rt = np.linalg.norm(T0 - ROCK), np.linalg.norm(T0 - Q0)
    D = np.linalg.norm(q - ROCK)
    k = (rr * rr - rt * rt + D * D) / (2 * D)
    u = (q - ROCK) / D
    t = ROCK + u * k + np.array([u[1], -u[0]]) * math.sqrt(rr * rr - k * k)
    a = aim(ROCK, T0, t)
    return th, a, aim(Q0, T0, Q0 + t - q) - th, ROCK + r2(a) @ (S0 - ROCK)


# ------------------------------------------------------------------ the parts
def mx_wheel(g, c, width, rim_r, knobs, hub_r, hub_w):
    """Knobby on an alloy rim: centre blocks and shoulder blocks take turns round the tyre."""
    r, n = TR, 20
    cx, cy, cz = c
    body = r - .55
    rim = M.ALU.but(name="rim", color=(194, 196, 200), edge=0.2)
    g.ring(c, "z", body, body - rim_r, width * .78, M.TREAD, cap=M.RUBBER, sides=n, name="carcass", skip=("down",))
    g.ring(c, "z", body - .22, (body - rim_r) * .62, width, M.RUBBER, sides=n, name="sidewall", skip=("down",))
    g.ring(c, "z", rim_r + .16, .5, width * .70, rim, sides=n, name="rim")
    p = 2 * math.pi * r / knobs

    def lug(h):
        h.box((cx - p * .27, cy + body - .2, cz - width * .20), (cx + p * .17, cy + r, cz + width * .20), M.TREAD, name="knob", skip=("down",))
        for s in (-1, 1):
            h.box((cx + p * .30, cy + body - .62, cz + s * width * .38 - width * .155), (cx + p * .72, cy + r - .06, cz + s * width * .38 + width * .155), M.TREAD,
                  rot_=(s * 9, 0, 0), name="shoulder", skip=("down",))
    g.radial(c, "z", knobs, lug)
    g.cyl(c, "z", hub_r, hub_w, M.PAINT.but(name="hub", wear=0.0), sides=8, name="hub")
    g.cyl(c, "z", hub_r * 1.4, hub_w * .7, M.DARKMETAL, sides=8, name="hubflange")

    def spokes(h):
        for s in (-1, 1):
            h.beam((cx + s * hub_r * 1.25, cy + .2, cz + s * hub_w * .33), (cx - s * rim_r * .18, cy + rim_r - .15, cz + s * .15), .15, .15, M.STEEL, name="spoke", skip=("east", "west"))
    g.radial(c, "z", 12, spokes)


def teeth(c):
    a = np.arctan2(c.P[:, 1] - RA[1], c.P[:, 0] - RA[0]) / (2 * math.pi) * 40 % 1
    return (np.hypot(c.P[:, 0] - RA[0], c.P[:, 1] - RA[1]) < 1.98) | (a < .55)


def wheels(front, rear):
    mx_wheel(front, W(*FA), 1.85, 4.15, 22, .62, 2.1)
    mx_wheel(rear, W(*RA), 2.4, 3.8, 18, .8, 2.6)
    C.brake_disc(front, W(*FA, 1.14), 2.15)
    C.brake_disc(rear, W(*RA, -1.42), 1.9)
    sp = W(*RA, 1.68)
    rear.ring(sp, "z", 2.2, .62, .16, M.ACCENT.but(name="sprocket", wear=0, density=8, alpha=teeth), sides=12, name="sprocket", skip=("up", "down"))
    rear.radial(sp, "z", 6, lambda h: h.beam(sp + v3((0, .5, 0)), sp + v3((.25, 1.7, 0)), .4, .22, M.ALU, up=(0, 0, 1), name="sarm"))


LAMP_S, LAMP_F = 11.75, 1.86


def steering(steer, lower, on):
    LEG, TUBE = 0.35, 1.7
    # ---- sprung: clamps, upper tubes
    steer.tube(F(10.45), F(13.9), .42, M.DARKMETAL, sides=8, name="stem")
    for s, t, f0 in ((10.95, .62, -.75), (13.1, .5, -.8)):
        m = M.ALU.but(name="clamp", color=(62, 64, 70), edge=.3) if s < 12 else SPAR
        fbox(steer, (s - t / 2, s + t / 2), (f0, .55), (-1.25, 1.25), m, name="clamp")
        steer.cyl(F(s, LEG, TUBE), UP, .78, t - .04, m, sides=8, name="clampeye", sym=True)
        for k in (0,):
            fbox(steer, (s + k - .09, s + k + .09), (-.5, -.36), (TUBE - .25, TUBE + .5), M.STEEL, name="pinch", sym=True)
    steer.cyl(F(13.42), UP, .42, .28, M.STEEL, sides=8, name="stemnut")
    outer = M.DARKMETAL.but(name="outertube", color=(48, 49, 54), edge=.22, wear=0, reflect="medium")
    steer.tube(F(5.7, LEG, TUBE), F(13.65, LEG, TUBE), .55, outer, sides=8, name="outer", sym=True)
    steer.cyl(F(5.75, LEG, TUBE), UP, .6, .5, M.BLACKMETAL, sides=8, name="wiper", sym=True)
    steer.cyl(F(13.72, LEG, TUBE), UP, .44, .2, M.ACCENT, sides=6, name="forkcap", sym=True)
    # ---- unsprung: stanchions, axle lugs, guards, caliper
    lower.tube(F(0.3, LEG, TUBE), F(9.1, LEG, TUBE), .42, STANCHION, sides=8, name="stanchion", sym=True, ao=False)
    steer.tube(F(4.35, LEG, TUBE), F(6, LEG, TUBE), .38, STANCHION, sides=4, name="stanchion", sym=True, ao=False)      # bridges the gap when the fork is fully out
    fbox(lower, (-.75, 1.1), (LEG - .42, OFF + .45), (TUBE - .36, TUBE + .36), M.CASTALU, name="lug", sym=True)
    fbox(lower, (1.0, 1.7), (LEG - .49, LEG + .5), (TUBE - .47, TUBE + .47), M.CASTALU, name="lugneck", sym=True)
    lower.cyl(F(0, OFF, 0), "z", .3, 4.5, M.STEEL, sides=8, name="axle")
    lower.cyl(F(0, OFF, 2.12), "z", .45, .25, M.STEEL, sides=8, name="axlenut")
    lower.cyl(F(0, OFF, -2.12), "z", .36, .3, M.CHROME, sides=8, name="axlenut")
    guard = M.PAINT2.but(name="forkguard", density=S, graphics=pick(
        (lambda c: (c.P - A0) @ UP < 2.3, BK), (lambda c: (c.P - A0) @ UP < 2.1, P1), (lambda c: np.abs((c.P - A0) @ UP - 5.1) < .2, AC)))
    gw = [(-.62, .05), (-.40, .50), (.40, .50), (.62, .05)]
    rows = [(0.9, 1.15, .35), (3.0, 1.0, .1), (5.6, .82, 0)]
    skin(lower, [F(s, LEG + .20 + f * k + e, TUBE + w * k) for s, k, e in rows for w, f in gw], grid(3, 4), guard, out=FWD, th=.14, ew=.16, sym=True, name="guard", along=UP)
    fbox(lower, (.9, 2.5), (-1.25, -.35), (.86, 1.02), M.DARKMETAL, name="calbracket")
    fbox(lower, (1.0, 2.3), (-1.35, -.45), (1.22, 1.72), M.BLACKMETAL.but(name="caliper", edge=.3), name="caliper")
    fbox(lower, (1.15, 2.15), (-1.2, -.6), (1.7, 1.86), M.ACCENT, name="calcap")
    lower.path([F(2.2, -.9, 1.7), F(3.0, -.75, 1.95), F(4.2, -.2, 2.12), F(5.5, .1, 2.3)], .16, M.RUBBER, name="hose")
    steer.path([F(10.0, -.1, 2.4), F(11.8, .35, 2.45), F(13.4, 1.1, 1.7), F(14.4, 1.0, .2), F(14.75, .2, -1.6)], .16, M.RUBBER, name="hose")
    # ---- bars
    bar = M.DARKMETAL.but(name="bar", wear=0.0, edge=.28)
    pts = [(3.22, 18.0, 0), (3.22, 18.0, 1.15), (3.86, 18.72, 2.25), (4.22, 18.72, 2.75)]
    steer.path([W(*p) for p in pts], .46, bar, round_=True, sym=True, name="bar")
    ends = W(4.2, 18.72, 2.7), W(4.85, 18.42, 6.0)
    e = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    steer.tube(ends[0] + e * .42, ends[1], .34, M.GRIP, sides=8, name="grip", sym=True, cap=M.RUBBER)
    steer.cyl(ends[0] + e * .5, e, .52, .2, M.RUBBER, sides=8, name="flange", sym=True)
    for w in (-.72, .72):                             # bar mounts
        fbox(steer, (13.3, 14.9), (-.62, .10), (w - .28, w + .28), SPAR, name="mount")
    fbox(steer, (14.35, 15.35), (-.72, .42), (-1.55, 1.55), M.PAINT.but(name="barpad", density=S, graphics=pad_gfx), name="barpad")
    # controls: perches, levers, master cylinder, switches, cables
    lev = M.ALU.but(name="lever", edge=.22)
    steer.beam(W(3.95, 18.75, 2.62), W(4.2, 18.7, 2.95), .55, .5, M.BLACKMETAL, name="perch", sym=True)
    steer.beam(W(3.8, 18.72, 2.72), W(3.42, 18.52, 3.3), .2, .34, M.BLACKMETAL, name="leverpivot", ext=.1, sym=True)
    steer.path([W(3.42, 18.52, 3.2), W(3.55, 18.38, 4.3), W(3.82, 18.28, 5.5)], .2, lev, h=.26, name="lever", sym=True)
    steer.box(W(3.82, 18.28, 5.55) - .17, W(3.82, 18.28, 5.55) + .17, lev, name="leverball", sym=True)
    steer.beam(W(3.35, 18.95, -2.35), W(3.8, 18.95, -3.1), .5, .5, M.BLACKMETAL, name="master", ext=.1)
    steer.box(W(3.3, 19.15, -2.95), W(3.95, 19.5, -2.25), M.BLACKMETAL, rot_=(0, -28, 0), name="reservoir")
    steer.box(W(3.4, 19.48, -2.85), W(3.85, 19.58, -2.35), M.ACCENT, rot_=(0, -28, 0), name="rescap")
    steer.box(W(4.0, 18.35, 2.1), W(4.45, 18.65, 2.5), M.PLASTIC_BLACK, name="switch")
    steer.box(W(3.92, 18.45, 2.2), W(4.04, 18.6, 2.4), M.SPRING, name="killswitch")
    steer.path([W(4.0, 18.6, -2.75), W(3.0, 18.75, -2.2), F(13.6, .95, -1.5), F(12.3, .3, -1.1), F(11.6, -.8, -.9)], .15, M.RUBBER, name="throttlecable")
    steer.path([W(3.55, 18.55, 2.75), W(2.6, 18.8, 2.1), F(13.5, 1.15, 1.2), F(12.2, .3, 1.0), F(11.6, -.8, .8)], .15, M.RUBBER, name="clutchcable")
    # hand guards
    hg = M.PAINT.but(name="handguard", density=S, graphics=pick((lambda c: c.P[:, 1] < 18.45, BK), (lambda c: c.P[:, 1] < 18.28, P2)))
    hv = [(2.9, 19.25, 2.95), (2.7, 18.5, 2.85), (2.9, 17.95, 3.2), (2.6, 19.4, 4.3), (2.35, 18.5, 4.3), (2.55, 17.8, 4.3), (3.45, 18.95, 6.1), (3.3, 18.45, 6.25), (3.45, 18.0, 6.1)]
    skin(steer, [W(*p) for p in hv], grid(3, 3), hg, out=(-1, 0, 0), th=.16, ew=.18, sym=True, along=(0, 0, 1), name="handguard", back=UNDER)
    steer.beam(W(2.8, 18.5, 4.0), W(3.95, 18.7, 2.75), .22, .3, M.BLACKMETAL, name="hgmount", sym=True)
    # ---- number plate and headlamp
    sv = [(14.95, 1.0), (13.2, 1.45), (12.1, 1.75), (11.1, 1.75)]
    ww = [(1.15, 1.75), (1.35, 2.15), (1.1, 1.85), (.75, 1.25)]
    V = []
    for (s, f), (a, b) in zip(sv, ww):
        V += [F(s, f - .55, -b), F(s, f, -a), F(s, f, a), F(s, f - .55, b)]
    skin(steer, V, grid(4, 4), M.PAINT.but(name="plate", density=S, wear=0, graphics=plate_front), out=FWD, th=.2, ew=.2, along=(0, 0, 1), name="plate", back=UNDER)
    C.lamp(steer, on, F(LAMP_S, LAMP_F), 1.55, .72, depth=.45, rot_=REST, bezel=.16)
    # ---- front fender
    st = [(3.0, 12.5, .75, .2), (1.0, 14.25, 1.05, .2), (-1.4, 15.45, 1.5, .7), (-4.4, 15.95, 2.0, 1.0), (-7.2, 15.75, 1.85, .95), (-9.6, 15.1, 1.3, .6), (-11.3, 14.35, .42, .12)]
    V = []
    for x, y, w, dr in st:
        V += [W(x, y - dr, -w), W(x, y, -w * .5), W(x, y, w * .5), W(x, y - dr, w)]
    skin(steer, V, grid(len(st), 4), FFEND, out=(0, 1, 0), th=.2, ew=.2, name="ffender", back=M.PAINT_DARK.but(density=5))
    C.bolt_row(steer, W(.2, 14.82, .45), W(-.75, 15.28, .45), 2, size=.15, sym=True)


def engine(g):
    # cases
    g.box(W(4.3, 3.95, -1.75), W(10.3, 7.5, 1.75), CASE, name="case")
    g.box(W(5.0, 7.3, -1.6), W(9.6, 8.1, 1.6), CASE, name="casetop", rot_=(0, 0, -4))
    g.box(W(4.0, 5.0, -1.4), W(4.6, 7.2, 1.4), CASE, name="casefront", rot_=(0, 0, 12))
    g.box(W(7.15, 3.9, -1.9), W(7.35, 7.7, 1.9), MAG, name="seam")
    g.cyl(W(6.0, 6.0), "z", 2.0, 3.9, CASE, sides=16, name="crankcase")
    # right: clutch cover, water pump, oil filter
    g.cyl(W(6.0, 6.0, -2.05), "z", 1.75, .5, MAG, sides=16, name="sidecover")
    g.box(W(5.8, 4.2, -2.33), W(9.4, 7.8, -1.7), MAG, name="sidecover", rot_=(0, 0, -4))
    g.cyl(W(8.55, 6.2, -2.35), "z", 1.65, .8, MAG, sides=16, name="clutch")
    g.cyl(W(8.55, 6.2, -2.82), "z", 1.3, .22, MAG.but(name="clutchface", color=(158, 148, 124)), sides=16, name="clutchface")
    g.radial(W(8.55, 6.2, -2.78), "z", 6, lambda h: h.box(W(8.45, 7.5, -2.9), W(8.65, 7.7, -2.6), M.STEEL, name="cbolt"), start=15)
    g.cyl(W(5.15, 5.05, -2.5), "z", .8, .7, CASE, sides=12, name="pump")
    g.cyl(W(5.15, 5.05, -2.88), "z", .42, .2, M.STEEL, sides=8, name="pumpnose")
    g.path([W(4.75, 5.4, -2.6), W(4.0, 6.6, -2.65), W(3.4, 8.6, -2.35), W(2.9, 10.4, -2.3)], .5, M.RUBBER, round_=True, name="hose")
    g.cyl(W(6.95, 7.35, -2.3), "z", .55, .5, M.ACCENT, sides=12, name="oilfilter")
    # left: ignition cover, sprocket cover, starter, shifter
    g.cyl(W(6.0, 6.0, 2.0), "z", 1.6, .5, CASE, sides=16, name="ignition")
    g.cyl(W(6.0, 6.0, 2.32), "z", 1.3, .3, MAG, sides=16, name="igncover")
    g.cyl(W(6.0, 6.0, 2.5), "z", .5, .12, M.STEEL, sides=8, name="ignplug")
    g.radial(W(6.0, 6.0, 2.3), "z", 5, lambda h: h.box(W(5.9, 7.28, 2.2), W(6.1, 7.48, 2.42), M.STEEL, name="ibolt"), start=20)
    g.cyl(W(9.4, 6.95, 1.72), "z", .62, .22, M.STEEL, sides=12, name="frontsprocket")
    g.box(W(8.2, 6.0, 1.85), W(9.9, 8.0, 2.08), M.PLASTIC_BLACK, name="sprocketcover", rot_=(0, 0, -10))
    g.cyl(W(8.0, 8.1, 1.5), "z", .5, 1.3, CASE, sides=8, name="starter")
    g.path([W(8.3, 4.9, 2.0), W(8.3, 4.9, 2.65), W(7.5, 5.15, 2.8), W(6.7, 5.35, 3.0)], .26, M.ALU, name="shifter")
    g.cyl(W(6.7, 5.35, 3.35), "z", .2, .7, M.RUBBER, sides=8, name="shifttip")
    # barrel and head, tipped a little forward
    t = dict(rot_=(0, 0, 5), pivot=W(6.1, 7.5))
    g.box(W(4.5, 7.6, -1.5), W(7.9, 10.2, 1.5), CYL.but(name="barrel", pattern=M.fins(.62, .22, dark=.6)), name="barrel", **t)
    g.box(W(4.3, 9.35, -1.66), W(8.1, 9.55, 1.66), M.DARKMETAL, name="gasket", **t)
    g.box(W(4.25, 10.1, -1.62), W(8.05, 11.75, 1.62), CYL, name="head", **t)
    g.box(W(4.2, 10.0, -1.72), W(8.15, 10.2, 1.72), M.DARKMETAL, name="gasket", **t)
    cov = MAG.but(name="valvecover", color=(58, 59, 64), edge=.25)
    g.box(W(4.5, 11.7, -1.45), W(7.8, 12.5, 1.45), cov, name="valvecover", **t)
    for x in (5.15, 7.1):
        q = W(*(np.array([6.1, 7.5]) + r2(5) @ np.array([x - 6.1, 11.85 - 7.5])))
        g.cyl(q, "z", .68, 3.3, cov, sides=8, name="cam", cap=MAG)
    for x in (4.6, 7.75):
        for y in (9.8, 10.5):
            g.box(W(x - .13, y - .13, 1.6), W(x + .13, y + .13, 1.82), M.STEEL, name="headbolt", sym=True, **t)
    g.cyl(W(6.3, 8.9, -1.55), "z", .3, .3, M.BRASS, sides=8, name="plug")
    g.path([W(6.2, 12.6, .3), W(6.8, 13.1, .6), W(8.6, 12.9, 1.0)], .22, M.RUBBER, name="plugwire")
    # intake: boot, throttle body, injector
    g.tube(W(7.4, 10.9), W(8.5, 11.3), .62, M.RUBBER, sides=8, name="boot")
    g.tube(W(8.4, 11.25), W(9.6, 11.7), .78, M.ALU, sides=12, name="throttlebody")
    g.box(W(8.7, 11.0, -1.15), W(9.4, 11.9, -.7), M.PLASTIC_BLACK, name="tps")
    g.box(W(8.6, 12.0, -.2), W(9.1, 12.7, .2), M.ACCENT, name="injector")
    g.tube(W(9.5, 11.65), W(10.8, 12.2), .86, M.RUBBER, sides=8, name="boot")


def exhaust(g):
    w = -3.0
    pts = [(4.5, 11.0, -.6), (3.75, 10.95, -.85), (3.25, 10.45, -1.5), (3.15, 9.6, -2.2), (3.65, 8.9, -2.75), (4.7, 8.6, w), (6.2, 8.95, w), (8.4, 9.95, w),
           (10.4, 10.75, w), (12.6, 11.2, -3.05), (14.4, 11.45, -3.2)]
    P = [W(*p) for p in pts]
    for a, b in zip(P[:-1], P[1:]):
        g.cyl((a + b) / 2, b - a, .46, np.linalg.norm(b - a) + .2, HEADER, sides=6, name="header", caps=False)
    g.cyl((P[0] + P[1]) / 2, P[1] - P[0], .62, .22, M.STEEL, sides=8, name="flange")
    g.tube(P[7] + (P[8] - P[7]) * .2, P[8], .5, M.STEEL, sides=8, name="clampband")
    d = (P[7] - P[6]) / np.linalg.norm(P[7] - P[6])     # heat shield over the bend next to the boot
    g.beam(P[6] + d * .2 + v3((0, .05, -.5)), P[7] - d * .2 + v3((0, .05, -.5)), .16, .72, M.BLACKMETAL.but(name="shield", pattern=lambda c: np.where((c.P[:, 0] / .7) % 1 < .35, .55, 1.1)), name="shield")
    a, b = W(14.2, 11.45, -3.3), W(23.2, 13.95, -3.3)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    g.tube(a, a + d * .7, .62, M.STEEL, sides=8, name="collar")
    g.tube(a + d * .5, a + d * 1.3, .8, M.TITANIUM, sides=8, name="cone")
    for roll, hh, hw in ((0, .98, .46), (90, .98, .64), (33.8, 1.064, .33), (-33.8, 1.064, .33)):      # eight sides, the outer one tall
        e = .01 * abs(roll) / 33.8
        g.beam(a + d * (1.1 + e), b - d * (1.1 + e), 2 * hw, 2 * hh, MUFF, roll=roll, name="silencer", skip=("north", "south"))
    for q in (1.15, L - 1.25):
        g.tube(a + d * q, a + d * (q + .28), 1.04, M.STEEL, sides=8, name="band")
    g.tube(b - d * 1.0, b - d * .35, .9, M.BLACKMETAL, sides=8, name="endcap")
    g.tube(b - d * .5, b, .68, M.BLACKMETAL, sides=8, name="endcap")
    g.tube(b - d * .2, b + d * .45, .34, M.STEEL, sides=8, name="tip", cap=M.BLACKMETAL.but(name="soot", color=(14, 14, 16), edge=0, wear=0))
    g.beam(W(18.6, 13.4, -3.2), W(18.6, 15.0, -1.7), .5, .16, M.ALU, up=(1, 0, 0), name="hanger")


def frame(g):
    g.tube(F(11.35), F(12.8), .72, SPAR, sides=12, name="headtube")
    g.beam(W(1.5, 14.2), W(4.1, 5.2), 1.15, .85, SPAR, up=(1, 0, 0), name="downtube")
    g.box(W(1.0, 13.2, -.62), W(2.5, 15.2, .62), SPAR, rot_=(0, 0, 16), name="gusset")
    g.path([W(3.95, 5.6, .55), W(4.3, 3.9, 1.3), W(6.0, 3.45, 1.55), W(10.2, 3.45, 1.6), W(11.0, 4.1, 1.75)], .55, SPAR, sym=True, name="cradle")
    # twin spars down to the pivot plates
    top = [(1.35, 15.25, .75), (4.4, 14.95, 1.95), (7.4, 13.9, 2.28), (9.8, 12.3, 2.3), (11.35, 9.8, 2.2), (11.9, 7.0, 2.15), (11.6, 4.0, 2.05)]
    bot = [(1.85, 13.55, .75), (4.5, 13.15, 1.95), (6.9, 12.1, 2.28), (8.7, 10.8, 2.3), (9.8, 9.0, 2.2), (9.9, 6.6, 2.15), (9.6, 4.0, 2.05)]
    skin(g, [W(*p) for q in zip(top, bot) for p in q], grid(len(top), 2), SPAR, th=.55, ew=.3, back=False, sym=True, name="spar", along=(1, -.6, 0))
    g.cyl(W(*PIV, 2.2), "z", .62, .4, M.STEEL, sides=6, name="pivotnut", sym=True)
    g.cyl(W(*PIV), "z", .35, 4.4, M.STEEL, sides=8, name="pivotbolt")
    g.box(W(9.9, 3.6, -2.0), W(11.4, 4.6, 2.0), SPAR, name="crossmember")
    g.box(W(10.9, 12.2, -2.1), W(12.0, 13.2, 2.1), SPAR, name="shockmount")
    for p in ((4.9, 13.9, 2.05), (7.2, 12.9, 2.36), (10.6, 8.9, 2.28), (10.8, 5.0, 2.16)):
        g.box(W(*p) - v3((.2, .2, .13)), W(*p) + v3((.2, .2, .13)), M.STEEL, name="fbolt", sym=True, rot_=(0, 0, 25))
    g.beam(W(6.6, 12.7, 1.95), W(6.2, 12.0, 1.4), .7, .25, SPAR, name="headstay", sym=True)
    # skid plate
    sk = M.PLASTIC_BLACK.but(name="skid")
    skin(g, [W(x, y, s * w) for x, y, w in ((3.3, 6.0, 1.1), (3.75, 3.85, 1.7), (5.2, 3.0, 1.9), (9.8, 3.0, 1.9)) for s in (-1, 1)], grid(4, 2), sk, out=(-.5, -1, 0), th=.22, rim=False, name="skid")
    skin(g, [W(5.2, 3.0, 1.9), W(9.8, 3.0, 1.9), W(9.8, 3.9, 2.15), W(5.0, 4.1, 2.15)], [(0, 1, 2, 3)], sk, out=(0, -.3, 1), th=.2, sym=True, name="skidside")
    # subframe
    g.tube(W(11.3, 12.7, 1.75), W(21.5, 15.35, 1.35), .3, SPAR, sides=4, sym=True, name="subframe")
    g.tube(W(11.5, 9.8, 1.85), W(17.8, 14.3, 1.55), .27, SPAR, sides=4, sym=True, name="subframe")
    g.beam(W(20.4, 15.05, -1.4), W(20.4, 15.05, 1.4), .6, .3, SPAR, name="subcross")
    # inner mudguard, following the compressed rear wheel, and the airbox above it
    cx, cy, R = 19.15, 9.6, 5.85
    arc = [(cx - R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a))) for a in (-8, 14, 36, 58, 78)]
    skin(g, [W(x, y, w) for x, y in arc for w in (-1.45, 1.45)], grid(len(arc), 2), M.PLASTIC_BLACK.but(name="mudflap"), out=lambda c: (c[0] - cx, c[1] - cy, 0), th=.15, rim=False, name="mudflap", along=(0, 1, 0))
    air = M.PLASTIC_BLACK.but(name="airbox", pattern=lambda c: np.where((c.P[:, 0] / .9) % 1 < .12, .7, 1.0))
    g.box(W(11.9, 12.6, -1.6), W(14.2, 15.0, 1.6), air, name="airbox")
    g.box(W(14.0, 13.9, -1.57), W(15.8, 15.2, 1.57), air, name="airbox")
    g.box(W(10.6, 11.4, -1.3), W(12.0, 14.6, 1.3), air, name="airbox")
    # foot pegs with cleats and their brackets
    g.box(W(10.8, 5.0, 2.1), W(12.1, 5.9, 2.75), M.DARKMETAL, name="pegbracket", sym=True)
    for x in (10.75, 11.85):
        g.box(W(x, 5.45, 2.7), W(x + .22, 5.85, 5.5), M.STEEL, name="peg", sym=True)
    for w in (3.6, 5.35):
        g.box(W(10.78, 5.5, w), W(12.03, 5.82, w + .2), M.STEEL, name="peg", sym=True)
    for w in (3.1, 4.2, 5.3):
        for x in (10.77, 11.87):
            g.box(W(x, 5.84, w), W(x + .18, 6.04, w + .18), M.STEEL, name="cleat", sym=True)
    # rear brake pedal and master cylinder (right)
    g.path([W(11.0, 5.0, -2.5), W(9.4, 4.6, -2.75), W(8.1, 4.9, -3.1)], .24, M.ALU, h=.4, name="brakepedal")
    g.box(W(7.6, 4.85, -3.6), W(8.2, 5.15, -2.95), M.STEEL, name="pedaltip")
    g.tube(W(11.9, 6.2, -2.6), W(11.5, 8.2, -2.6), .28, M.BLACKMETAL, sides=8, name="rearmaster")
    g.box(W(11.2, 8.3, -2.85), W(11.8, 9.0, -2.35), M.PLASTIC_GREY, name="rearres")
    # radiators, louvres, caps, hoses
    r = dict(rot_=(0, 0, 14), pivot=W(2.6, 12.8, 2.4), sym=True)
    g.box(W(2.1, 10.9, 1.35), W(3.1, 14.7, 3.05), RADCORE, name="radiator", **r)
    g.box(W(1.98, 14.5, 1.3), W(3.22, 15.2, 3.1), M.ALU, name="radtank", **r)
    g.box(W(1.98, 10.5, 1.3), W(3.22, 11.1, 3.1), M.ALU, name="radtank", **r)
    for k in range(5):
        g.box(W(1.75 + .16 * (2 - k), 11.3 + .65 * k, 1.35), W(2.25 + .16 * (2 - k), 11.46 + .65 * k, 3.15), M.PLASTIC_BLACK, name="louvre", rot_=(0, 0, -16), sym=True)
    g.cyl(W(1.95, 15.45, -1.9), "y", .42, .3, M.STEEL, sides=8, name="radcap")
    g.path([W(2.9, 14.2, -1.5), W(3.6, 13.5, 0), W(2.9, 14.2, 1.5)], .42, M.RUBBER, name="crosshose")
    g.path([W(2.9, 10.6, 2.0), W(3.6, 10.3, 1.6), W(4.4, 10.9, 1.3)], .45, M.RUBBER, name="hose")
    # tank between the spars, breather hoses
    tank = M.PLASTIC_BLACK.but(name="tank", color=(54, 55, 60))
    g.box(W(4.2, 12.75, -1.4), W(9.8, 14.2, 1.4), tank, name="tank")
    g.box(W(3.0, 13.9, -1.67), W(8.6, 15.6, 1.67), tank, name="tank")
    g.path([W(8.9, 12.3, -1.3), W(9.8, 10.2, -1.75), W(10.3, 8.4, -1.6)], .18, M.RUBBER, name="vent", sym=True)


TAILC = W(27.0, 16.5)


def bodywork(g, tail_on, brake_on):
    # ---- radiator shrouds: rows front to rear, columns top to bottom
    rows = [[(1.15, 16.1, 2.1), (-0.35, 15.2, 3.0), (0.35, 13.2, 3.55), (2.3, 9.7, 3.2)],
            [(4.3, 16.75, 1.75), (3.6, 15.75, 3.05), (4.0, 13.5, 3.5), (4.7, 10.6, 3.1)],
            [(7.6, 15.85, 1.85), (7.3, 15.2, 2.75), (7.6, 13.5, 3.0), (7.7, 11.75, 2.8)],
            [(11.0, 15.15, 2.0), (11.0, 14.75, 2.4), (11.2, 13.8, 2.6), (11.2, 12.6, 2.5)]]
    skin(g, [W(*p) for r in rows for p in r], grid(4, 4), SHROUD, sym=True, name="shroud", back=UNDER, out=(0, .35, 1))
    # ---- tank cover between the shrouds, filler cap
    tc = PAINT.but(name="tankcover", graphics=pick((lambda c: np.abs(c.P[:, 2] - 8) < .55 + .05 * (5 - c.P[:, 0]), BK)))
    nose = [W(1.15, 16.1, -2.05), W(1.0, 16.5, 0), W(1.15, 16.1, 2.05)]
    skin(g, nose + [W(4.3, 16.75, -1.7), W(4.4, 17.15, 0), W(4.3, 16.75, 1.7), W(5.4, 16.55, -1.7), W(5.6, 17.0, 0), W(5.4, 16.55, 1.7)], grid(3, 3), tc, out=(0, 1, 0), name="tankcover")
    skin(g, nose + [W(1.7, 15.2, -2.0), W(1.6, 15.2, 0), W(1.7, 15.2, 2.0)], grid(2, 3), tc, out=(-1, 0, 0), name="tanknose", along=(0, 0, 1))
    g.cyl(W(3.0, 17.0), (-.18, 1, 0), .72, .5, M.BLACKMETAL, sides=12, name="filler", cap=M.ACCENT)
    g.path([W(3.0, 17.3), W(2.2, 17.75, .1), W(1.6, 17.2, .3), W(1.5, 16.3, .5)], .16, M.RUBBER, name="venthose")
    # ---- seat: crowned, long and flat, kicking up at the tail
    st = [(4.5, 17.2, .85, 1.35, 16.4), (7.6, 16.75, 1.15, 1.85, 15.5), (11.2, 16.3, 1.4, 2.1, 14.9), (15.4, 16.25, 1.45, 2.15, 14.85), (19.2, 16.45, 1.3, 1.95, 15.2), (22.2, 16.75, .95, 1.5, 16.1)]
    V = []
    for x, y, a, b, lo in st:
        V += [W(x, lo, -b), W(x, y - .42, -b), W(x, y, -a), W(x, y, a), W(x, y - .42, b), W(x, lo, b)]
    fs = grid(len(st), 6)
    skin(g, V, [f for k, f in enumerate(fs) if k % 5 in (1, 2, 3)], GRIPPER, out=lambda c: (0, c[1] - 14.8, (c[2] - 8) * 1.2), name="seat", th=.3, rim=False, back=False)
    skin(g, V, [f for k, f in enumerate(fs) if k % 5 in (0, 4)], SEATSIDE, out=lambda c: (0, 0, c[2] - 8), name="seatside", th=.3, back=False)
    n = (len(st) - 1) * 6
    for i, d in ((0, -1), (n, 1)):
        skin(g, V, [(i, i + 1, i + 2, i + 3, i + 4, i + 5)], M.SEAT, out=(d, 0, 0), name="seatend", th=.2, back=False, rim=False, along=(0, 0, 1))
    # ---- side number plates
    L = [(10.9, 15.1, 2.3), (14.6, 15.0, 2.35), (18.9, 15.55, 2.2), (10.9, 12.7, 2.55), (14.4, 12.6, 2.5), (18.2, 14.2, 2.15), (11.9, 11.3, 2.45), (13.6, 11.35, 2.4)]
    skin(g, [W(*p) for p in L], [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6)], SIDEPL, out=(0, 0, 1), sym=True, name="sideplate", back=UNDER)
    # ---- rear fender
    st = [(17.2, 15.5, 2.25, .75), (20.4, 15.95, 2.4, 1.0), (23.2, 16.5, 2.2, 1.0), (25.5, 16.9, 1.8, .8), (27.2, 17.05, 1.25, .4)]
    V = []
    for x, y, w, dr in st:
        V += [W(x, y - dr, -w), W(x, y, -w * .55), W(x, y, w * .55), W(x, y - dr, w)]
    skin(g, V, grid(len(st), 4), RFEND, out=(0, 1, 0), name="rfender", th=.2, ew=.2, back=M.PAINT_DARK.but(density=5))
    # ---- tail lamp
    g.box(W(25.6, 16.2, -.55), W(26.9, 16.75, .55), M.PLASTIC_BLACK, name="lampstalk", rot_=(0, 0, 5))
    C.lamp(g, tail_on, TAILC, 1.3, .42, depth=.35, face="east", lens=M.TAIL, lens_on=M.TAIL_ON, rot_=(0, 0, 8), bezel=.14)
    brake_on.box(TAILC + v3((.02, -.21, -.65)), TAILC + v3((.22, .21, .65)), M.BRAKE_ON, rot_=(0, 0, 8), pivot=tuple(TAILC), name="brakelens")


def swingarm(g):
    arm = SPAR.but(name="arm", color=(168, 171, 177))
    top = [(10.3, 7.55, 2.35), (13.2, 7.2, 2.42), (17.2, 6.45, 2.42), (20.6, 6.15, 2.42)]
    bot = [(10.3, 6.0, 2.35), (13.2, 5.55, 2.42), (17.2, 5.25, 2.42), (20.6, 4.95, 2.42)]
    skin(g, [W(*p) for q in zip(top, bot) for p in q], grid(4, 2), arm, th=.5, ew=.26, sym=True, name="arm")
    g.beam(W(13.0, 6.5, -2.2), W(13.0, 6.5, 2.2), 1.1, .6, arm, name="armbridge")
    g.cyl(W(*PIV), "z", .6, 4.4, arm, sides=8, name="pivottube")
    g.cyl(W(*RA), "z", .28, 5.4, M.STEEL, sides=8, name="axle")
    g.cyl(W(*RA, 2.62), "z", .46, .3, M.STEEL, sides=8, name="axlenut", sym=True)
    g.box(W(18.7, 5.2, 2.4), W(20.5, 6.0, 2.56), M.BLACKMETAL, name="adjuster", sym=True, rot_=(0, 0, -5))
    g.box(W(20.5, 5.25, 2.1), W(20.85, 5.95, 2.5), M.ACCENT, name="endblock", sym=True, rot_=(0, 0, -5))
    # folding passenger pegs on the arms
    g.box(W(16.35, 5.5, 2.4), W(17.45, 6.1, 2.9), M.DARKMETAL, name="pasbracket", sym=True)
    g.box(W(16.5, 5.62, 2.85), W(17.3, 5.98, 5.1), M.DARKMETAL.but(name="paspeg", pattern=lambda c: np.where((c.P[:, 2] / .5) % 1 < .4, .6, 1.1)), name="paspeg", sym=True)
    # chain, slider, guide
    w = 1.7
    g.beam(W(9.4, 7.5, w), W(19.4, 7.7, w), .22, .3, CHAIN, name="chain")
    g.beam(W(9.5, 6.3, w), W(19.4, 3.55, w), .22, .3, CHAIN, name="chain")
    g.beam(W(10.4, 7.75, 1.95), W(13.2, 7.45, 1.95), .5, .25, M.PLASTIC_BLACK, name="slider")
    t = dict(name="guide", rot_=(0, 0, -15))
    g.box(W(16.4, 3.75, 1.5), W(17.8, 5.3, 1.56), M.PLASTIC_BLACK, **t)
    g.box(W(16.4, 3.75, 1.86), W(17.8, 5.3, 2.02), M.PLASTIC_BLACK, **t)
    # rear caliper, hose, disc guard
    t = dict(rot_=(0, 0, 40))
    g.box(W(17.45, 6.0, -1.75), W(18.35, 7.1, -1.1), M.BLACKMETAL.but(name="caliper", edge=.3), name="rcaliper", **t)
    g.box(W(17.6, 6.2, -1.9), W(18.2, 6.9, -1.72), M.ACCENT, name="rcalcap", **t)
    g.path([W(17.6, 7.2, -1.6), W(16.2, 7.15, -2.2), W(13.4, 7.4, -2.3), W(11.8, 7.9, -2.4)], .15, M.RUBBER, name="hose")


def linkage_parts(rocker, rod):
    for w in (-.5, .5):
        rocker.beam(W(*ROCK, w), W(*T0, w), .2, .62, SPAR, name="rocker", ext=.25)
        rocker.beam(W(*ROCK, w * 1.02), W(*S0, w * 1.02), .2, .6, SPAR, name="rocker", ext=.22)
    for p in (ROCK, T0, S0):
        rocker.cyl(W(*p), "z", .25, 1.7, M.STEEL, sides=6, name="rbolt")
    rod.beam(W(*Q0, .78), W(*T0, .78), .2, .45, SPAR, up=(1, 0, 0), sym=True, name="rod", ext=.22)


def shock(top, spr):
    """Damper and reservoir turn about the top mount; the coil and the shaft hang below in their own joint, which is squashed."""
    t, b = W(*TOP), W(*S0)
    L = np.linalg.norm(t - b)
    d = (t - b) / L
    top.cyl(t, "z", .34, 1.5, M.DARKMETAL, sides=8, name="eye")
    top.tube(t - d * .2, t - d * L * .5, .46, M.DARKMETAL, sides=8, name="damper")
    top.cyl(t - d * L * .09, d, .88, .34, M.ACCENT, sides=12, name="perch")
    top.tube(W(12.6, 12.4, -1.1), W(12.95, 9.9, -1.1), .48, M.TITANIUM, sides=8, name="reservoir", cap=M.ACCENT)
    top.beam(t - d * .5, W(12.6, 12.0, -1.0), .4, .4, M.DARKMETAL, name="resneck")
    spr.tube(b + d * .2, b + d * L * .6, .25, M.CHROME, sides=8, name="shaft")
    spr.cyl(b + d * L * .12, d, .84, .3, M.DARKMETAL, sides=12, name="perch")
    C.spring(spr, t, b, r=.74, wire=.3, turns=4, inset=.14, segs=5, mat=M.SPRING.but(name="shockspring", color=(240, 200, 50), ao=.45))


def build():
    v = Vehicle("dirtbike")
    fr = v.group("Frame", (8, 0, 8))
    steer = v.group("Head", F(11), REST).group("Steer", F(11), REST)
    lower = steer.group("ForkLower", F(0), REST)
    wf = lower.group("WheelFront", W(*FA), REST)
    swing = v.group("Swingarm", W(*PIV))
    wr = swing.group("WheelRear", W(*RA))
    rocker, rod = v.group("Rocker", W(*ROCK)), swing.group("LinkRod", W(*Q0))
    lon = steer.group("LightsOn", F(LAMP_S, LAMP_F), REST)
    tail, brk = fr.group("LightsOnTail", TAILC), fr.group("BrakeOn", TAILC)
    stop = v.group("ShockTop", W(*TOP))
    spr = C.spring_group(stop, "ShockSpring", W(*TOP), W(*S0))

    wheels(wf, wr)
    steering(steer, lower, lon)
    engine(fr)
    exhaust(fr)
    frame(fr)
    bodywork(fr, tail, brk)
    swingarm(swing)
    linkage_parts(rocker, rod)
    shock(stop, spr)

    l0 = np.linalg.norm(S0 - TOP)

    def rear(d):
        th, rk, rd, sb = linkage(d)
        l1 = np.linalg.norm(sb - TOP)
        return {"Swingarm": dict(rot=(0, 0, th)), "Rocker": dict(rot=(0, 0, rk)), "LinkRod": dict(rot=(0, 0, rd)), "ShockTop": dict(rot=(0, 0, aim(TOP, S0, sb))),
                "ShockSpring": dict(off=(0, (l0 - l1) * l0 / l1, 0), stretch=(1, l1 / l0, 1))}
    v.susp("susprear", TRAVEL, rear)
    v.susp("suspfront", TRAVEL, lambda d: {"ForkLower": dict(off=(0, d / math.cos(RAKE), 0))})
    v.spin("wheelspinfront", ["WheelFront"])
    v.spin("wheelspinrear", ["WheelRear"])
    v.steer(["Steer"], 28)
    v.toggle("lights", "LightsOn", "LightsOnTail")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=("WheelFront", "WheelRear"), dirt=0.34)
