"""The enduro: an 800-900 cc parallel-twin adventure rally bike. Frame-mounted fairing tower, low-slung tank flanks, luggage."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit.shape import Part, Vehicle, arm_angle, v3
from vkit.skin import skin

AXF, AXR, RW = (-6.72, 6.4), (21.76, 6.4), 6.4
RAKE = 27.0
U = np.array([math.sin(math.radians(RAKE)), math.cos(math.radians(RAKE)), 0.0])   # up along the fork
HEAD = (0.74, 18.5, 8.0)            # point on the steering axis (2 px trail)
PIVOT = (12.5, 8.3)                 # swingarm
TRAVEL = 4.0


def L(x, y, w=0.0):
    """Point w px left of the centre plane."""
    return np.array([x, y, 8.0 + w])


def fork(s, w=0.0, f=0.0):
    """Point s px up the fork from the front axle, w off centre, f px in front of the leg."""
    p = np.array([AXF[0], AXF[1], 8.0 + w]) + U * s
    return p + np.array([-U[1], U[0], 0]) * f


def plate(g, a, b, d, e, th, mat, name="plate", sym=True, grow=0.0, back=True, **kw):
    """Flat panel over the corners a (top front), b (top back), d (bottom front), e (bottom back); the outside is the side of
    (front->back) x (bottom->top); th thick inwards. A tapered outline becomes the mean rectangle."""
    a, b, d, e = (v3(p) for p in (a, b, d, e))
    x = (b - a) + (e - d)
    yv = ((a - d) + (b - e)) / 2
    lx = np.linalg.norm(x) / 2
    x = x / np.linalg.norm(x)
    z = np.cross(x, yv)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    ly = float(yv @ y)
    c = (a + b + d + e) / 4 - z * th / 2
    skip = () if back else ("north",)
    return g._add([Part(g._name(name), c, (lx / 2 + grow, ly / 2 + grow, th / 2), np.stack([x, y, z], 1), mat, skip=skip, **kw)], sym)


def shell(g, rows, mat, sym=True, full=False, flip=False, **kw):
    """Faceted bodywork (vkit.skin) through rows [top -> bottom] of points [front -> back]; None leaves a hole. full: the first
    row is the centre line and the other half is added, otherwise sym adds the mirrored twin. The outside is (front->back) x
    (bottom->top), flip: the other one."""
    if full:
        rows, sym = [[p * [1, 1, -1] + [0, 0, 16] for p in r] for r in rows[:0:-1]] + list(rows), False
    nc = len(rows[0])
    V = [np.zeros(3) if p is None else v3(p) for r in rows for p in r]
    F, C0, N0 = [], [], []
    for r in range(len(rows) - 1):
        for c in range(nc - 1):
            if any(q is None for q in (rows[r][c], rows[r][c + 1], rows[r + 1][c], rows[r + 1][c + 1])):
                continue
            f = (r * nc + c, r * nc + c + 1, (r + 1) * nc + c + 1, (r + 1) * nc + c)
            a, b, e, d = (V[i] for i in f)
            F.append(f)
            C0.append((a + b + d + e) / 4)
            N0.append(np.cross((b - a) + (e - d), (a - d) + (b - e)) * (-1 if flip else 1))
    C0 = np.array(C0)
    kw.setdefault("back", False)
    n0 = len(g.parts)
    out = skin(g, V, F, mat, out=lambda c: N0[int(np.argmin(((C0 - c) ** 2).sum(1)))], sym=sym, **kw)
    for p in g.parts[n0:]:
        if p.occ is None:                  # an edge beam: its inner face is never seen
            p.skip.add("down")
    return out


# ------------------------------------------------------------------------------------------------ materials

_BOLD = {"F": (31, 31, 24, 30, 30, 24, 24), "A": (14, 31, 27, 27, 31, 27, 27), "L": (24, 24, 24, 24, 24, 31, 31), "X": (27, 27, 14, 4, 14, 27, 27)}
NAME = np.array([[int(b) for ch in "FALX" for b in f"{_BOLD[ch][r]:05b}0"][:-1] for r in range(7)], bool)


def _name(c, center, px, slant=0.18):
    """The maker's name in bold italics on a side panel, readable from either side."""
    d = np.where(c.n[2] > 0, 1.0, -1.0)
    i = np.floor((center[1] + 3.5 * px - c.P[:, 1]) / px).astype(int)
    j = np.floor((d * (c.P[:, 0] - center[0]) - slant * (c.P[:, 1] - center[1])) / px + NAME.shape[1] / 2).astype(int)
    ok = (i >= 0) & (i < 7) & (j >= 0) & (j < NAME.shape[1]) & (abs(c.n[2]) > .5)
    out = np.zeros(len(i), bool)
    out[ok] = NAME[i[ok], j[ok]]
    return out


def _livery(c):
    """Rally blocks: a name block in the second colour with letters in the first, framed by accent lines, and an accent wedge on
    the low lobes. Every pair contrasts in all six variants."""
    x, y = c.P[:, 0], c.P[:, 1]
    k = x - 0.6 * (y - 14)                        # slanted cuts
    lo = y - 0.04 * (x - 3)
    out = np.zeros(len(x), int)
    out[((k > -2.9) & (k < -2.45)) | ((k > -3.6) & (k < -3.3))] = 2
    out[(lo < 13.4) & (k < 4.2)] = 3
    out[(lo < 13.4) & (k > 4.6) & (k < 5.0)] = 2
    frame = (lo >= 13.4) & (lo < 17.1) & (k > -2.05) & (k < 7.75)
    out[frame] = 3
    name = (lo >= 13.72) & (lo < 16.8) & (k > -1.7) & (k < 7.4)
    out[name] = 2
    out[name & _name(c, (4.15, 15.35), 0.295)] = 1
    return out


def _tail(c):
    x, y = c.P[:, 0], c.P[:, 1]
    k = x - 0.9 * (y - 16)
    out = np.zeros(len(x), int)
    out[(k > 14.0) & (k < 15.0)] = 2
    out[(k > 15.4) & (k < 15.9)] = 2
    out[k > 16.6] = 3
    out[k > 17.2] = 2
    return out


def _tower(c):
    """Side of the fairing: a slanted white number field, an accent line and a block of the second colour behind it."""
    x, y = c.P[:, 0], c.P[:, 1]
    k = x + 0.5 * (y - 21)
    side = np.abs(c.n[2]) > .8
    out = np.zeros(len(x), int)
    if side:
        out[(k > -0.55) & (k < -0.2)] = 3
        out[(k >= -0.2) & (y > 19.6)] = 2
        box = (k > -4.15) & (k < -0.85) & (y > 20.0) & (y < 23.2)
        out[box] = 5
        out[box & M.lettering("42", (-2.75, 21.6), .40)(c)] = 6
    return out


def _tanktop(c):
    z = np.abs(c.P[:, 2] - 8)
    out = np.zeros(len(z), int)
    out[z < 0.75] = 2
    out[(z > 0.95) & (z < 1.2)] = 3
    return out


SHELL = M.PAINT.but(name="shell", seamless=True, wear=0.05)
UNDER = M.PLASTIC_BLACK.but(name="under", density=2)
LIV = SHELL.but(name="livery", graphics=_livery, asym=True, density=10)
TAILP = SHELL.but(name="tailpaint", graphics=_tail, density=8)
TOWER = SHELL.but(name="tower", graphics=_tower, density=10, asym=True)
TANKTOP = SHELL.but(name="tanktop", graphics=_tanktop, density=8)
GOLD = M.Mat("gold", (186, 142, 62), grain=0.04, edge=0.18, reflect="medium")
CARBON = M.Mat("carbon", (44, 46, 52), pattern=lambda c: np.where(((c.P[:, 0] + c.P[:, 1]) * 1.6 % 1 < .5) ^ ((c.P[:, 2] - c.P[:, 1]) * 1.6 % 1 < .5), 0.82, 1.12),
               grain=0.03, edge=0.18)
RAD = M.Mat("radiator", (84, 88, 94), pattern=lambda c: np.where((c.P[:, 1] / 0.5) % 1 < 0.5, 0.45, 1.1), grain=0.05, edge=0.1)
CASE = M.ALU.but(name="case", pattern=M.brushed(0, 0.06), grain=0.03, wear=0.03, color=(172, 175, 179))
BAG = M.Mat("bag", (54, 58, 54), pattern=lambda c: 0.88 + 0.24 * M.vnoise(c.P * [1, 1, .45], 1.3, 8), grain=0.07, mottle=0.08, edge=0.12)
STRAP = M.Mat("strap", (32, 32, 34), grain=0.08, edge=0.1)
COVER = M.Mat("cover", (150, 120, 80), grain=0.05, mottle=0.06, edge=0.2, wear=0.04, ao=0.6, dirt=0.7, reflect="weak")      # bronze magnesium
PIPE = M.EXHAUST.but(name="pipe", color=(156, 134, 116))
FRAMEP = M.FRAME.but(name="framep", color=(58, 60, 66))
TRELLIS = M.PAINT.but(name="trellis", wear=0.0, reflect=None)
CRANK = M.CASTALU.but(name="crank", color=(136, 139, 145), ao=0.65)
CRASH = M.Mat("crash", (46, 47, 52), grain=0.03, edge=0.24, wear=0.2, reflect="weak")


def lens_mat(name, cx, cy, r, on):
    """Round LED lens on one flat face: circle cut out with alpha, three projector eyes and a ring."""
    def rr(c):
        return np.hypot(c.P[:, 2] - 8 - cx, (c.P[:, 1] - cy) * 1.03)

    def pat(c):
        q = rr(c) / r
        z, y = (c.P[:, 2] - 8 - cx) / r, (c.P[:, 1] - cy) / r
        eye = np.minimum.reduce([np.hypot(z - .42 * math.cos(t), y - .42 * math.sin(t)) for t in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6)])
        if on:
            return np.where(q > .84, 1.0, np.where(eye < .34, 1.05, 0.84))
        return np.where(q > .84, 1.12, np.where(eye < .16, 1.2, np.where(eye < .34, 0.8, 0.36)))
    b = M.LAMP_ON if on else M.LAMP
    return b.but(name=name, pattern=pat, alpha=lambda c: rr(c) < r, density=9)


def _tft(c):
    """Navigation screen: a map with a route line, a speed read-out and a bar."""
    s, t = c.st[:, 0], c.st[:, 1]
    w, h = c.size
    out = np.tile(np.array([26.0, 40, 52]), (len(s), 1))
    out[M.vnoise(np.stack([s, t, s * 0], 1), 0.9, 4) > 0.55] = (34, 62, 56)
    out[np.abs(t - h * .75 + .55 * np.sin(s * 1.9) + 0.25 * s) < 0.13] = (255, 150, 40)
    out[np.hypot(s - w * .5, t - h * .62) < .2] = (245, 250, 255)
    out[(t < h * .24)] = (14, 17, 22)
    m = M.text_mask("84")
    i, j = np.floor((t - .08) / .11).astype(int), np.floor((s - .15) / .11).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < m.shape[0]) & (j < m.shape[1])
    q = np.zeros(len(s), bool)
    q[ok] = m[i[ok], j[ok]]
    out[q] = (240, 245, 250)
    out[(t > .2) & (t < .45) & (s > w * .5) & (s < w * .86)] = (60, 210, 110)
    return out


def _saddle(c):
    """Grippy cover: cross ribs on the middle, stitched seams along both sides."""
    x, z = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    m = np.where((z < 1.15) & ((x / .8) % 1 < .22), 0.72, 1.0) * np.where(z > 1.35, 0.86, 1.06)
    out = np.full((len(x), 3), np.nan)
    out[(np.abs(z - 1.38) < .07) & ((x / .55) % 1 < .6)] = (168, 164, 154)
    return m, out


SADDLE = M.SEAT.but(name="saddle", pattern=_saddle, density=8, seamless=True, color=(50, 50, 55))
SEATSIDE = M.SEAT.but(name="seatside", pattern=None, color=(36, 36, 40), seamless=True)


def _smoke(c):
    """Smoked screen: dark tint, lighter towards the top, one broad and one thin reflection running across all panes."""
    y, z = c.P[:, 1], c.P[:, 2] - 8
    k = z - .7 * (y - 27)
    m = 0.82 + 0.5 * M.smooth(y, 25.5, 29.0)
    m = np.where((k > -.75) & (k < -.1), m * 1.75 + .25, m)
    return np.where((k > .25) & (k < .42), m * 1.5 + .2, m)


SMOKE = M.Mat("smoke", (46, 52, 61), pattern=_smoke, grain=0.01, mottle=0.02, edge=0.0, ao=0.3, dirt=0.2, density=8, reflect="medium", seamless=True)
SMOKERIM = M.Mat("smokerim", (104, 114, 126), grain=0.02, edge=0.1, ao=0.3, dirt=0.2, reflect="medium")
RAILS = M.Mat("rails", (112, 116, 123), grain=0.04, edge=0.2, wear=0.0, ao=0.6, reflect="weak")
TFT = M.Mat("tft", (26, 40, 52), pattern=_tft, grain=0, mottle=0, edge=0, ao=0.1, dirt=0, glow=90, density=10)


# ------------------------------------------------------------------------------------------------ build

def build():
    v = Vehicle("enduro")
    body = v.group("Body", (8, 8, 8))
    head = v.group("Head", HEAD, (0, 0, -RAKE))
    steer = head.group("Steer", HEAD, (0, 0, -RAKE))
    low = steer.group("ForkLower", fork(0), (0, 0, -RAKE))
    wf = low.group("WheelFront", L(*AXF), (0, 0, -RAKE))
    swing = v.group("Swingarm", L(*PIVOT))
    wr = swing.group("WheelRear", L(*AXR))
    on = body.group("LightsOn", L(-5, 21))
    brk = body.group("BrakeOn", L(30, 17))
    wheels(wf, wr)
    front(steer, low)
    bars(steer)
    chassis(body)
    engine(body)
    exhaust(body)
    tank(body)
    tower(body, on)
    seat(body)
    tail(body, on, brk)
    luggage(body)
    spr, st, sb = swingarm(body, swing)

    v.spin("wheelspinfront", ["WheelFront"])
    v.spin("wheelspinrear", ["WheelRear"])
    v.steer(["Steer"])
    k = 1 / U[1]
    v.susp("suspfront", TRAVEL, lambda d: {"ForkLower": dict(off=(0, d * k, 0))})

    def rear(d):
        a = arm_angle(PIVOT, AXR, d)
        t = math.radians(a)
        q = sb[:2] - v3(PIVOT)
        bn = np.array([PIVOT[0] + q[0] * math.cos(t) - q[1] * math.sin(t), PIVOT[1] + q[0] * math.sin(t) + q[1] * math.cos(t), sb[2]])
        return {"Swingarm": dict(rot=(0, 0, a)), "ShockSpring": C.shock_pose(spr, st, sb, st, bn)}
    v.susp("susprear", TRAVEL, rear)
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=("WheelFront", "WheelRear"), dirt=0.3)


def wheels(wf, wr):
    c = L(*AXF)
    C.wire_wheel(wf, c, RW, 1.9, 4.75, knobs=16, knob=0.5, spokes=10, rim=GOLD, hub=M.CASTALU, hub_r=0.75, hub_w=2.2, sides=18)
    for s in (-1, 1):
        C.brake_disc(wf, c + (0, 0, s * 1.28), 2.75, outer=s)
    c = L(*AXR)
    C.wire_wheel(wr, c, RW, 2.9, 4.2, knobs=16, knob=0.6, spokes=10, rim=GOLD, hub=M.CASTALU, hub_r=1.05, hub_w=2.8, sides=18)
    C.brake_disc(wr, c - (0, 0, 1.75), 2.2, outer=-1)
    spk = c + (0, 0, 1.95)
    wr.ring(spk, "z", 2.35, 0.55, 0.2, M.STEEL, sides=12, name="sprocket")
    wr.radial(tuple(spk), "z", 5, lambda h: h.beam(spk + (0, .5, 0), spk + (0, 1.95, 0), .5, .16, M.DARKMETAL, up=(0, 0, 1), name="spider"))
    trim(wf)
    trim(wr)


def trim(wheel):
    """Leaves out faces nobody sees: the bore of the tyre under the rim, the inner edges of the sidewalls, the wheel side of the discs."""
    for p in wheel.parts:
        n = p.name
        if n.startswith(("carcass", "sidewall")):
            p.skip.add("down")
        elif n.startswith(("knob", "shoulder")):       # flanks of the lugs inside the narrow grooves between the rows
            dz = p.c[2] - 8
            p.skip |= {"north", "south"} if abs(dz) < .1 else {"north" if dz > 0 else "south"}
        elif n.startswith(("sprocket", "rimlip")):
            p.skip.add("down")
        elif n.startswith("disc"):
            p.skip |= {"down", "west" if p.c[2] > 8 else "east"}


def front(steer, low):
    """Upside-down fork: outer tubes in the clamps (steer), chromed inner legs, axle lugs, guards and calipers (low)."""
    w = 2.15
    steer.tube(fork(5.6, w), fork(14.3, w), 0.64, GOLD, sides=12, name="forkouter", sym=True, ao=False)
    steer.cyl(fork(5.75, w), U, 0.74, 0.4, M.BLACKMETAL, sides=8, name="seal", sym=True)
    steer.cyl(fork(14.35, w), U, 0.46, 0.35, M.PAINT.but(name="cap"), sides=8, name="cap", sym=True)
    low.tube(fork(0.2, w), fork(10.15, w), 0.44, M.CHROME, sides=8, name="forkinner", sym=True, ao=False)
    low.box(fork(0, w) - (.62, .85, .5), fork(0, w) + (.62, .95, .5), M.CASTALU, rot_=(0, 0, -RAKE), name="axlelug", sym=True)
    low.cyl(L(*AXF), "z", 0.34, 5.5, M.STEEL, sides=8, name="axle")
    low.cyl(L(AXF[0], AXF[1], 2.72), "z", 0.5, 0.18, M.DARKMETAL, sides=8, name="axlenut", sym=True)
    # calipers behind the legs, gripping the discs
    cal = fork(1.95, 1.62, -1.35)
    low.box(cal - (.62, 1.0, .40), cal + (.62, 1.0, .40), M.DARKMETAL, rot_=(0, 0, -RAKE), name="caliper", sym=True)
    low.box(cal - (.40, .78, -.38), cal + (.34, .78, .62), M.BLACKMETAL, rot_=(0, 0, -RAKE), name="pistons", sym=True)
    low.beam(fork(1.4, w, -.4), cal + (0, -.4, .25), .34, .5, M.CASTALU, name="calbracket", sym=True)
    # fork guards: front shell and outer wing
    
    def gg(c):
        s = (c.P - [AXF[0], AXF[1], 8]) @ U
        return np.where((s > 3.2) & (s < 4.2), 1, np.where((s > 4.5) & (s < 4.8), 3, 0))
    g = M.PAINT2.but(name="guard", graphics=gg, density=8, seamless=True)
    shell(low, [[fork(8.8, 2.95, -.45), fork(8.2, 2.95, .55), fork(8.2, 1.7, 1.0)][::-1], [fork(1.0, 2.95, -.2), fork(.9, 2.95, .95), fork(.9, 1.6, 1.35)][::-1]], g,
          name="guard", th=.2, ew=.18, back=UNDER, along=U)
    low.path([cal + (.5, 1.0, .3), fork(4.4, 2.75, -.85), fork(7.4, 2.75, -.75)], .22, M.RUBBER, name="brakeline", sym=True)
    # triple clamps
    for s, t, mat in ((11.1, .85, M.CASTALU), (13.35, .65, M.DARKMETAL)):
        p = fork(s, w)
        steer.cyl(p, U, 0.80, t, mat, sides=8, name="clampring", sym=True)
        q = fork(s, 0, -.75)
        steer.box(q - (1.15, t / 2 - .04, 2.0), q + (.75, t / 2 - .04, 2.0), mat, rot_=(0, 0, -RAKE), name="clamp")
        steer.box(p - (1.15, .12, .16), p + (-.75, .12, .16), M.STEEL, rot_=(0, 0, -RAKE), name="pinch", sym=True)
    steer.cyl(v3(HEAD) + U * .55, U, .55, .4, M.STEEL, sides=8, name="stemnut")
    # high front fender: arched in segments, a spine and turned-down edges
    P = [(-12.9, 15.7, .75), (-11.5, 16.75, 1.15), (-8.8, 17.9, 1.55), (-4.6, 18.0, 1.75), (-1.2, 16.65, 1.6), (0.7, 15.0, 1.3)]

    def fg(c):
        z = np.abs(c.P[:, 2] - 8)
        k = c.P[:, 0] + .5 * z
        return np.where(z < .55, 2, np.where((k > -8.6) & (k < -7.7), 3, 0))
    fm = SHELL.but(name="fender", graphics=fg, density=8)
    top = [[L(x, y, 0) for x, y, _ in P], [L(x, y - .12, h * .62) for x, y, h in P], [L(x + .15, y - .75, h + .05) for x, y, h in P]]
    shell(steer, top, fm, full=True, name="fender", crease=12, th=.24, ew=.2, back=UNDER)
    steer.box(L(-2.6, 16.6, -1.1), L(.2, 17.0, 1.1), M.PLASTIC_BLACK, rot_=(0, 0, -24), name="fendermount")


def bars(steer):
    y = 19.55
    ctr = L(1.7, y)
    steer.box(L(.95, 18.75, .85), L(2.35, 19.5, 1.45), M.DARKMETAL, name="riser", sym=True)
    steer.box(L(1.1, 19.3, .8), L(2.3, 20.0, 1.5), M.CASTALU, name="barclamp", sym=True)
    C.bolt_row(steer, L(1.35, 20.0, 1.15), L(2.05, 20.0, 1.15), 2, .2, sym=True)
    P = [ctr, L(1.7, y, 1.5), L(2.6, y + .2, 2.35), L(3.55, y - .15, 6.9)]
    steer.path([P[0], P[1], P[2]], .52, M.BLACKMETAL, round_=True, name="bar", sym=True)
    a, b = P[2], P[3]
    d = (b - a) / np.linalg.norm(b - a)
    steer.tube(a, b, .24, M.BLACKMETAL, sides=8, name="barend", sym=True)
    steer.tube(a + d * .75, b, .40, M.GRIP, sides=8, name="grip", sym=True)
    steer.cyl(a + d * .72, d, .56, .16, M.RUBBER, sides=8, name="flange", sym=True)
    steer.box(a + d * .32 - (.36, .42, .30), a + d * .32 + (.36, .42, .30), M.PLASTIC_BLACK, name="switch", sym=True)
    steer.box(a + d * .32 + (.2, .05, -.12), a + d * .32 + (.48, .28, .12), M.PAINT.but(name="kill"), name="button")
    # levers, master cylinders
    steer.path([a + d * .3 + (-.35, 0, 0), a + d * 1.0 + (-.95, -.05, 0), b + (-1.05, -.15, -.9)], .24, M.ALU, h=.34, name="lever", sym=True)
    steer.box(a + (-1.0, .05, -.35), a + (-.25, .75, .45), M.DARKMETAL, name="master", sym=True)
    steer.box(a + (-.95, .72, -.30), a + (-.30, .88, .40), M.BLACKMETAL, name="masterlid", sym=True)
    # hand guards: alloy bow and a swept shell in three facets with a wind wing
    steer.path([b + (0, 0, .15), b + (-1.3, .05, .35), L(1.0, y + .1, 6.4), L(.85, y + .15, 4.2), L(2.65, y + .15, 3.2)], .3, M.ALU, h=.42, name="bow", sym=True)
    hg = SHELL.but(name="handguard", density=8, graphics=lambda c: np.where(c.P[:, 1] < y - .25, 2, np.where(c.P[:, 1] < y + .02, 3, 0)))
    S = [(.55, 4.1, 1.0, .4), (.35, 5.0, 1.4, .9), (.62, 6.2, 1.35, .95), (1.9, 7.35, .95, .7)]      # x, half z, up, down
    grid = [[L(x + .45, y + u, z) for x, z, u, _ in S], [L(x, y + .1, z) for x, z, _, _ in S], [L(x + .3, y - dn, z) for x, z, _, dn in S]]
    shell(steer, grid, hg, name="handguard", along=(.2, 0, 1), crease=30, th=.18, ew=.18, back=UNDER)
    # mirrors
    steer.path([a + (-.1, .35, .3), L(2.2, 22.0, 4.3), L(1.9, 23.4, 5.6)], .24, M.BLACKMETAL, name="mirrorarm", sym=True)
    m = L(1.75, 24.0, 6.3)
    steer.box(m - (.3, .72, 1.25), m + (.15, .72, 1.25), M.PLASTIC_BLACK, rot_=(0, 12, 0), name="mirror", sym=True)
    steer.box(m + (.13, -.58, -1.1), m + (.22, .58, 1.1), M.MIRROR, rot_=(0, 12, 0), pivot=tuple(m), name="mirrorglass", sym=True)
    # cables and hoses to the fairing / down the frame
    steer.path([a + (-.6, .1, .1), L(.4, 20.2, 2.4), L(-.2, 19.6, 1.5), L(.4, 17.6, 1.35)], .2, M.RUBBER, name="cable", sym=True)


def chassis(b):
    hd = v3(HEAD)
    b.tube(hd - U * 2.2, hd - U * .55, .62, FRAMEP, sides=12, name="headstock")
    # trellis
    for pts in ([(.6, 17.6, .6), (4.0, 15.6, 2.35), (10.6, 14.4, 2.35), (12.6, 8.4, 2.5)],
                [(.0, 16.4, .6), (3.6, 13.0, 2.3), (9.8, 10.4, 2.6), (12.4, 7.4, 2.5)],
                [(3.8, 15.5, 2.35), (3.6, 13.0, 2.3)], [(3.8, 13.0, 2.35), (7.6, 14.9, 2.35), (9.6, 10.6, 2.5), (10.8, 14.2, 2.35)]):
        b.path([L(*p) for p in pts], .54, TRELLIS, name="frame", sym=True)
    b.box(L(11.4, 6.2, 1.9), L(13.5, 10.6, 2.75), M.CASTALU, name="pivotplate", sym=True)
    b.cyl(L(*PIVOT, 3.3), "z", .62, 1.4, M.DARKMETAL, cap=M.STEEL, sides=8, name="pivotbolt", sym=True)
    # subframe
    b.path([L(10.8, 14.3, 2.3), L(17.0, 16.4, 2.5), L(26.5, 18.2, 2.3)], .46, FRAMEP, name="subframe", sym=True)
    b.path([L(12.4, 10.3, 2.5), L(15.6, 13.2, 2.6), L(19.0, 16.8, 2.5)], .46, FRAMEP, name="substrut", sym=True)
    # skid plate: aluminium, folded up in front, ribs and bolts
    al = M.ALU.but(name="skid", pattern=M.brushed(0, .06), wear=.12, wear_color=(120, 116, 108), color=(182, 184, 187), ao=0.55, dirt=0.6)
    b.box(L(4.6, 3.8, -1.6), L(10.6, 3.96, 1.6), M.PLASTIC_BLACK, name="skidwear")
    S = [(1.9, 8.6, 1.5, 2.5), (2.4, 6.2, 2.0, 2.95), (3.9, 4.1, 2.0, 2.75), (11.6, 4.1, 2.0, 2.75)]
    shell(b, [[L(x, y, 0) for x, y, _, _ in S], [L(x, y, w) for x, y, w, _ in S]], al, full=True, flip=True, name="skid", along=(0, 0, 1), back=UNDER)
    shell(b, [[L(x + dx, y + dy, w) for (x, y, _, w), (dx, dy) in zip(S, ((1.6, -.3), (1.5, .4), (.4, 2.2), (-.3, 2.0)))], [L(x, y, w0) for x, y, w0, _ in S]], al, name="skidside", back=UNDER)
    b.box(L(4.6, 4.3, -1.6), L(11.0, 4.75, 1.6), M.BLACKMETAL, name="sump")
    C.bolt_row(b, L(4.6, 5.75, 2.93), L(10.6, 5.65, 2.93), 2, .26, M.DARKMETAL, sym=True)
    # crash bars, wrapped round the flanks in front of the legs
    cb = CRASH
    b.path([L(3.4, 5.2, 2.9), L(1.5, 7.6, 4.2), L(0.9, 10.2, 5.1), L(1.5, 12.5, 5.75), L(5.0, 12.2, 5.8), L(6.9, 9.6, 5.1), L(7.5, 6.2, 3.1)], .54, cb,
           round_=True, name="crash", sym=True)
    b.path([L(0.9, 10.2, 5.1), L(1.0, 9.9, 0)], .46, cb, round_=True, name="crashx", sym=True)
    b.box(L(2.1, 11.95, 5.95), L(4.3, 12.8, 6.22), M.PLASTIC_BLACK, name="slider", sym=True)
    # foot pegs, controls
    x, yy, w0, w1 = 10.2, 6.75, 2.9, 5.6
    b.box(L(x - .75, yy - .22, w0 + .4), L(x + .75, yy + .18, w1), M.DARKMETAL, name="peg", sym=True)
    for i in range(3):
        b.box(L(x - .62 + i * .55, yy + .14, w0 + .6), L(x - .48 + i * .55, yy + .36, w1 - .08), M.STEEL, name="pegtooth", sym=True)
    b.box(L(x - .4, yy - .7, w0 - .4), L(x + .7, yy + .5, w0 + .5), M.CASTALU, name="pegmount", sym=True)
    b.path([L(9.6, 7.3, 3.2), L(7.6, 7.1, 3.5), L(6.9, 7.2, 3.6)], .34, M.ALU, name="gearlever")
    b.tube(L(6.9, 7.25, 3.4), L(6.9, 7.25, 4.5), .28, M.RUBBER, sides=4, name="geartip")
    b.path([L(10.6, 7.2, -3.3), L(8.2, 6.6, -3.6), L(7.0, 6.9, -3.8)], .34, M.ALU, name="brakepedal")
    b.box(L(6.5, 6.8, -4.6), L(7.3, 7.1, -3.6), M.STEEL, name="brakepad")
    # passenger pegs on alloy hangers
    b.path([L(16.2, 13.8, 2.6), L(18.0, 10.8, 3.2), L(19.3, 8.3, 3.4)], .6, M.CASTALU, h=.7, name="hanger", sym=True)
    b.path([L(17.2, 16.0, 2.6), L(19.0, 10.8, 3.2)], .45, M.CASTALU, name="hanger2", sym=True)
    b.box(L(18.5, 7.75, 3.2), L(19.8, 8.15, 5.6), M.RUBBER, name="ppeg", sym=True)
    # side stand, folded up on the left
    b.path([L(11.6, 5.6, 3.1), L(16.4, 5.3, 3.6)], .5, M.DARKMETAL, name="stand")
    b.box(L(16.0, 4.9, 3.1), L(17.2, 5.25, 4.2), M.DARKMETAL, name="standfoot")


def engine(b):
    """Liquid-cooled parallel twin, cylinders canted forwards."""
    b.box(L(4.6, 4.7, -2.1), L(12.2, 9.0, 2.1), CRANK, name="crankcase")
    b.box(L(9.0, 8.8, -1.9), L(12.0, 10.4, 1.9), CRANK, name="gearbox")
    b.box(L(4.4, 6.85, -2.2), L(12.3, 7.1, 2.2), M.CASTALU, name="split")
    # cylinders + head, tilted 12 deg forwards
    c = L(7.0, 9.0)
    t = (0, 0, 12)
    b.box(L(4.9, 8.8, -2.35), L(8.9, 11.4, 2.35), M.CASTALU.but(name="cyl", pattern=M.fins(1.1, .18, 1, .6)), rot_=t, pivot=c, name="cylinder")
    b.box(L(4.7, 11.4, -2.5), L(9.1, 11.6, 2.5), M.DARKMETAL, rot_=t, pivot=c, name="gasket")
    b.box(L(4.6, 11.6, -2.45), L(9.2, 13.6, 2.45), M.CASTALU, rot_=t, pivot=c, name="cylhead")
    b.box(L(4.8, 13.6, -2.3), L(9.0, 14.5, 2.3), M.BLACKMETAL, rot_=t, pivot=c, name="camcover")
    C.bolt_row(b, L(5.0, 11.9, 2.5), L(8.2, 12.6, 2.5), 3, .3, M.STEEL, sym=True)
    # right: clutch cover, water pump;  left: alternator cover, sprocket cover
    b.cyl(L(9.2, 6.9, -2.35), "z", 1.95, .9, COVER, cap=COVER, sides=20, name="clutch")
    b.cyl(L(9.2, 6.9, -2.85), "z", 1.35, .25, M.CASTALU, sides=16, name="clutchcap", ao=False)
    b.radial(tuple(L(9.2, 6.9, -2.85)), "z", 4, lambda h: h.box(L(9.05, 8.45, -2.92), L(9.35, 8.75, -2.7), M.STEEL, name="cbolt"))
    b.box(L(5.0, 5.0, -2.6), L(8.4, 8.2, -2.05), COVER, name="casecover")
    b.cyl(L(5.7, 7.4, -2.65), "z", .85, .7, M.CASTALU, sides=12, name="pump")
    b.path([L(5.7, 7.6, -3.0), L(4.2, 8.6, -3.2), L(3.3, 11.2, -2.9)], .5, M.RUBBER, name="hose")
    b.cyl(L(6.6, 6.9, 2.35), "z", 1.8, .9, COVER, sides=20, name="alternator")
    b.cyl(L(6.6, 6.9, 2.85), "z", 1.1, .2, M.BLACKMETAL, sides=16, name="altcap", ao=False)
    b.radial(tuple(L(6.6, 6.9, 2.85)), "z", 4, lambda h: h.box(L(6.46, 8.25, 2.7), L(6.74, 8.53, 2.9), M.STEEL, name="abolt"))
    b.box(L(9.3, 5.6, 2.0), L(12.6, 9.6, 2.55), M.BLACKMETAL, name="sprocketcover")
    for k in range(3):
        b.box(L(9.8, 6.4 + k * .9, 2.5), L(12.0, 6.8 + k * .9, 2.68), M.ENGINE, name="rib")
    b.cyl(L(4.5, 6.0, 1.0), "x", .7, .8, M.BLACKMETAL, sides=12, name="oilfilter")
    # throttle bodies, airbox, electrics behind the cylinders
    b.box(L(8.2, 12.2, -2.0), L(10.4, 13.6, 2.0), M.DARKMETAL, rot_=(0, 0, 14), name="throttle")
    b.box(L(9.8, 10.4, -2.1), L(13.1, 16.4, 2.1), M.PLASTIC_BLACK, name="airbox")
    b.box(L(10.2, 11.0, 2.1), L(12.8, 13.6, 2.35), M.PLASTIC_GREY, name="airlid", sym=True)
    # radiators with guards, hoses into the head
    r = L(2.9, 12.9, 2.35)
    q = (0, 8, 12)
    b.box(r - (.42, 2.9, 1.65), r + (.42, 2.9, 1.65), RAD, rot_=q, name="radiator", sym=True)
    for yy in (-2.95, 2.95):
        b.box(r + (-.5, yy - .3, -1.7), r + (.5, yy + .3, 1.7), M.CASTALU, rot_=q, pivot=tuple(r), name="radtank", sym=True)
    for zz in (-.8, .8):
        b.box(r + (-.66, -2.8, zz - .09), r + (-.52, 2.8, zz + .09), M.BLACKMETAL, rot_=q, pivot=tuple(r), name="radguard", sym=True)
    b.path([L(3.2, 15.6, 2.0), L(5.2, 14.9, 2.2), L(6.2, 13.8, 2.0)], .55, M.RUBBER, name="hose", sym=True)
    b.box(L(2.1, 8.6, -.9), L(2.6, 10.6, .9), M.PLASTIC_BLACK, name="horn")


def exhaust(b):
    for s in (-1.15, 1.15):
        b.path([L(4.9, 11.2, s), L(3.6, 10.6, s), L(3.1, 9.0, s), L(3.5, 6.2, s * .9)], .95, PIPE, round_=True, name="header")
        b.beam(L(3.5, 6.2, s * .9), L(4.4, 5.0, s * .6 - .6), .9, .9, PIPE, name="header")
        b.cyl(L(4.8, 11.1, s), (1, .45, 0), .72, .3, M.STEEL, sides=8, name="flange")
    b.path([L(4.4, 5.1, -1.6), L(9.4, 5.0, -2.7), L(12.4, 5.7, -3.2), L(15.2, 7.4, -3.7), L(18.4, 9.3, -4.3)], 1.15, PIPE, round_=True, name="midpipe")
    p, q = L(18.2, 9.3, -4.35), L(30.2, 13.0, -4.6)
    d = (q - p) / np.linalg.norm(q - p)
    b.cyl(p + d * .3, d, 1.0, 1.0, M.STEEL, sides=12, name="cone")
    b.cyl(p + d * 1.0, d, 1.3, .6, M.DARKMETAL, sides=16, name="band")
    b.cyl(p + d * 5.7, d, 1.5, 9.2, M.TITANIUM.but(name="silencer", pattern=M.brushed(1, .05), color=(142, 141, 152)), sides=16, name="silencer")
    for s in (8.6,):
        b.cyl(p + d * s, d, 1.56, .4, M.DARKMETAL, sides=16, name="band")
    b.cyl(p + d * 10.7, d, 1.38, 1.1, M.BLACKMETAL, sides=16, name="endcap")
    b.cyl(p + d * 11.35, d, .75, .5, M.STEEL, cap=M.Mat("soot", (14, 13, 13), grain=.05, edge=0), sides=12, name="tip")
    # heat shield with slots
    up = np.array([-d[1], d[0], 0])

    def slots(c):
        s, t = c.st[:, 0], c.st[:, 1]
        return np.where(((s / 1.1) % 1 < .55) & (np.abs(t - c.size[1] / 2) < .22) & (s > 1.0) & (s < c.size[0] - 1.0), .3, 1.0)
    sh = M.Mat("shield", (40, 41, 46), pattern=slots, grain=.04, edge=.2)
    o = np.array([0, 0, -1.0])
    a, e = p + d * 2.0, p + d * 8.0
    plate(b, e + o * 1.62 + up * .62, a + o * 1.62 + up * .62, e + o * 1.62 - up * .72, a + o * 1.62 - up * .72, .14, sh, name="shield", sym=False)
    plate(b, e + o * .95 + up * 1.42, a + o * .95 + up * 1.42, e + o * 1.62 + up * .62, a + o * 1.62 + up * .62, .14, sh, name="shield", sym=False)
    b.path([p + d * 8.6 + up * 1.4, L(25.2, 17.1, -2.6)], .4, M.DARKMETAL, name="hanger")


def tank(b):
    """Tank and flanks: one sculpted skin from the filler cap over the shoulder down to the low side lobes."""
    X = (3.2, 5.2, 7.3, 9.5)
    top = [[(0, 18.75), (0, 19.8), (0, 20.0), (0, 18.6)], [(1.6, 18.65), (1.7, 19.6), (1.6, 19.75), (1.3, 18.45)],
           [(3.1, 18.5), (2.85, 18.65), (2.5, 18.5), (1.95, 17.55)]]
    shell(b, [[L(x, y, w) for x, (w, y) in zip(X, r)] for r in top], TANKTOP, full=True, name="tanktop", crease=20)
    b.box(L(3.2, 14.6, -2.4), L(8.2, 17.4, 2.4), M.PLASTIC_BLACK, name="tankcore")
    F = [[(-2.9, 19.4, 3.15), (-1.2, 19.3, 3.35), (0.6, 19.0, 3.45), (3.6, 18.55, 3.15), (6.3, 18.6, 2.7), (8.2, 18.1, 2.35), (9.8, 17.4, 1.9)],
         [(-3.2, 18.5, 3.4), (-1.4, 17.4, 3.95), (1.0, 17.1, 4.3), (3.8, 16.9, 4.65), (6.2, 16.8, 4.25), (8.2, 16.6, 3.0), (9.8, 16.4, 2.3)],
         [None, (-1.2, 15.9, 3.6), (0.3, 14.3, 4.3), (3.6, 14.0, 5.1), (6.2, 14.0, 4.7), (8.2, 14.3, 3.2), (9.7, 14.8, 2.5)],
         [None, None, (1.0, 12.4, 4.3), (3.6, 11.4, 5.0), (6.1, 11.4, 4.7), (7.7, 12.2, 3.5), None],
         [None, None, (1.9, 10.4, 3.7), (3.8, 8.9, 4.3), (6.0, 9.0, 4.15), None, None]]
    shell(b, [[q and L(*q) for q in r] for r in F], LIV, name="flank", crease=20, back=UNDER)
    # dark cover between the flanks, under the bars
    shell(b, [[L(1.7, 17.2, 0), L(3.3, 18.5, 0)], [L(1.6, 17.0, 1.6), L(3.3, 18.4, 1.7)], [L(1.4, 17.3, 3.3), L(3.6, 18.1, 3.1)]], M.PLASTIC_BLACK, full=True, name="cover", rim=False)
    # filler cap
    b.cyl(L(6.1, 19.95, 0), "y", .95, .35, M.BLACKMETAL, cap=M.ALU, sides=12, name="filler")
    b.cyl(L(6.1, 20.16, 0), "y", .62, .16, M.DARKMETAL, sides=8, name="fillerlock")


def tower(b, on):
    """Rally fairing: tall lamp mask with stacked lamps, side cowls, clear screen and the navigation tower behind it."""
    b.path([L(.5, 17.4, .5), L(-2.6, 18.9, 1.2), L(-4.6, 19.6, 1.3)], .42, FRAMEP, name="carrier", sym=True)
    # lamp mask, leaning back
    lean = 14
    o = L(-6.0, 22.0)
    tl = (0, 0, -lean)
    b.box(o + (.1, -3.0, -1.75), o + (1.2, 3.1, 1.75), M.PLASTIC_BLACK, rot_=tl, pivot=tuple(o), name="lampbox")
    ca, sa = math.cos(math.radians(lean)), math.sin(math.radians(lean))
    for k, dy in enumerate((1.45, -1.25)):
        cy = o[1] + dy * ca
        r = 1.22
        b.ring(o + (dy * sa, dy * ca, 0), (ca, -sa, 0), 1.5, .26, .5, M.BLACKMETAL.but(name="bez", color=(58, 60, 66)), sides=12, name="bezel", skip=("down",))
        b.box(o + (-.10, dy - r, -r), o + (.12, dy + r, r), None, rot_=tl, pivot=tuple(o), name="lens", face_mats={"west": lens_mat(f"lens{k}", 0, cy, r, False)})
        on.box(o + (-.16, dy - r, -r), o + (.0, dy + r, r), None, rot_=tl, pivot=tuple(o), name="lenson", face_mats={"west": lens_mat(f"lenson{k}", 0, cy, r, True)})
    # painted surround: brow, chin, cheeks with running-light strips
    surround = M.PAINT.but(name="mask", graphics=lambda c: np.where(c.P[:, 1] > 24.6, 2, 0))
    b.box(o + (-.12, 3.0, -1.6), o + (.9, 4.1, 1.6), surround, rot_=tl, pivot=tuple(o), name="brow")
    b.box(o + (-.14, -3.95, -1.5), o + (.9, -2.95, 1.5), surround, rot_=tl, pivot=tuple(o), name="chin")
    cheek = [[L(-5.0, 25.7, 1.55), L(-4.0, 25.2, 2.5), L(-2.2, 24.3, 2.65), L(-1.0, 22.9, 2.7), L(.25, 21.1, 2.85)],
             [L(-5.85, 22.6, 1.8), L(-4.75, 22.4, 2.95), L(-2.4, 22.0, 3.0), L(-1.1, 21.3, 3.05), L(.5, 20.2, 3.15)],
             [L(-6.5, 19.7, 1.65), L(-5.35, 19.6, 2.85), L(-2.9, 19.4, 3.15), L(-1.2, 19.3, 3.35), L(.6, 19.0, 3.45)],
             [L(-6.75, 18.75, 1.4), L(-5.6, 18.6, 2.5), L(-3.2, 18.5, 3.4), None, None]]
    shell(b, cheek, TOWER, name="cheek", back=UNDER)
    nrm = np.array([-.72, .12, .68])
    mid = [(r[0] + r[1]) / 2 + nrm * .07 for r in cheek[:3]]
    A, B = mid[0] * .6 + mid[1] * .4, mid[1] * .2 + mid[2] * .8
    off, lit = M.LAMP.but(name="drl", pattern=None), M.LAMP_ON.but(name="drlon", pattern=None, glow=160)
    for p, q in ((A, mid[1]), (mid[1], B)):
        b.beam(p, q, .42, .16, off, up=nrm, name="drl", sym=True)
        on.beam(p + nrm * .04, q + nrm * .04, .42, .16, lit, up=nrm, name="drlon", sym=True)
    b.box(L(-5.1, 18.95, -2.5), L(-1.9, 19.25, 2.5), M.PLASTIC_BLACK, name="belly")
    # screen: short smoked bubble with a bevelled rim
    S = [[(-4.95, 25.75, 0), (-4.15, 27.2, 0), (-3.05, 28.5, 0)], [(-4.9, 25.7, 1.45), (-4.1, 27.15, 1.45), (-3.0, 28.4, 1.35)],
         [(-3.95, 25.25, 2.5), (-3.2, 26.75, 2.4), (-2.4, 27.8, 2.1)], [(-2.3, 24.4, 2.68), (-1.95, 25.9, 2.6), (-1.75, 27.0, 2.3)]]
    shell(b, [[L(*q) for q in r] for r in S], SMOKE, full=True, name="screen", along=(0, 0, 1), th=.18, ew=.2, crease=70, rimmat=SMOKERIM, back=SMOKE)
    b.box(L(-4.78, 26.05, .95), L(-4.5, 26.35, 1.25), M.DARKMETAL, name="screw", sym=True)
    # navigation tower
    n = L(-1.1, 22.6)
    r = (0, 0, -16)
    kw = dict(rot_=r, pivot=tuple(n))
    b.box(n + (-.3, -2.6, -1.7), n + (0, 3.0, 1.7), CARBON, name="navplate", **kw)
    b.box(n + (0, -.9, -1.55), n + (.55, 1.35, 1.55), M.PLASTIC_BLACK, name="tft", **kw)
    b.box(n + (.5, -.7, -1.38), n + (.58, 1.18, 1.38), None, name="tftglass", face_mats={"east": TFT}, **kw)
    b.box(n + (0, 1.6, -1.5), n + (.7, 2.8, 1.5), M.DARKMETAL, name="roadbook", **kw)
    roll = M.WHITE.but(name="roll", pattern=lambda c: np.where(((c.st[:, 1] / .4) % 1 < .3) & (((c.st[:, 0] * 3.1) % 1) < .7), .45, 1.0), density=9)
    b.box(n + (.66, 1.8, -1.15), n + (.74, 2.6, 1.15), roll, name="roll", **kw)
    lcd = M.Mat("lcd", (150, 168, 132), grain=.03, edge=0, pattern=lambda c: np.where((c.st[:, 0] * 4 % 1 < .5) & (np.abs(c.st[:, 1] - .25) < .13), .35, 1))
    for s in (-1, 1):
        b.box(n + (0, -2.1, s * .85 - .55), n + (.45, -1.15, s * .85 + .55), M.PLASTIC_GREY, name="ico", **kw)
        b.box(n + (.42, -1.9, s * .85 - .4), n + (.49, -1.4, s * .85 + .4), None, name="icolcd", face_mats={"east": lcd}, **kw)


def seat(b):
    """Two-piece seat: rider saddle with a raised nose, passenger pad one step higher."""
    top, low = SADDLE, SEATSIDE
    X = [(9.0, 18.35, 1.5), (10.6, 17.85, 1.75), (12.8, 17.55, 2.35), (15.4, 17.7, 2.8), (16.9, 18.4, 2.75)]
    grid = [[L(x, y, 0) for x, y, _ in X], [L(x, y - .08, w * .66) for x, y, w in X], [L(x, y - .5, w) for x, y, w in X], [L(x, 16.5, w + .05) for x, y, w in X]]
    shell(b, grid[:3], top, full=True, name="seat", rim=False)
    shell(b, grid[2:], low, name="seatside", rim=False)
    b.box(L(9.4, 16.3, -1.6), L(17.0, 17.2, 1.6), M.SEAT, name="seatcore")
    # piping in the bike's colour along the saddle
    for (x0, y0, w0), (x1, y1, w1) in zip(X[:-1], X[1:]):
        b.beam(L(x0, y0 - .6, w0 + .06), L(x1, y1 - .6, w1 + .06), .14, .2, M.PAINT.but(name="piping", wear=0), ext=.05, name="piping", sym=True, skip=("down", "east", "west"))
    Y = [(17.0, 18.55, 2.35), (18.2, 18.85, 2.65), (21.4, 18.85, 2.6), (23.6, 19.0, 2.2)]
    grid = [[L(x, y, 0) for x, y, _ in Y], [L(x, y - .06, w * .72) for x, y, w in Y], [L(x, y - .5, w) for x, y, w in Y], [L(x, 17.45, w) for x, y, w in Y]]
    shell(b, grid[:3], top, full=True, name="pillion", rim=False)
    shell(b, grid[2:], low, name="pillionside", rim=False)
    b.box(L(17.02, 17.3, -2.2), L(23.5, 18.3, 2.2), M.SEAT, name="pillioncore")
    b.box(L(19.6, 17.8, 2.45), L(20.6, 18.98, 2.75), STRAP, name="strap", sym=True)
    b.box(L(19.6, 18.86, -2.7), L(20.6, 18.98, 2.7), STRAP, name="strap")


def tail(b, on, brk):
    g = [[L(9.6, 16.75, 2.2), L(13.4, 16.6, 2.75), L(17.4, 17.35, 3.05), L(21.6, 17.75, 2.9), L(25.4, 18.1, 2.3)],
         [L(9.8, 14.6, 2.45), L(13.6, 14.8, 3.1), L(17.6, 16.3, 3.3), L(21.8, 16.95, 3.1), L(25.6, 17.5, 2.45)]]
    shell(b, g, TAILP, name="tailpanel")
    g2 = [[L(10.4, 14.6, 2.45), L(13.6, 14.8, 3.0), L(17.2, 16.1, 3.2)], [L(11.0, 13.0, 2.4), L(13.8, 13.3, 2.6), L(16.8, 15.2, 2.8)]]
    shell(b, g2, M.PLASTIC_BLACK, name="sidecover")
    b.box(L(15.6, 17.12, -2.5), L(25.8, 17.4, 2.4), M.PLASTIC_BLACK, name="undertray")
    # rear fender, plate holder
    sh = [[L(25.4, 17.5, 0), L(27.6, 17.2, 0), L(29.2, 15.6, 0), L(30.2, 13.2, 0)], [L(25.4, 17.4, 1.7), L(27.6, 17.1, 1.6), L(29.2, 15.5, 1.4), L(30.2, 13.1, 1.3)]]
    shell(b, sh, M.PLASTIC_BLACK, full=True, name="rearfender", back=UNDER)
    pl = M.WHITE.but(name="numplate", density=9, pattern=lambda c: np.where(M.stamp(M.text_mask("FALX"), (0, 14.6, 9.28), (0, 0, -1), (0, -1, 0), .17)(c), .2, 1.0))
    plate(b, L(29.8, 15.4, 1.45), L(29.8, 15.4, -1.45), L(30.7, 13.0, 1.45), L(30.7, 13.0, -1.45), .12, pl, name="numplate", sym=False)
    # tail lamp (dim lens, running light, brake), indicators front and rear
    t = L(28.7, 17.1)
    b.box(t + (-1.0, -.55, -1.5), t + (0, .5, 1.5), M.BLACKMETAL, name="tailhousing")
    b.box(t + (-.2, -.36, -1.3), t + (.08, .34, 1.3), M.TAIL, name="taillens")
    on.box(t + (-.1, -.36, -1.3), t + (.12, -.02, 1.3), M.TAIL_ON, name="tailon")
    brk.box(t + (-.1, -.36, -1.32), t + (.17, .36, 1.32), M.BRAKE_ON, name="brakeon")
    x, y, w = 28.0, 16.4, 1.5
    b.beam(L(x, y, w), L(x + .3, y - .1, w + 1.2), .26, .3, M.RUBBER, name="stalk", sym=True)
    b.box(L(x - .2, y - .4, w + 1.1), L(x + .55, y + .25, w + 2.2), M.PLASTIC_BLACK, name="indhouse", sym=True)
    b.box(L(x + .5, y - .3, w + 1.2), L(x + .68, y + .15, w + 2.1), M.INDICATOR, name="ind", sym=True)
    b.beam(L(-4.4, 20.2, 2.7), L(-4.3, 20.2, 3.6), .26, .3, M.RUBBER, name="stalk", sym=True)
    b.box(L(-4.75, 19.9, 3.5), L(-4.0, 20.5, 4.5), M.PLASTIC_BLACK, name="indhouse", sym=True)
    b.box(L(-4.88, 20.0, 3.6), L(-4.7, 20.4, 4.4), M.INDICATOR, name="ind", sym=True)


def pannier(b, s, y0, y1, x0, x1, w0=5.25, w1=8.9):
    """Aluminium case on side s (+1 left, -1 right), w0..w1 off the centre plane."""
    def box(xa, xb, ya, yb, wa, wb, mat, name):
        b.box(L(xa, ya, min(s * wa, s * wb)), L(xb, yb, max(s * wa, s * wb)), mat, name=name)
    box(x0, x1, y0, y1 - .95, w0, w1, CASE, "pannier")
    box(x0 - .12, x1 + .12, y1 - .95, y1, w0 - .1, w1 + .1, CASE, "pannierlid")
    box(x0 + .05 - .1, x1 - .05 + .1, y1 - 1.08, y1 - .93, w0 - .04, w1 + .04, M.RUBBER, "pannierseal")
    for x in (x0, x1):
        for w in (w0, w1):
            for yy, h in ((y0, .9), (y1 - .55, .62)):
                box(x - .2, x + .2, yy - .14, yy + h, w - .34, w + .24, M.PLASTIC_BLACK, "corner")
            box(x - .13, x + .13, y0 + .5, y1 - 1.0, w - .16, w + .14, M.ALU, "edge")
    n = 3 if y1 - y0 > 5 else 1
    for k in range(n):
        yy = y0 + (y1 - 1 - y0) * (k + 1) / (n + 1)
        box(x0 + .9, x1 - .9, yy - .16, yy + .16, w1 - .1, w1 + .12, CASE, "rib")
    for x in (x0 + 1.6, x1 - 1.6):
        box(x - .4, x + .4, y1 - 1.7, y1 - .45, w1 - .08, w1 + .2, M.DARKMETAL, "latch")
        box(x - .25, x + .25, y1 - 1.5, y1 - 1.0, w1, w1 + .32, M.STEEL, "latchlever")
    wm = s * (w0 + w1) / 2
    b.path([L(x0 + 2.4, y1, wm), L(x0 + 2.9, y1 + .45, wm), L(x1 - 2.9, y1 + .45, wm), L(x1 - 2.4, y1, wm)], .34, STRAP, h=.2, name="phandle")
    box(x1 + .1, x1 + .2, y0 + 1.2, y0 + 1.9, w1 - 1.6, w1 - .6, M.Mat("reflector", (206, 40, 30), grain=.03, edge=.05, dirt=.3), "reflector")


def luggage(b):
    blk = M.BLACKMETAL
    # flat rack on the tail, its side rails are the passenger's grab handles
    b.path([L(19.0, 17.7, 3.1), L(20.4, 18.3, 3.45), L(24.2, 18.4, 3.35), L(28.9, 18.35, 2.6), L(28.9, 18.35, 0)], .42, blk, name="rack", sym=True)
    for x in (24.5, 27.9):
        b.box(L(x - .3, 18.05, -3.0), L(x + .3, 18.34, 3.0), blk, name="rackbar")
    x0, x1 = 20.4, 27.5
    w = {1: (4.35, 8.0), -1: (4.75, 8.3)}
    for s, yb in ((1, 9.4), (-1, 13.95)):
        # tubular mounting frame: a hoop round the inner side of the case, stays to the subframe and the passenger hanger
        a = s * (w[s][0] - .28)
        q = [L(x0 - .55, 16.6, a), L(x0 - .55, yb, a), L(x1 + .45, yb, a), L(x1 + .45, 16.6, a), L(x0 - .55, 16.6, a)]
        b.path(q, .42, RAILS, name="pframe")
        b.path([L(18.6, 16.9, s * 3.0), L(x0 - .55, 16.5, a)], .4, RAILS, name="pframe")
        b.path([L(x1 + .4, 16.5, a), L(26.6, 17.3, s * 2.3)], .4, RAILS, name="pframe")
        b.beam(L(x0 - .55, yb + .25, a), L(18.9, 10.6 if s > 0 else 12.6, s * 3.3), .36, .36, RAILS, name="pframe")
        for x in (x0 - .05, x1 - .1):      # quick-release clamps biting the rail
            b.box(L(x - .3, yb - .3, s * w[s][0] - .5), L(x + .3, yb + .35, s * w[s][0] + .5), M.DARKMETAL, name="pclamp")
    pannier(b, 1, 9.75, 17.0, x0, x1, *w[1])
    pannier(b, -1, 14.15, 17.0, x0, x1, *w[-1])
    st = M.PAINT.but(name="sticker", density=8, asym=True, graphics=lambda c: np.where(M.lettering("42", (23.8, 13.0), .35)(c), 6, 5))
    b.box(L(22.3, 11.6, 8.05), L(25.3, 14.4, 8.18), st, name="sticker")
    # soft roll bag lying on the rack right behind the passenger, strapped down
    c = L(26.1, 20.25)
    b.cyl(c, "z", 1.95, 10.6, BAG, sides=16, name="rollbag")
    for s in (-1, 1):
        b.cyl(c + (0, 0, s * 5.35), "z", 1.5, .5, BAG, sides=12, name="rollend")
        b.ring(c + (0, 0, s * 2.3), "z", 2.08, .22, .7, STRAP, sides=16, name="rollstrap")
        b.box(c + (-2.35, -.2, s * 2.3 - .42), c + (-2.0, .6, s * 2.3 + .42), M.STEEL, name="buckle")
        b.box(c + (1.6, -2.1, s * 2.3 - .3), c + (2.1, -.6, s * 2.3 + .3), STRAP, name="strapend")
    b.path([c + (0, 1.95, -1.4), c + (0, 2.4, -.8), c + (0, 2.4, .8), c + (0, 1.95, 1.4)], .5, STRAP, h=.22, name="rollhandle")


def swingarm(b, sw):
    """Box-section arm with chain, hugger and rear brake; the single shock squashes between it and the frame."""
    al = M.ALU.but(name="arm", color=(164, 167, 172), pattern=M.brushed(0, .05))
    p, a = L(*PIVOT), L(*AXR)
    mid = L(17.0, 7.75)
    for q, r, h in ((p + (-.2, 0, 0), mid, 1.7), (mid, a + (.4, 0, 0), 1.35)):
        sw.beam(q + (0, 0, 2.55), r + (0, 0, 2.55), .72, h, al, name="arm", sym=True, ext=.1)
    sw.beam(L(13.6, 8.95, 2.55), L(17.6, 8.3, 2.55), .5, .5, al, name="armbrace", sym=True)
    sw.box(L(12.9, 7.4, -2.3), L(14.4, 8.8, 2.3), al, name="armcross")
    sw.box(a + (-.9, -.75, 2.15), a + (1.35, .75, 3.0), M.CASTALU, name="axleblock", sym=True)
    sw.box(a + (1.3, -.5, 2.3), a + (1.6, .5, 2.85), M.DARKMETAL, name="adjuster", sym=True)
    sw.cyl(a, "z", .34, 6.3, M.STEEL, sides=8, name="axle")
    sw.cyl(a + (0, 0, 3.1), "z", .52, .2, M.DARKMETAL, sides=8, name="axlenut", sym=True)
    # chain: the two runs and the wrap round the rear sprocket, guide, guard
    z = 1.95
    f = L(11.7, 8.3, z)
    for s in (-1, 1):
        sw.beam(f + (0, s * .85, 0), a + (-.2, s * 2.42, z), .34, .32, M.CHAIN, name="chain")
    sw.ring(a + (0, 0, z), "z", 2.68, .26, .30, M.CHAIN, sides=12, name="chainwrap")
    sw.box(L(19.0, 3.7, 1.55), L(20.6, 4.9, 2.35), M.PLASTIC_BLACK, rot_=(0, 0, -8), name="chainguide")
    sw.beam(L(13.6, 9.75, 2.1), L(20.6, 9.35, 2.1), .7, .2, M.PLASTIC_BLACK, name="chainguard")
    # hugger over the tyre
    H = [(15.2, 10.5), (16.7, 11.8), (18.8, 12.9), (21.4, 13.2)]
    shell(sw, [[L(x, y, 0) for x, y in H], [L(x, y - .1, 1.2) for x, y in H], [L(x + .1, y - .75, 1.75) for x, y in H]], M.PLASTIC_BLACK, full=True, name="hugger", crease=28, th=.2, ew=.18, back=UNDER)
    sw.path([L(17.0, 8.2, 2.4), L(17.4, 11.2, 1.85)], .4, M.PLASTIC_BLACK, name="huggerstay", sym=True)
    # brake caliper, hose
    sw.box(a + (-2.5, .9, -2.25), a + (-.9, 2.0, -1.35), M.DARKMETAL, rot_=(0, 0, 30), name="caliper")
    sw.path([a + (-1.9, 2.0, -2.0), L(17.5, 8.9, -2.5), L(13.6, 9.3, -2.5)], .2, M.RUBBER, name="brakeline")
    # shock
    st, sb = L(13.75, 14.9, 0), L(14.55, 8.9, 0)
    g = C.spring_group(b, "ShockSpring", st, sb)
    C.spring(g, st, sb, r=.95, wire=.32, turns=4, segs=5, mat=M.SPRING, inset=.16)
    d = (st - sb) / np.linalg.norm(st - sb)
    g.tube(sb, sb + d * 3.4, .52, M.DARKMETAL, sides=8, name="damper")
    g.tube(sb + d * 3.0, st, .28, M.CHROME, sides=8, name="shaft")
    for q in (sb + d * .75, st - d * .55):
        g.cyl(q, d, 1.1, .35, M.DARKMETAL, sides=8, name="perch")
    b.tube(L(15.3, 12.4, -1.0), L(15.3, 15.6, -1.0), .5, GOLD, sides=8, name="reservoir")
    return g, st, sb
