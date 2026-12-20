"""FALX 450 sport quad: double A-arm front end with working shocks and tie rods, swingarm with a solid axle and one
linkage shock, bodywork of cut facets (vkit.skin)."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Part, Vehicle, arm_angle, arm_angle_x, euler, rot, v3
from vehicles.hitch import tow_ball

XF, XR, R = 8 - 16 * 0.62, 8 + 16 * 0.60, 4.8       # axles, tyre radius
ZW = 15.4                                           # left wheel centre (7.4 from the centre line)
TRAVEL_F, TRAVEL_R = 3.0, 3.0
LOCK = 27
TOW = 25.0                                          # tow ball x = vehicle.tow in the entity json

# ------------------------------------------------------------------ front suspension hard points, left side (x, y, z)
KING = (XF, R, 14.1)                                # steering axis
LOW_IN, LOW_OUT = (3.9, 9.0), (3.5, 14.1)           # lower arm, (y, z)
UP_IN, UP_OUT = (6.7, 9.0), (6.3, 14.1)             # upper arm: parallel and as long, so the knuckle stays upright
TIE_IN, TIE_OUT = (5.4, 9.0), (5.0, 14.1)           # tie rod, also parallel: no bump steer
TIE_ARM = 1.7                                       # knuckle arm and pitman arm
FS_TOP, FS_BOT = (-1.5, 12.2, 10.2), (XF, 4.1, 12.5)
RAKE = 23.0                                         # steering stem
STEM = (XF + 0.1, 5.75, 8.0)
# rear
SWING = (10.6, 5.3)
RS_TOP, RS_BOT = (11.5, 12.2, 8.0), (13.7, 5.7, 8.0)


# ------------------------------------------------------------------ materials
def livery(c):
    """Race graphics of the fenders and the hood: 0 own colour, 2 secondary, 3 accent."""
    x, s = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    g = np.zeros(len(x), int)
    if c.n[1] < -0.3:
        return g
    f = x < 6
    # hood: two tapering darts running to the nose
    h, e = f & (s <= 3.3) & (x > -7.6), 1.0 + 0.13 * (x + 8.5)
    w = 0.14 + 0.075 * (x + 8.5)
    g[h & (np.abs(s - e) < w)] = 2
    g[h & (s > e + w + .18) & (s < e + w + .5)] = 3
    # front fender: a broad slash across the crown, a thin line behind it
    k, u = f & (s > 3.3), x - 0.62 * (s - 3.3)
    g[k & (u > -2.9) & (u < -0.7)] = 2
    g[k & (u > -0.25) & (u < 0.15)] = 3
    # rear fender: the same slash, swept the other way, and the tail tips
    r, u = x > 11, x + 0.55 * (s - 2.6)
    g[r & (u > 19.9) & (u < 22.3)] = 2
    g[r & (u > 22.75) & (u < 23.2)] = 3
    return g


P = M.PAINT.but(name="atvpaint", graphics=livery, wear=0.06, edge=0.13, density=6, seamless=True)
PE = M.ACCENT.but(name="atvrim", wear=0.04, edge=0.12, density=6)       # trim along the fender edges
PT = P.but(name="atvtank", graphics=None)
PB = M.PLASTIC_BLACK.but(name="atvblack", mottle=0.03, grain=0.035, seamless=True)
CHAIN = M.CHAIN.but(name="chain", color=(96, 94, 92), pattern=lambda c: np.where((c.P[:, 0] / .5) % 1 < .45, .55, 1.15), dirt=0.4)
NET = M.Mat("net", (30, 31, 35), grain=0.05, mottle=0.02, edge=0.0, density=5,
            alpha=lambda c: ((((c.P[:, 0] + c.P[:, 2]) / 1.1) % 1 < 0.34) | (((c.P[:, 0] - c.P[:, 2]) / 1.1) % 1 < 0.34)))
MESH = NET.but(name="mesh", alpha=lambda c: ((c.P[:, 1] / .55) % 1 < .4) | ((c.P[:, 2] / .55) % 1 < .4))
RADI = M.Mat("radiator", (92, 95, 100), edge=0.1,
             pattern=lambda c: np.where((c.P[:, 1] / 0.5) % 1 < 0.5, 0.5, 1.1) * np.where((c.P[:, 2] / 2.0) % 1 < 0.12, 0.7, 1.0))
CASE = M.CASTALU.but(name="case", color=(126, 129, 134), mottle=0.08)
CASED = M.ENGINE.but(name="cased", color=(84, 86, 91))
HEAT = M.Mat("header", (158, 142, 126), edge=0.15, grain=0.04, reflect="medium",
             pattern=lambda c: np.stack([np.interp(c.P[:, 0], [2, 4, 7, 12], v) * (0.92 + 0.16 * M.vnoise(c.P, 1.5, 4)) for v in
                                         ((126, 168, 176, 168), (112, 136, 160, 164), (140, 112, 138, 160))], 1))
CAN = M.TITANIUM.but(name="can", color=(150, 150, 158), pattern=M.brushed(0, 0.06))


def seat_tex(c):
    """Gripper cover: ribs across the sitting area, a piped seam along both sides."""
    x, s = c.P[:, 0], np.abs(c.P[:, 2] - 8)
    m = 1 + 0.10 * (M.vnoise(c.P, 0.45, 8) - 0.5)
    top = (c.n[1] > 0.5) & (np.abs(c.n[2]) < 0.3) & (x > 9.6) & (x < 19.6)
    m = m * np.where(top & (s < 1.0) & ((x / 1.0) % 1 < 0.25), 0.66, 1.0)
    return m * np.where(top & (np.abs(s - 1.125) < 0.125), 1.8, 1.0)


LENS = M.LAMP.but(name="lens", color=(238, 240, 236), ao=0.1, density=7)
SEAT = M.SEAT.but(name="atvseat", pattern=seat_tex)


def board(text, at, right, down, px):
    """Number board: white with black digits."""
    f = M.stamp(M.text_mask(text), at, right, down, px)
    return M.PAINT.but(name="board" + text, graphics=lambda c: np.where(f(c), 6, 5), wear=0.0, density=8, mottle=0.015, edge=0.05)


# ------------------------------------------------------------------ helpers
def skin(g, G, mat, thick=0.4, out=(0, 1, 0), name="skin", sym=True, under=PB, ext=0.07, fit=0.55, cull=(), flat=False):
    """Panels over the cells of a grid of 3D points G[i][j]: curved bodywork out of flat boxes whose outer faces touch the
    grid. out: direction the surface faces (or f(i, j)). mat: material or f(i, j). cull: cells left open."""
    G = np.asarray(G, float)
    parts = []
    for i in range(G.shape[0] - 1):
        for j in range(G.shape[1] - 1):
            if (i, j) in cull:
                continue
            a, b, c, d = G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]
            u, w = (b + c - a - d) / 2, (c + d - a - b) / 2
            x = u / np.linalg.norm(u)
            z = w - x * (w @ x)
            z /= np.linalg.norm(z)
            y = np.cross(z, x)
            if y @ v3(out(i, j) if callable(out) else out) < 0:
                y, z = -y, -z
            la, lb = abs((b - a) @ x), abs((c - d) @ x)
            wa, wb = abs((d - a) @ z), abs((c - b) @ z)
            L = (la + lb) / 2 + fit * abs(la - lb) / 2 + ext
            W = (wa + wb) / 2 + fit * abs(wa - wb) / 2 + ext
            lift = 0 if flat else 0.035 * ((i + 2 * j) % 4)         # neighbours never share a plane
            t = thick[j] if isinstance(thick, (list, tuple)) else thick
            m = mat(i, j) if callable(mat) else mat
            parts.append(Part(g._name(name), (a + b + c + d) / 4 - y * (t / 2 + lift), (L / 2, t / 2, W / 2), np.stack([x, y, z], 1), m,
                              face_mats={"down": under} if under else None))
    return g._add(parts, sym)


def slabs(g, prof, mat, depth, name, lift=0.02, **kw):
    """Full-width panels across the centre line following a side profile [(x, y, half width), ...]."""
    for k, ((x0, y0, w0), (x1, y1, w1)) in enumerate(zip(prof[:-1], prof[1:])):
        L, a = math.hypot(x1 - x0, y1 - y0), math.degrees(math.atan2(y1 - y0, x1 - x0))
        mx, my, w = (x0 + x1) / 2, (y0 + y1) / 2, (w0 + w1) / 2
        g.box((mx - L / 2 - .06, my - depth, 8 - w), (mx + L / 2 + .06, my + lift - .012 * (k % 2), 8 + w), mat, rot_=(0, 0, a), name=name, **kw)


def edge(g, pts, w, h, mat, name="lip"):
    return g.path(pts, w, mat, h=h, name=name, sym=True)


def wheel(g, c, w, rim, knobs, rear=False):
    """Low-profile knobby on a machined alloy rim, left side (outside = +z)."""
    cx, cy, cz = c
    n = 12
    body = R - 0.42

    def polar(k):
        return np.hypot(k.P[:, 0] - cx, k.P[:, 1] - cy), np.arctan2(k.P[:, 1] - cy, k.P[:, 0] - cx) / (2 * math.pi)

    def side(k):        # moulded rings and a broken line of raised lettering
        q, a = polar(k)
        m = 1 + 0.45 * (np.abs(q - rim - 0.55) < 0.10) + 0.25 * (np.abs(q - rim - 1.25) < 0.08)
        return np.where((q > rim + 0.68) & (q < rim + 1.12) & ((a * 4) % 1 < 0.45) & ((a * 64) % 1 < 0.6), 1.5, m)

    def bolts(k):
        q, a = polar(k)
        return np.where((np.abs((a * 12) % 1 - 0.5) < 0.17) & (np.abs(q - rim - .08) < .17), 0.28, 1.0)
    wall = M.RUBBER.but(name="wall" + g.name, pattern=side, dirt=1.2)
    g.ring(c, "z", body, body - rim + 0.15, w * 0.88, M.TREAD, cap=wall, sides=n, name="carcass")
    pitch = 2 * math.pi * R / knobs

    def lugs(h):
        for s in (-1, 1):
            if rear:    # V-shaped paddles
                h.box((cx - pitch * .22, cy + body - .3, cz + s * w * .17 - w * .155), (cx + pitch * .22, cy + R, cz + s * w * .17 + w * .155),
                      M.TREAD, rot_=(0, s * 24, 0), name="paddle")
            else:
                o = 0.0 if s < 0 else pitch * 0.5
                h.box((cx - pitch * .24 + o, cy + body - .3, cz + s * w * .15 - w * .12), (cx + pitch * .24 + o, cy + R, cz + s * w * .15 + w * .12),
                      M.TREAD, rot_=(0, s * 15, 0), name="knob", skip=("down",))
            h.box((cx - pitch * .02, cy + body - 1.05, cz + s * w * .435 - w * .075), (cx + pitch * .48, cy + R - .18, cz + s * w * .435 + w * .075),
                  M.TREAD, rot_=(s * 9, 0, 0), name="shoulder", skip=("down", "north" if s > 0 else "south"))
    g.radial(c, "z", knobs, lugs)
    g.ring(c, "z", rim + 0.22, 0.42, w * 0.80, M.ALU, sides=n, name="barrel")
    lock = M.ALU.but(name="lock" + g.name, pattern=bolts, density=6) if rear else M.STEEL
    g.ring((cx, cy, cz + w * 0.40 + 0.02), "z", rim + (0.42 if rear else 0.30), 0.62 if rear else 0.36, 0.36, lock, sides=n, name="beadlock")
    zf = cz + w * 0.20
    g.cyl((cx, cy, zf - 0.45), "z", rim - 0.1, 0.22, M.BLACKMETAL, sides=8, name="dish")

    def sp(h):
        h.beam((cx, cy + 0.6, zf + 0.12), (cx, cy + rim - 0.05, zf + 0.22), 0.82, 0.42, M.ALU, up=(0, 0, 1), name="spoke", skip=("down", "west"))
        h.beam((cx + .62, cy + rim - 0.62, zf + .12), (cx + 1.15, cy + rim - 0.50, zf + .12), 0.5, 0.36, M.ALU, up=(0, 0, 1), name="web", skip=("down",))
    g.radial(c, "z", 6, sp)
    g.cyl((cx, cy, zf + 0.22), "z", 1.12, 0.5, M.ALU, sides=8, name="hubface")
    g.radial(c, "z", 4, lambda h: h.box((cx - .17, cy + .60, zf + .4), (cx + .17, cy + .94, zf + .74), M.CHROME, name="nut", skip=("north",)), start=45)
    g.cyl((cx, cy, zf + 0.55), "z", 0.42, 0.5, M.DARKMETAL, sides=8, name="cap")


def disc(g, c, r):
    """Drilled brake disc: four boxes, the holes are painted."""
    def holes(k):
        q, a = np.hypot(k.P[:, 0] - c[0], k.P[:, 1] - c[1]), np.arctan2(k.P[:, 1] - c[1], k.P[:, 0] - c[0]) / (2 * math.pi)
        return np.where(q < r * .62, .42, np.where((np.abs(q - r * .8) < r * .09) & ((a * 12) % 1 < .42), .35, 1.0))
    g.cyl(c, "z", r, .22, M.STEEL.but(name="disc", pattern=holes, density=6), sides=12, name="disc")


def mir(t):
    """Pose of the mirrored twin of a group."""
    d = dict(t)
    if "rot" in d:
        d["rot"] = (-d["rot"][0], -d["rot"][1], d["rot"][2])
    if "off" in d:
        d["off"] = (d["off"][0], d["off"][1], -d["off"][2])
    return d


def rigid_pose(g, pivot, tip, pivot_new, tip_new):
    """Like shock_pose, but the part keeps its length: it stays on pivot and points at tip."""
    pivot, tip, pivot_new, tip_new = v3(pivot), v3(tip), v3(pivot_new), v3(tip_new)
    u = (tip_new - pivot_new) / np.linalg.norm(tip_new - pivot_new)
    p = C.shock_pose(g, tip, pivot, pivot_new + u * np.linalg.norm(tip - pivot), pivot_new)
    p.pop("stretch")
    return p


def coilover(body, tag, top, bot, r, wire, turns, reservoir):
    """Three joints: damper on the lower mount, shaft on the upper one, coil stretched between. Returns them."""
    top, bot = v3(top), v3(bot)
    d = (top - bot) / np.linalg.norm(top - bot)
    L = np.linalg.norm(top - bot)
    ax = "x" if abs(d[2]) > .05 else "z"
    lo = C.spring_group(body, "ShockLow" + tag, top, bot)
    up = C.spring_group(body, "ShockUp" + tag, bot, top)
    sp = C.spring_group(body, "Spring" + tag, top, bot)
    lo.tube(bot + d * .25, bot + d * L * .52, r * .52, M.DARKMETAL, sides=8, name="damper")
    lo.cyl(bot + d * L * .13, d, r * 1.08, .36, M.ALU, sides=8, name="perch")
    e = np.array([.75, .45, .45] if ax == "x" else [.45, .45, .75]) * r
    lo.box(bot - e, bot + e, M.STEEL, name="eye")
    up.tube(bot + d * L * .34, top - d * .25, r * .28, M.CHROME, sides=4, name="shaft")
    up.tube(top - d * L * .30, top - d * .5, r * .50, M.DARKMETAL, sides=8, name="body")
    up.cyl(top - d * L * .125, d, r * 1.08, .36, M.ALU, sides=8, name="perch")
    up.box(top - e, top + e, M.STEEL, name="eye")
    o = v3(reservoir)
    up.tube(top - d * L * .05 + o, top - d * L * .40 + o, r * .46, M.BRASS, sides=8, cap=M.DARKMETAL, name="reservoir")
    up.beam(top - d * .45, top - d * .45 + o, .4, .4, M.DARKMETAL, name="resline")
    C.spring(sp, top, bot, r=r * .9, wire=wire, turns=turns, inset=.15, segs=5)
    return lo, up, sp


# ------------------------------------------------------------------ the vehicle
def build():
    v = Vehicle("atv")
    body = v.group("Body", (8, 0, 8))
    chassis(body)
    engine(body)
    bodywork(body)
    on = body.group("LightsOn", (8, 10, 8))
    br = body.group("BrakeOn", (23, 14, 8))
    lamps(body, on, br)
    handlebars(v)
    front(v, body)
    rear(v, body)
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(isolate=("WheelFL", "WheelFR", "WheelRear"), dirt=0.34, dirt_height=9.0)


def chassis(b):
    F = M.FRAME

    def pipe(pts, w, mat, name):
        b.path(pts, w * (.92 if mat is F else 1), mat, round_=mat is not F, sym=True, name=name)
    # cradle: two lower rails, upper spine, down tubes
    pipe([(-4.3, 5.0, 8.95), (-3.6, 3.9, 8.95), (1.4, 3.8, 9.1), (3.4, 3.6, 10.0), (9.4, 3.7, 10.0), (11.0, 5.2, 9.7), (12.0, 9.0, 9.4), (12.2, 12.6, 9.4)], .72, F, "rail")
    pipe([(-4.2, 5.0, 8.95), (-3.9, 7.6, 8.95), (-2.6, 11.2, 9.3), (0.6, 12.4, 9.3), (5.0, 13.3, 9.0), (12.2, 12.6, 9.4), (17.4, 13.6, 9.7), (22.2, 14.6, 9.5)], .68, F, "spine")
    pipe([(0.6, 3.9, 9.0), (0.3, 7.0, 8.95), (1.0, 12.4, 9.2)], .6, F, "downtube")
    pipe([(12.0, 8.6, 9.4), (16.6, 11.6, 9.9), (20.6, 14.0, 9.6)], .55, F, "subframe")
    pipe([(-3.95, 6.7, 8.95), (0.3, 6.7, 8.95)], .5, F, "armrail")
    for x, y in ((-4.2, 5.0), (0.5, 4.0), (-2.4, 11.5), (0.7, 12.5), (12.1, 9.0), (21.8, 14.5)):
        b.tube((x, y, 6.6), (x, y, 9.4), .3, F, sides=4, name="cross")
    # A-arm pivots and shock tower
    for x in (-4.0, 0.2):
        for y in (3.4, 6.2):
            b.box((x - .35, y, 8.75), (x + .35, y + 1.0, 9.38), M.DARKMETAL, name="tab", sym=True)
    b.beam((-2.3, 11.6, 9.3), (-1.5, 12.35, 10.3), .9, .5, F, name="tower", sym=True)
    b.beam((-0.6, 12.1, 9.3), (-1.5, 12.35, 10.3), .6, .4, F, name="tower", sym=True)
    # skid plates
    al = M.ALU.but(name="skid", color=(150, 152, 156), pattern=M.brushed(0, .08), dirt=1.3)
    b.box((-3.6, 3.1, 6.7), (1.8, 3.3, 9.3), al, name="skid")
    b.box((1.8, 3.02, 5.9), (9.6, 3.2, 10.1), al, name="skid")
    b.box((-5.3, 3.15, 6.8), (-3.5, 3.35, 9.2), al, rot_=(0, 0, -38), pivot=(-3.5, 3.2, 8), name="skidup")
    # radiator and hoses
    rp = dict(rot_=(0, 0, -12), pivot=(-3.65, 9.3, 8))
    b.box((-4.1, 7.6, 5.7), (-3.2, 11.0, 10.3), RADI, name="radiator", **rp)
    b.box((-4.25, 10.9, 5.5), (-3.05, 11.5, 10.5), M.ALU, name="radtank", **rp)
    b.box((-4.25, 7.15, 5.5), (-3.05, 7.7, 10.5), M.ALU, name="radtank", **rp)
    b.path([(-2.6, 11.0, 6.3), (0.4, 11.4, 6.2), (3.2, 11.2, 6.8), (4.4, 11.6, 7.4)], .62, M.RUBBER, name="hose")
    b.path([(-3.4, 7.4, 9.8), (-0.6, 6.3, 9.9), (2.6, 5.8, 10.2), (5.0, 6.2, 10.3)], .58, M.RUBBER, name="hose")
    # bumper: upright hoop with a cross tube and a small mesh
    T = M.ALU.but(name="bumper", color=(172, 174, 178), dirt=.8)
    pipe([(-4.2, 4.6, 9.4), (-7.0, 4.7, 10.1), (-8.8, 5.6, 10.4), (-9.2, 7.0, 10.3), (-8.9, 8.2, 9.6)], .62, T, "bumper")
    b.tube((-8.9, 8.2, 6.2), (-8.9, 8.2, 9.8), .31, T, name="bumpertop")
    b.tube((-9.1, 6.8, 5.5), (-9.1, 6.8, 10.5), .27, T, name="bumperbar")
    b.tube((-8.1, 5.2, 5.6), (-8.1, 5.2, 10.4), .27, T, name="bumperbar")
    b.box((-8.7, 5.2, 5.9), (-8.5, 6.8, 10.1), MESH, rot_=(0, 0, 32), name="bumpermesh")
    b.path([(-8.8, 8.1, 9.2), (-5.6, 7.6, 9.2), (-3.8, 7.4, 9.0)], .46, T, sym=True, name="bumperstay")
    # nerf bars with nets, and pegs
    pipe([(3.9, 4.4, 10.2), (4.05, 4.9, 14.6), (4.75, 5.1, 16.4), (10.6, 5.0, 16.4), (11.7, 4.7, 14.8), (11.5, 4.4, 10.2)], .72, T, "nerf")
    b.box((4.0, 4.06, 10.3), (11.3, 4.10, 16.3), NET, rot_=(-10, 0, 0), name="net", sym=True, skip=("north", "south", "east", "west"))
    for x in (4.6, 5.8, 7.0, 8.2, 9.4, 10.4):
        b.box((x - .16, 4.60, 16.0), (x + .16, 5.50, 16.82), M.RUBBER, name="strap", sym=True)
    b.box((9.2, 3.95, 10.3), (10.7, 4.35, 14.7), M.DARKMETAL, name="peg", sym=True)
    for k in range(4):
        for x in (9.28, 10.62):
            b.box((x - .1, 4.3, 10.9 + k * 1.05), (x + .1, 4.62, 11.3 + k * 1.05), M.STEEL, name="tooth", sym=True, skip=("down",))
    b.beam((9.9, 4.0, 9.6), (9.9, 4.1, 10.6), 1.1, .7, M.DARKMETAL, name="pegmount", sym=True)
    # shift lever (left), brake pedal (right)
    b.path([(8.4, 5.1, 10.9), (6.6, 4.9, 11.5), (6.2, 5.2, 11.6)], .34, M.STEEL, name="shifter")
    b.box((5.9, 5.0, 11.4), (6.5, 5.4, 12.7), M.RUBBER, name="shiftpad")
    b.path([(10.2, 4.6, 5.4), (8.0, 4.7, 4.6), (6.4, 5.2, 4.4)], .36, M.STEEL, name="pedal")
    b.box((5.7, 5.1, 3.4), (6.7, 5.45, 4.8), M.DARKMETAL, name="pedalpad")
    # grab bar
    pipe([(20.8, 13.6, 9.8), (22.6, 13.0, 10.8), (24.0, 13.2, 11.2), (24.5, 13.7, 10.4), (24.5, 13.7, 8.0)], .6, T, "grab")
    # drop hitch: hangs from the end of the subframe behind the axle, braced forwards above it (the axle swings in between)
    pipe([(21.8, 14.4, 9.35), (22.5, 11.0, 9.2), (22.9, 7.2, 8.75), (22.9, 4.6, 8.75)], .56, F, "drop")
    pipe([(18.3, 12.5, 9.75), (21.2, 9.6, 9.3), (22.8, 7.4, 8.8)], .46, F, "dropbrace")
    b.tube((22.5, 10.9, 6.7), (22.5, 10.9, 9.3), .26, F, sides=4, name="dropcross")
    b.box((22.72, 4.35, 7.1), (23.0, 7.3, 8.9), M.DARKMETAL, name="dropplate")
    for y in (6.5, 4.75):
        for z in (7.42, 8.58):
            b.box((22.95, y - .15, z - .15), (23.12, y + .15, z + .15), M.STEEL, name="dropbolt")
    tow_ball(b, TOW, (22.5, 23.75), 4.95)


def engine(b):
    """Liquid-cooled 450 single, cylinder leaning back a little."""
    piv = (6.4, 7.2, 8)

    def up(lo, hi, mat, **kw):
        return b.box(lo, hi, mat, rot_=(0, 0, 9), pivot=piv, **kw)
    # crankcase with a centre seam, rounded front
    b.box((4.0, 3.9, 6.1), (11.2, 7.6, 9.9), CASE, name="case")
    b.box((4.4, 4.3, 7.94), (11.6, 8.0, 8.06), CASED, name="seam")
    b.cyl((5.6, 5.8, 8), "z", 2.05, 3.7, CASE, sides=12, name="crank")
    b.box((8.2, 7.2, 6.4), (11.4, 8.5, 9.6), CASE, rot_=(0, 0, -8), name="gearbox")
    # right: clutch cover; left: ignition cover and sprocket guard
    ring = CASED.but(name="clutchface", pattern=lambda c: np.where(np.abs(np.hypot(c.P[:, 0] - 7.6, c.P[:, 1] - 5.8) - 1.2) < .10, 1.5, 1))
    b.cyl((7.6, 5.8, 5.85), "z", 1.75, .7, CASED, cap=ring, sides=16, name="clutch")
    b.cyl((7.6, 5.8, 5.45), "z", 1.05, .3, M.DARKMETAL, sides=12, name="clutchcap")
    b.box((4.2, 4.4, 5.75), (6.6, 7.1, 6.2), CASED, name="pumpcover")
    b.radial((7.6, 5.8, 5.4), "z", 6, lambda h: h.box((7.45, 7.15, 5.42), (7.75, 7.45, 5.62), M.STEEL, name="cb"))
    b.cyl((5.7, 5.8, 10.15), "z", 1.65, .7, CASED, sides=16, name="stator")
    b.cyl((5.7, 5.8, 10.55), "z", .95, .25, M.DARKMETAL, sides=12, name="statorcap")
    b.radial((5.7, 5.8, 10.5), "z", 6, lambda h: h.box((5.55, 7.05, 10.36), (5.85, 7.35, 10.58), M.STEEL, name="cb"))
    b.box((8.3, 4.5, 9.8), (10.9, 7.0, 11.25), PB, name="sprocketguard")
    b.box((8.7, 4.9, 11.2), (10.4, 6.6, 11.33), M.DARKMETAL, name="guardplate")
    # cylinder, head, cam cover
    up((4.6, 7.2, 6.35), (8.0, 9.4, 9.65), M.ENGINE.but(name="barrel", color=(112, 114, 119), pattern=M.fins(.55, .4)), name="barrel")
    up((4.4, 9.35, 6.2), (8.2, 9.55, 9.8), M.STEEL, name="gasket")
    up((4.5, 9.5, 6.3), (8.1, 11.0, 9.7), CASE, name="head")
    up((4.75, 11.0, 6.5), (7.85, 11.7, 9.5), M.Mat("camcover", (150, 46, 34), grain=.05, edge=.2, mottle=.06), name="camcover")
    up((5.2, 11.6, 7.0), (7.4, 11.95, 9.0), CASED, name="camcap")
    for x in (4.95, 7.6):
        for z in (6.65, 9.3):
            up((x - .14, 11.6, z - .14), (x + .14, 11.86, z + .14), M.STEEL, name="cbolt")
    up((5.9, 11.0, 9.5), (6.6, 11.6, 9.95), M.RUBBER, name="plugcap")
    b.path([(6.0, 11.6, 9.8), (7.4, 12.3, 10.1), (9.4, 12.0, 10.0)], .26, M.RUBBER, name="htlead")
    b.box((8.5, 11.5, 9.35), (9.7, 12.4, 9.95), PB, name="coil")
    # throttle body, boot, airbox, battery tray
    b.cyl((8.9, 10.3, 8), (1, .1, 0), .95, 1.7, M.CASTALU, sides=12, name="throttlebody")
    b.cyl((10.2, 10.45, 8), (1, .1, 0), .88, 1.3, M.RUBBER, sides=12, name="boot")
    b.box((14.9, 8.8, 6.3), (17.2, 13.2, 9.7), PB, rot_=(0, 0, 12), name="airbox")
    b.box((9.0, 11.2, 6.7), (13.0, 13.4, 9.3), PB, name="airduct")
    side = [(11.9, 12.9, 9.9), (16.4, 13.4, 9.9), (16.0, 10.4, 9.9), (13.3, 8.5, 9.9), (12.1, 8.9, 9.9)]
    K.poly(b, side, PB.but(name="ribbed", pattern=lambda c: np.where(((c.P[:, 0] + .35 * c.P[:, 1]) / .9) % 1 < .22, .5, 1.05)), out=(0, 0, 1), sym=True, name="aircover")
    b.box((2.6, 11.9, 6.9), (9.2, 15.0, 9.1), PB, name="tankbase")
    b.box((7.2, 7.9, 7.7), (12.2, 12.6, 8.3), PB, name="bulkhead")
    b.cyl((10.6, 8.75, 8), "z", .75, 3.6, CASED, sides=8, name="starter")
    b.box((10.2, 8.9, 7.0), (12.2, 11.0, 9.0), PB, name="reg")
    # frame spar: pressed plate from the tank to the swingarm pivot
    spar = [(7.4, 13.0), (12.5, 12.8), (8.2, 11.7), (12.6, 9.6), (10.0, 10.6), (12.3, 7.6), (11.1, 8.4), (11.9, 4.9), (10.9, 4.9)]
    K.skin(b, [(x, y, 10.15 - .02 * abs(y - 9)) for x, y in spar], [(0, 1, 2), (2, 1, 3, 4), (4, 3, 5, 6), (6, 5, 7, 8)], M.FRAME.but(name="spar", color=(96, 99, 106), wear=.1),
           out=(0, 0, 1), th=.3, sym=True, name="spar")
    for x, y in ((11.5, 12.2), (11.6, 9.6), (11.7, 7.2)):
        b.box((x - .2, y - .2, 10.0), (x + .2, y + .2, 10.34), M.STEEL, name="sparbolt", sym=True)
    # oil tank behind the down tubes, fan on the radiator
    b.box((0.95, 5.4, 6.2), (2.0, 11.2, 9.8), M.CASTALU.but(name="oiltank", color=(104, 107, 113)), name="oiltank")
    b.cyl((1.5, 11.4, 9.0), "y", .4, .5, M.BLACKMETAL, sides=8, name="oilcap")
    b.cyl((-2.95, 9.4, 8), (1, -.2, 0), 1.7, .5, PB, sides=12, name="fan")
    b.box((8.5, 9.9, 9.0), (9.5, 10.7, 9.5), M.DARKMETAL, name="tps")
    b.box((16.6, 11.4, 6.8), (20.2, 13.2, 9.2), PB, name="tray")
    # oil lines
    b.path([(5.0, 4.8, 10.3), (3.5, 5.6, 9.9), (3.6, 8.6, 9.9), (5.0, 9.8, 9.8)], .26, M.STEEL, name="oilline")
    b.cyl((3.9, 5.2, 8), "x", .68, .8, M.BRASS, sides=8, name="filter")
    # header: out of the front of the head, round the right side, mid pipe, silencer
    b.path([(4.2, 9.6, 7.5), (3.0, 9.6, 7.2), (2.4, 8.9, 6.5), (2.6, 8.2, 5.7), (3.8, 7.9, 5.3), (6.0, 8.5, 5.3), (9.4, 9.6, 5.6), (12.0, 9.9, 5.2), (13.0, 10.1, 4.8)],
           .95, HEAT, round_=True, name="header")
    b.cyl((4.0, 9.6, 7.4), (1, 0, .25), .75, .4, M.STEEL, sides=8, name="flange")
    b.box((5.6, 8.1, 4.55), (9.2, 9.5, 4.72), M.DARKMETAL.but(name="heatshield", pattern=M.louvres(.9, 0)), rot_=(0, 0, 17), name="heatshield")
    a, c = v3((12.9, 10.1, 4.75)), v3((22.4, 12.1, 4.55))
    d = (c - a) / np.linalg.norm(c - a)
    b.cyl(a + d * .5, d, .85, 1.2, M.STEEL, sides=12, name="cone")
    b.cyl((a + c) / 2 + d * .3, d, 1.22, np.linalg.norm(c - a) - 2.0, CAN, sides=12, name="can")
    e = np.array([d[1], -d[0], 0])                                              # down, square to the pipe
    bc = v3((17.45, 11.05, 3.28))
    word = M.stamp(M.text_mask("FALX"), bc + d * 1.875 - e * .625, -d, e, .25)
    badge = M.BLACKMETAL.but(name="badge", density=8, pattern=lambda k: np.where((word(k) & (k.n[2] < -.5))[:, None], (226, 226, 220), np.nan))
    b.box(bc - v3((2.2, .85, .12)), bc + v3((2.2, .85, .12)), badge, rot_=(0, 0, math.degrees(math.asin(d[1]))), name="badge")
    for t in (1.25, 8.6):
        b.cyl(a + d * t, d, 1.30, .45, M.DARKMETAL, sides=12, name="canband")
    b.cyl(c - d * .25, d, 1.10, .9, M.DARKMETAL, sides=12, name="endcap")
    b.cyl(c + d * .35, d, .60, .6, M.STEEL, cap=M.BLACKMETAL.but(name="bore", color=(14, 14, 16)), sides=8, name="tip")
    b.beam(a + d * 5.2 + v3((0, 1.1, 0)), (18.4, 13.6, 6.2), .5, .22, M.DARKMETAL, name="hanger")


# ---- side profiles of the bodywork (x, y), nose -> tail
HOOD = [(-8.5, 11.2), (-6.9, 12.25), (-4.2, 13.6), (-1.2, 14.45), (1.3, 14.95)]
TANK = [(3.2, 14.95), (4.3, 15.7), (6.6, 15.9), (9.2, 15.15)]
SEATP = [(8.6, 15.3), (10.2, 15.05), (13.6, 15.0), (16.2, 15.35), (18.6, 16.0), (20.6, 16.35)]
# facets: rows nose -> tail, columns centre -> outside
HOODV = [(-8.6, 11.2, .75, -7.8, 10.75, 2.3), (-6.9, 12.3, 1.15, -6.4, 11.55, 3.1), (-4.2, 13.65, 1.45, -4.1, 12.6, 3.35), (-1.2, 14.5, 1.65, -1.2, 13.3, 3.4),
         (0.9, 14.95, 1.75, 0.8, 13.65, 3.35)]          # x, y, half width of the spine; the same of the lower edge
FRONTV = [
    [(-7.1, 11.25, 11.2), (-6.5, 11.55, 13.3), (-5.4, 12.25, 15.9), (-5.0, 11.5, 17.0)],
    [(-4.6, 12.75, 11.2), (-4.3, 13.2, 13.4), (-3.7, 13.45, 16.1), (-3.5, 12.3, 17.5)],
    [(-1.6, 13.25, 11.2), (-1.5, 13.6, 13.5), (-1.3, 13.7, 16.2), (-1.3, 12.5, 17.65)],
    [(1.3, 12.95, 11.2), (1.4, 13.2, 13.5), (1.5, 13.1, 16.1), (1.5, 12.0, 17.5)],
    [(3.4, 11.4, 11.2), (3.6, 11.5, 13.5), (3.75, 11.35, 15.8), (3.75, 10.5, 17.0)],
    [(4.6, 9.0, 11.3), (4.8, 8.8, 13.4), (4.9, 8.7, 15.4), (4.9, 8.4, 16.4)],
]
REARV = [
    [(12.7, 13.0, 10.6), (12.2, 11.2, 12.2), (11.85, 9.5, 14.2), (11.9, 9.3, 16.6)],
    [(14.0, 14.5, 10.6), (13.7, 13.3, 12.2), (13.3, 12.4, 14.4), (13.3, 11.8, 17.0)],
    [(16.2, 15.0, 10.6), (16.2, 14.3, 12.3), (16.1, 13.9, 14.5), (16.1, 13.1, 17.5)],
    [(19.0, 15.7, 10.4), (19.0, 14.9, 12.2), (18.9, 14.4, 14.5), (18.8, 13.6, 17.4)],
    [(21.6, 16.3, 10.1), (21.5, 15.7, 11.8), (21.3, 15.1, 14.1), (21.0, 14.3, 16.5)],
    [(24.0, 16.75, 9.7), (23.9, 16.4, 11.0), (23.6, 15.9, 12.9), (23.0, 15.2, 14.9)],
]
SIDEV = [               # tank shroud and side panel in one: rows top, belly crease, lower edge; columns front -> rear
    [(0.8, 14.65, 10.15), (3.6, 15.0, 10.35), (7.0, 15.05, 10.35), (10.0, 14.35, 10.3), (13.1, 14.35, 10.8)],
    [(-0.9, 12.7, 11.1), (3.0, 13.0, 11.35), (7.0, 12.9, 11.0), (10.2, 12.75, 10.6), (12.8, 12.6, 10.85)],
    [(0.8, 10.5, 10.9), (3.4, 10.4, 11.05), (6.4, 11.5, 10.8), (10.0, 11.6, 10.45), (11.9, 11.3, 10.5)],
]

def cut(prof, x0=None, x1=None):
    """The part of a profile between x0 and x1."""
    xs, ys = [p[0] for p in prof], [p[1] for p in prof]
    x0, x1 = xs[0] if x0 is None else x0, xs[-1] if x1 is None else x1
    return [(x0, float(np.interp(x0, xs, ys)))] + [p for p in prof if x0 + .05 < p[0] < x1 - .05] + [(x1, float(np.interp(x1, xs, ys)))]


def band(g, prof, z0, w, mat, roll=0.0, dy=0.0, yaw=0.0, thick=.34, name="band", out=(0, 1, 0), ext=.03, **kw):
    """Strip of body panels along a side profile: from the plane z = z0 outwards by w, rolled down by `roll` degrees (and its
    sideways direction turned back by `yaw`). All cells share that direction, so they join without steps. Left + right."""
    r, q = math.radians(roll), math.radians(yaw)
    d = np.array([math.sin(q) * math.cos(r), -math.sin(r), math.cos(q) * math.cos(r)]) * w
    G = [[(x, y + dy, z0), np.array([x, y + dy, z0]) + d] for x, y in prof]
    return skin(g, G, mat, thick=thick, name=name, out=out, ext=ext, fit=1, flat=True, **kw)


def side_gfx(c):
    """Shroud and side panel as one design: FALX, a raked line, slash and black bar, then a white board with 450."""
    x, y = c.P[:, 0], c.P[:, 1]
    v = x + 0.95 * (y - 13.2)
    g = np.select([v > 9.05, v > 8.65, v > 7.05, v > 6.7, v > 6.35], [5, 6, 2, 1, 3], 0)
    g = np.where(M.lettering("450", (10.95, 13.5), .25)(c), 6, g)
    return np.where(M.lettering("FALX", (3.1, 13.9), .25)(c), 5, g)


def flat_list(G):
    return [p for row in G for p in row]


def bodywork(b):
    B = PB
    # ---- hood: one faceted shell, spine and falling sides
    V = [(a, b_, 8 + k * w) for x, y, c, x2, y2, s in HOODV for a, b_, k, w in ((x2, y2, -1, s), (x, y, -1, c), (x, y, 1, c), (x2, y2, 1, s))]
    K.skin(b, V, K.grid(5, 4), P, out=(0, 1, 0), back=B, name="hood", rimmat=P)
    edge(b, [(0.95, 14.75, 9.6), (0.85, 13.5, 11.3)], .26, .36, B)
    # ---- front fenders, close over the tyres at full bump, with a long drop behind them
    K.skin(b, flat_list(FRONTV), K.grid(6, 4), P, out=lambda c: c - np.array([XF, 7.5, 13.0]), back=B, rimmat=PE, sym=True, name="ff")
    # black inner wall of the wheel arch
    skin(b, [[(-5.4, 12.0, 11.3), (-5.2, 9.0, 11.0)], [(-2.9, 13.0, 11.3), (-3.2, 10.2, 10.7)]], B, thick=.2, out=(0, 0, 1), name="inner", under=None)
    # ---- nose: raked black face that carries the lamps, a painted keel between them
    skin(b, [[(-8.25, 11.0, 8.6), (-6.95, 11.2, 11.7)], [(-7.5, 8.6, 8.6), (-6.3, 9.2, 10.7)]], B, thick=.6, out=(-1, 0, .3), name="face", under=None)
    b.beam((-8.45, 11.05, 8), (-7.75, 8.5, 8), 1.5, .5, P, up=(-1, 0, 0), name="keel")
    b.beam((-7.8, 8.7, 8), (-6.0, 7.9, 8), 1.9, .4, B, up=(0, -1, 0), name="chin")
    skin(b, [[(-7.5, 8.65, 8.8), (-6.3, 9.2, 10.7)], [(-5.6, 7.9, 8.8), (-4.9, 8.6, 10.4)]], B, thick=.3, out=(0, -1, 0), name="chin", under=None)
    # ---- tank cover: top, rolled shoulders, side panel, black scoop over the radiator, a winglet
    slabs(b, [(x, y, 1.45) for x, y in TANK], PT, .5, "tank", lift=0)
    band(b, TANK, 9.45, 1.55, PT, roll=48, thick=.4, name="shoulder")
    b.cyl((5.4, 15.95, 8), "y", .85, .5, M.DARKMETAL, sides=12, name="cap")
    b.cyl((5.4, 16.2, 8), "y", .5, .3, M.ALU, sides=8, name="captop")
    b.path([(5.4, 16.3, 8), (4.3, 16.6, 8.1), (3.5, 15.6, 8.1)], .2, M.RUBBER, name="vent")
    # shroud and side panel: one shell from the nose of the tank to the rear fender
    sh = P.but(name="shroud", asym=True, density=8, graphics=side_gfx, wear=0.02)
    K.skin(b, flat_list(SIDEV), K.grid(3, 5), sh, out=(0, 0, 1), back=B, rimmat=B, sym=True, name="shroud")
    # louvred scoop of the radiator behind its lower edge
    b.box((-0.9, 9.4, 10.45), (5.0, 12.0, 10.7), B.but(name="scoop", pattern=lambda c: np.where(((c.P[:, 0] - .5 * c.P[:, 1]) / 1.1) % 1 < .3, .45, 1.05)), rot_=(8, 2, 0),
          name="scoop", sym=True)
    b.box((1.0, 14.0, 6.7), (3.5, 14.5, 9.3), B, rot_=(0, 0, 4), name="dash")
    b.cyl((2.9, 14.7, 9.0), "y", .32, .4, M.STEEL, sides=8, name="key")
    # ---- seat: a narrow nose, a dip for the rider, a raised tail
    wd = (1.55, 1.9, 2.3, 2.45, 2.3, 1.9)
    slabs(b, [(x, y, w - .45) for (x, y), w in zip(SEATP, wd)], SEAT, 1.1, "seat", lift=0)
    for k in range(5):
        (x0, y0), (x1, y1), w0, w1 = SEATP[k], SEATP[k + 1], wd[k], wd[k + 1]
        b.beam((x0, y0 - .35, 8 + w0 - .28), (x1, y1 - .35, 8 + w1 - .28), .95, .5, SEAT, roll=38, ext=.06, name="seatroll", sym=True)
        b.beam((x0, y0 - .95, 8 + w0 + .02), (x1, y1 - .95, 8 + w1 + .02), .5, 1.0, SEAT, ext=.06, name="seatside", sym=True)
    b.box((20.3, 15.0, 6.45), (20.7, 16.25, 9.55), SEAT, rot_=(0, 0, 12), name="seatend")
    # ---- rear fenders
    K.skin(b, flat_list(REARV), K.grid(6, 4), P, out=lambda c: c - np.array([17.2, 7.0, 13.0]), back=B, rimmat=PE, sym=True, name="rf")
    # black inner fender: an arch just clear of the tyre at full bump, its side closed up to the painted lip
    arc = [(16.95 + 5.22 * math.sin(math.radians(t)), 7.8 + 5.22 * math.cos(math.radians(t))) for t in (-40, -20, 2, 24, 46)]
    K.skin(b, [(x, y, z) for x, y in arc for z in (13.1, 16.5)], K.grid(5, 2), B, out=lambda c: c - np.array([16.95, 7.8, c[2]]), back=B, rim=False, th=.2, sym=True, name="liner")
    lip = [(15.2, 12.85, 16.5), (17.1, 13.05, 17.0), (19.4, 13.5, 16.8), (20.6, 13.9, 16.45)]
    K.skin(b, [q for (x, y), t in zip(arc[1:], lip) for q in (t, (x, y, 16.5))], K.grid(4, 2), B, out=(0, 0, 1), rim=False, th=.2, sym=True, name="skirt")
    (x, y), t = arc[-1], lip[-1]
    edge(b, [(x, y + .1, 13.1), (x, y + .1, 16.4), (t[0] + .05, t[1], t[2] - .1)], .28, .28, B)
    # tail: spine behind the seat with a black vent
    slabs(b, [(20.4, 15.9, 2.3), (22.2, 16.25, 2.3), (24.0, 16.65, 2.3)], P, .5, "tail", lift=0, face_mats={"down": B})
    b.beam((20.9, 16.02, 8), (23.4, 16.54, 8), 1.5, .16, B, name="tailvent")
    b.beam((19.8, 14.6, 8), (23.5, 15.5, 8), 4.6, .5, B, name="tailunder")
    b.path([(17.8, 13.6, 9.8), (18.2, 13.7, 13.4)], .4, M.FRAME, name="strut", sym=True)
    b.path([(-1.2, 12.3, 10.2), (-1.2, 13.1, 12.6)], .36, M.FRAME, name="strut", sym=True)


def lamps(b, on, br):
    # twin slanted lamps set into the nose: a large outer lens and a small inner one, inner ends low
    for c, w, h in (((-7.82, 9.95, 10.1), 1.75, 1.15), ((-7.95, 9.55, 9.0), .6, .75)):
        C.lamp(b, on, c, w, h, depth=.6, rot_=(-15, 22, -16), bezel=.14, sym=True, lens=LENS)
    b.beam((-8.45, 10.25, 8.75), (-7.35, 11.0, 11.35), .55, .16, P.but(name="brow"), name="brow", sym=True)
    # tail lamp in the end of the tail: running light and brake
    q = (24.05, 15.85, 8)
    C.lamp(b, None, q, 3.4, .75, depth=.6, face="east", lens=M.TAIL.but(name="tail", color=(176, 26, 22), ao=.1), bezel=.2, rot_=(0, 0, -10))
    on.box((24.0, 15.7, 6.3), (24.2, 16.0, 9.7), M.TAIL_ON, rot_=(0, 0, -10), pivot=q, name="tailon")
    br.box((24.0, 15.48, 6.35), (24.26, 16.22, 9.65), M.BRAKE_ON, rot_=(0, 0, -10), pivot=q, name="brakeon")
    for p in on.parts + br.parts:       # the lit lenses enclose the unlit ones
        p.h += .035


def handlebars(v):
    a = math.radians(RAKE)
    ax, px = np.array([math.sin(a), math.cos(a), 0]), np.array([math.cos(a), -math.sin(a), 0])
    s = v3(STEM)
    g = v.group("Bars", STEM, (0, 0, -RAKE))
    top = s + ax * 11.3
    g.tube(s - ax * .5, top, .42, M.DARKMETAL, sides=8, name="stem")
    g.beam(s + px * -.2, s + px * TIE_ARM, 2.4, .35, M.STEEL, name="pitman")        # carries the tie rod ends
    # clamp, bar, pad
    q = v3((3.15, 16.95, 8))
    g.beam(top - ax * .4, q, 2.6, .9, M.ALU, up=(-1, 0, 0), name="clamp")
    B = M.ALU.but(name="bar", color=(196, 198, 202))
    g.tube((q[0], q[1], 8 - 1.9), (q[0], q[1], 8 + 1.9), .34, B, name="bar")
    g.path([(3.15, 16.95, 9.8), (3.0, 17.35, 10.35), (3.35, 17.15, 11.0), (3.45, 17.05, 14.0)], .6, B, round_=True, sym=True, name="bar")
    g.tube((2.85, 17.95, 5.9), (2.85, 17.95, 10.1), .22, B, name="crossbar")
    g.beam((3.05, 17.2, 10.2), (2.85, 18.0, 10.0), .4, .4, M.DARKMETAL, name="xclamp", sym=True)
    word = M.text_mask("FALX")
    back, fore = M.stamp(word, (3.6, 18.45, 9.2), (0, 0, -1), (0, -1, 0), .16), M.stamp(word, (2.1, 18.45, 6.8), (0, 0, 1), (0, -1, 0), .16)
    g.box((2.3, 17.5, 6.3), (3.4, 18.6, 9.7), P.but(name="pad", asym=True, density=8, graphics=lambda c: np.where(
        (back(c) & (c.n[0] > .5)) | (fore(c) & (c.n[0] < -.5)), 5, 6)), name="barpad")
    # grips, flanges, levers, perches
    g.tube((3.43, 17.06, 10.9), (3.45, 17.05, 14.1), .46, M.GRIP, sides=8, name="grip", sym=True)
    g.cyl((3.43, 17.06, 10.75), "z", .72, .22, M.RUBBER, sides=8, name="flange", sym=True)
    g.cyl((3.45, 17.05, 14.2), "z", .56, .25, M.ALU, sides=8, name="barend", sym=True)
    g.box((2.55, 16.75, 9.9), (3.35, 17.45, 10.65), M.DARKMETAL, name="perch", sym=True)
    g.path([(2.7, 17.0, 10.5), (2.0, 17.0, 11.2), (1.85, 17.0, 13.4), (1.65, 17.0, 13.8)], .34, M.ALU, h=.22, name="lever", sym=True)
    # thumb throttle (right), kill switch (left), master cylinder
    g.box((3.0, 16.5, 4.9), (4.1, 17.7, 5.7), M.DARKMETAL, name="throttlebox")
    g.path([(3.8, 16.7, 4.9), (4.3, 16.5, 4.4), (4.35, 16.45, 3.3)], .4, PB, h=.24, name="thumb")
    g.box((2.2, 17.35, 5.0), (3.3, 18.0, 6.1), M.BLACKMETAL, rot_=(0, 12, 0), name="master")
    g.box((3.1, 17.35, 10.1), (3.7, 17.8, 10.7), M.Mat("kill", (190, 30, 26), edge=.15), name="kill")
    # number board on the front of the bars
    th = math.radians(16)
    d, ce = np.array([math.sin(th), -math.cos(th), 0]), v3((1.55, 17.35, 8))
    n, px_ = np.array([-math.cos(th), -math.sin(th), 0]), .46
    side = v3((0, 0, 1))
    face = board("42", ce - d * 2.5 * px_ - side * 3.5 * px_, (0, 0, 1), d, px_)
    out = [(-1.6, -1.65), (1.6, -1.65), (2.1, -1.0), (2.1, .8), (1.35, 1.7), (-1.35, 1.7), (-2.1, .8), (-2.1, -1.0)]
    K.poly(g, [ce + side * a + d * h for a, h in out], face, out=n, th=.2, ew=.26, back=PB, along=(0, 0, 1), rimmat=M.PAINT.but(name="boardrim", density=6), name="board")
    # moulded black back: raised rim and ribs, two rubber mounts with bolts, a loom tied to it
    for (a, h), (a2, h2) in zip(out, out[1:] + out[:1]):
        g.beam(ce + side * a * .86 + d * h * .86 - n * .27, ce + side * a2 * .86 + d * h2 * .86 - n * .27, .2, .26, PB, up=tuple(-n), ext=.05, name="backrim")
    for a in (-.75, .75):
        g.beam(ce + side * a - d * 1.4 - n * .25, ce + side * a + d * 1.4 - n * .25, .22, .18, M.BLACKMETAL, up=tuple(-n), name="backrib")
    g.beam(ce - side * 1.7 - d * .55 - n * .26, ce + side * 1.7 - d * .55 - n * .26, .22, .18, M.BLACKMETAL, up=tuple(-n), name="backrib")
    for a in (-1.15, 1.15):
        g.beam(ce + side * a - d * .5 - n * .25, v3((2.85, 17.95, 8 + a)), .55, .3, M.DARKMETAL, name="boardstay")
        g.box(v3((2.85, 17.95, 8 + a)) - (.3, .3, .3), v3((2.85, 17.95, 8 + a)) + (.3, .3, .3), M.RUBBER, name="mount")
        g.box(ce + side * a * 1.35 - d * 1.15 - n * .3 - .14, ce + side * a * 1.35 - d * 1.15 - n * .3 + .14, M.STEEL, name="boardbolt")
    # cables sweeping down to the stem
    rub = M.RUBBER.but(name="cable", dirt=.5)
    for p in ([(2.5, 16.8, 10.3), (2.05, 16.0, 10.1), (1.75, 14.9, 9.1), (1.5, 13.6, 8.55), (0.6, 11.6, 8.5)],
              [(2.5, 16.8, 5.5), (2.0, 15.9, 5.9), (1.7, 14.8, 6.9), (1.45, 13.6, 7.45), (0.5, 11.4, 7.5)],
              [(3.4, 16.6, 5.2), (2.9, 15.8, 6.0), (2.1, 14.4, 7.2)],
              [(2.6, 18.2, 6.0), (2.15, 18.35, 6.6), (2.1, 17.0, 6.9), (2.0, 15.6, 7.4)], [(2.9, 17.9, 10.4), (2.15, 18.1, 9.5), (2.1, 16.8, 9.2), (2.0, 15.4, 8.6)]):
        g.path(p, .22, rub, name="cable")


def front(v, body):
    # ---- A-arms and tie rod (left, mirrored at the end)
    low = body.group("ArmLowFL", (XF, *LOW_IN))
    up = body.group("ArmUpFL", (XF, *UP_IN))
    A = M.FRAME.but(name="arm", color=(60, 62, 68), wear=.22)
    for g, i, o, r in ((low, LOW_IN, LOW_OUT, .36), (up, UP_IN, UP_OUT, .30)):
        for s in (-1, 1):
            g.tube((XF + s * 2.1, *i), (XF + s * .32, o[0], o[1] - .35), r, A, sides=8, name="arm")
            g.box((XF + s * 2.1 - .31, i[0] - r * 1.3, i[1] - r * 1.3), (XF + s * 2.1 + .31, i[0] + r * 1.3, i[1] + r * 1.3), M.STEEL, name="bush")
        g.box((XF - .55, o[0] - .32, o[1] - .75), (XF + .55, o[0] + .32, o[1] + .05), M.STEEL, name="balljoint")
    y = LOW_IN[0] + (LOW_OUT[0] - LOW_IN[0]) * .62
    low.beam((XF - 1.0, y, 12.1), (XF + 1.0, y, 12.1), .5, .4, A, name="gusset")
    for s in (-.5, .5):
        low.beam((XF + s, FS_BOT[1] - .1, FS_BOT[2]), (XF + s, y - .1, 12.3), .5, .24, M.DARKMETAL, name="clevis")
    tx = XF + TIE_ARM
    ties = body.group("TieSteerFL", (tx, *TIE_IN))
    tie = ties.group("TieFL", (tx, *TIE_IN))
    tie.tube((tx, *TIE_IN), (tx, *TIE_OUT), .2, M.STEEL, sides=8, name="tie")
    for e in (TIE_IN, TIE_OUT):
        tie.box((tx - .3, e[0] - .25, e[1] - .3), (tx + .3, e[0] + .25, e[1] + .3), M.DARKMETAL, name="rodend")
    slo, sup, spr = coilover(body, "FL", FS_TOP, FS_BOT, .80, .27, 6, reservoir=(1.25, -.1, .15))
    # ---- knuckle and wheel
    zk = KING[2]
    su = v.group("SuspFL", (XF, R, zk))
    st = su.group("SteerFL", KING)
    st.beam((XF, LOW_OUT[0] - .1, zk), (XF, UP_OUT[0] + .1, zk), .75, 1.0, M.CASTALU, name="upright")
    st.cyl((XF, R, zk + .3), "z", .95, .9, M.CASTALU, sides=12, name="bearing")
    st.beam((XF, TIE_OUT[0] - .45, zk - .05), (tx + .15, TIE_OUT[0] - .45, zk - .05), .5, .35, M.CASTALU, name="steerarm")
    st.box((XF - 1.9, R + .3, zk - .45), (XF - .9, R + 1.5, zk + .55), M.BLACKMETAL, rot_=(0, 0, 20), name="caliper")
    st.beam((XF - 1.3, R + .7, zk), (XF, R + .3, zk), .4, .4, M.CASTALU, name="bracket")
    st.path([(XF - 1.4, R + 1.5, zk - .3), (XF - 1.0, R + 3.2, zk - 1.1), (XF - .3, R + 4.8, zk - 2.2)], .2, M.RUBBER, name="brakeline")
    w = st.group("WheelFL", (XF, R, ZW))
    wheel(w, (XF, R, ZW), 4.0, 2.75, 14)
    disc(w, (XF, R, zk + .15), 1.75)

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
    v.susp("suspfr", TRAVEL_F, lambda d: {nm(k): mir(t) for k, t in pose(d).items()})
    # steering: the bars turn about the raked stem, and the tie rods slide sideways with the pitman arm and the knuckle arms
    keys, rest = {}, np.array([0, 0, -RAKE])
    for f in range(21):
        q = LOCK * (f - 10) / 10
        t = math.radians(q)
        o = dict(off=(TIE_ARM * (math.cos(t) - 1), 0, -TIE_ARM * math.sin(t)))
        turn = dict(rot=(0, q, 0))
        keys[f] = {"Bars": dict(rot=tuple(np.array(euler(rot(*rest) @ rot(0, q, 0))) - rest)), "SteerFL": turn, "SteerFR": turn, "TieSteerFL": o, "TieSteerFR": o}
    v.anim("steer", 21, keys)
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])


def rear(v, body):
    px, py = SWING
    g = v.group("SwingArm", (px, py, 8))
    S = M.ALU.but(name="swing", color=(166, 168, 172), pattern=M.brushed(0, .06), dirt=1.2)
    g.beam((px, py, 9.75), (15.9, 4.95, 10.3), .85, 1.35, S, name="swing", sym=True, ext=.2)
    g.cyl((px, py, 8), "z", .75, 4.4, M.DARKMETAL, sides=8, name="pivot")
    g.beam((12.0, 5.25, 6.4), (12.0, 5.25, 9.6), 1.5, 1.1, S, name="brace")
    g.beam((12.8, 5.2, 8), (14.6, 5.3, 8), 1.2, .9, S, name="linkmount")
    g.cyl((XR, R, 8), "z", 1.15, 5.0, M.CASTALU, sides=12, name="carrier")
    g.beam((15.7, 4.95, 8), (17.0, 4.85, 8), 4.6, 1.5, M.CASTALU, name="carrierclamp")
    for z in (6.3, 9.7):
        g.box((16.0, 5.7, z - .16), (16.5, 6.1, z + .16), M.STEEL, name="clampbolt")
    # chain run and guard
    cz = 10.95
    for s in (-1, 1):
        g.beam((px - .9, py + s * .85, cz), (XR, R + s * 1.62, cz), .26, .34, CHAIN, name="chain")
    g.cyl((px - .9, py, cz), "z", .95, .3, M.CHAIN, sides=8, name="csprocket")
    g.beam((11.6, 7.15, cz), (16.0, 7.25, cz), .7, .22, PB, name="chainguard")
    g.beam((12.5, 6.2, cz - .5), (12.5, 7.2, cz - .4), .3, .5, PB, name="guardstay")
    g.box((XR - 2.1, R + .6, 5.2), (XR - 1.0, R + 1.9, 6.2), M.BLACKMETAL, rot_=(0, 0, 25), name="caliper")
    g.path([(XR - 1.6, R + 1.9, 5.7), (14.2, 7.0, 6.0), (11.2, 6.3, 6.2)], .22, M.RUBBER, name="brakeline")
    # axle, hubs and wheels turn together
    w = g.group("WheelRear", (XR, R, 8))
    w.tube((XR, R, 3.0), (XR, R, 13.0), .52, M.STEEL, sides=8, name="axle")
    w.cyl((XR, R, 12.9), "z", .95, 1.6, M.CASTALU, sides=8, name="hub", sym=True)
    holes = M.STEEL.but(name="sprocket", pattern=lambda c: np.where(np.abs(np.hypot(c.P[:, 0] - XR, c.P[:, 1] - R) - 1.05) < .2, .45, 1))
    w.cyl((XR, R, 10.95), "z", 1.75, .2, holes, sides=16, name="sprocket")
    disc(w, (XR, R, 5.7), 1.9)
    tmp = type(w)("rl", (XR, R, ZW))
    wheel(tmp, (XR, R, ZW), 4.7, 2.65, 12, rear=True)
    w.parts += tmp.parts + [p.mirrored(p.name + "M") for p in tmp.parts]
    lo, up, sp = coilover(body, "R", RS_TOP, RS_BOT, .95, .30, 5, reservoir=(1.3, .5, 0))

    def pose(d):
        a = arm_angle(SWING, (XR, R), d)
        p = np.array([px, py, 8.0])
        b = p + rot(0, 0, a) @ (v3(RS_BOT) - p)
        return {"SwingArm": dict(rot=(0, 0, a)), "ShockLowR": rigid_pose(lo, RS_BOT, RS_TOP, b, RS_TOP),
                "ShockUpR": rigid_pose(up, RS_TOP, RS_BOT, RS_TOP, b), "SpringR": C.shock_pose(sp, RS_TOP, RS_BOT, RS_TOP, b)}
    v.susp("susprear", TRAVEL_R, pose)
    v.spin("wheelspinrear", ["WheelRear"])
