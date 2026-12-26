"""FALX 42 crawler dozer: two running tracks, a semi-U blade as wide as four and a half blocks on push arms outside them, a cab with one seat over the
hull, and a three-shank ripper behind.

All points are written as P(x, y, h): h = distance from the centre plane towards the vehicle's left (+Z); `sym=True` adds the
right-hand twin. The blade and the dirt are simulated (sim/DirtBike.Sim/Dozer.cs, DirtPile.cs): its face stands
at FACE with the same width, height and wings as there, and the animation `blade` lifts it straight up and down."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle, rot, v3

# ---- the track: belt line H above the ground, wheels of radius R at XF and XR; every run is a whole number of shoes long
PITCH, N, M_ = 3.7, 12, 5                            # = dozer.trackPitch of the entity json; shoes on the ground, round one end
H, R = 1.1, PITCH * M_ / math.pi
XF, XR = 8 - PITCH * N / 2, 8 + PITCH * N / 2        # WheelFront / WheelRear = 1.39 blocks
TH, TW = 15.2, 3.8                                   # middle and half width of the left track (TrackHalf = 0.95 blocks)
CY = H + R

# ---- blade: DirtPile.HalfWidth, BladeHeight, WingFrom, Wing; dozer.bladeAhead
FACE = 8 - 16 * 2.6
BW, BH, WF, WING = 35.2, 23.2, 21.6, .6
BLADE = (-22.4, 28.8, 16)                            # px the animation goes down and up; key frames (see dozer.bladeLow / bladeHigh)
RIP = 48.0                                           # teeth, x = dozer.ripperBehind
RDOWN = 14.0


def P(x, y, h=0.0):
    return np.array([x, y, 8.0 + h])


# ---------------------------------------------------------------- materials

def paint(name, slot="primary", **kw):
    return M.PAINT.but(**{**dict(name=name, paint=slot, graphics=None, reflect=None, grain=.028, mottle=.05, edge=.14, wear=.07, dirt=1.0), **kw})


def over(mult, *layers):
    def f(c):
        o = np.full((len(c.P), 3), np.nan)
        for hit, col in layers:
            o[hit(c)] = col
        return (mult(c) if mult else np.ones(len(c.P))), o
    return f


def _polished(c):
    """Blade: the dirt has rubbed the lower two thirds down to steel, in streaks."""
    y, h = c.P[:, 1], c.P[:, 2] - 8
    n = M.fbm(np.stack([h * .8, y * .30, 0 * y], 1), 6, 21)
    k = y + 9 * (n - .5) + .10 * np.abs(h) * .5
    o = np.full((len(y), 3), np.nan)
    bare = k < 15.5
    s = .86 + .28 * M.vnoise(np.stack([h * 1.2, y * .12, 0 * y], 1), .5, 4)
    o[bare] = (np.array([[150, 148, 144]]) * s[:, None])[bare]
    rust = (k >= 15.5) & (k < 16.7)
    o[rust] = (118, 84, 58)
    return np.ones(len(y)), o


def _louvre(c):
    x, y = c.P[:, 0], c.P[:, 1]
    row = ((y - 16.0) / 1.25) % 1
    col = ((x + 14.5) / 6.1) % 1
    return np.where((y > 16.2) & (y < 22.4) & (col > .16) & (col < .84), .45 + .8 * row, 1.0)


def side_gfx(c):
    x, y = c.P[:, 0], c.P[:, 1]
    g = np.zeros(len(x), int)
    g[(y > 23.0) & (y < 25.6) & (x > -13.6) & (x < 3.6)] = 6
    return np.where(M.lettering("FALX 42", (-5.0, 24.3), .36)(c), 5, g)


BODY = paint("body")
BLADEF = paint("bladeface", pattern=_polished, seamless=True, density=4, wear=.02, edge=.05, dirt=.5)
BLADEB = paint("bladeback", dirt=1.4)
SIDE = paint("hoodside", graphics=side_gfx, asym=True, pattern=_louvre, density=6)
SUB = M.FRAME.but(name="subframe", color=(50, 52, 57), wear=.06)
DARK = M.PLASTIC_BLACK.but(name="innerblack", color=(27, 28, 31), edge=.10)
BLK = M.PLASTIC_BLACK
ROPS = M.Mat("rops", (46, 48, 53), grain=.035, mottle=.04, edge=.22, wear=.06, wear_color=(132, 132, 134), dirt=.7)
TOOL = M.STEEL.but(name="toolsteel", color=(138, 137, 134), grain=.06, mottle=.10, wear=.12, dirt=1.0, reflect=None)
SHOE = M.Mat("shoe", (92, 88, 84), grain=.09, mottle=.12, edge=.30, wear=.10, wear_color=(168, 166, 162), dirt=1.6)
GROUSER = SHOE.but(name="grouser", color=(136, 133, 128), dirt=1.0)
LINK = M.Mat("link", (62, 60, 59), grain=.08, mottle=.08, edge=.25, dirt=1.4)
ROLLER = M.Mat("roller", (74, 74, 76), grain=.06, edge=.25, wear=.14, dirt=1.3)
MESH = M.Mat("grille", (26, 27, 30), grain=.05, edge=0, density=6, pattern=lambda c: np.where(((c.P[:, 1]) / .8) % 1 < .45, .55, 1.5))
GRIP = M.Mat("grate", (70, 72, 78), grain=.05, edge=.2, dirt=1.0,
             pattern=lambda c: np.where(((np.floor(c.P[:, 0] / .55) + np.floor(c.P[:, 2] / .55)) % 2 < 1) & (abs(c.n[1]) > .5), 1.25, .85))
BORE = M.BLACKMETAL.but(name="bore", color=(13, 13, 15), edge=0, wear=0, dirt=0)
BEACON = M.Mat("beacon", (236, 132, 24), pattern=lambda c: 1.1 - .35 * ((c.P[:, 1] / .36) % 1 < .4), edge=.12, ao=.3, dirt=.2)
HAZARD = M.Mat("hazard", (228, 176, 34), pattern=lambda c: np.where(((np.abs(c.P[:, 2] - 8) + c.P[:, 1]) / 2.2) % 1 < .5, 1.0, .14), grain=.04, edge=.12, wear=.10, dirt=1.0)


def _pane(c):
    """Clear pane: a few short glints, nothing in the line of sight."""
    a = c.P[:, 0] if abs(c.n[2]) > .5 else c.P[:, 2]
    k = a + 1.15 * c.P[:, 1]
    g = np.zeros(len(k), bool)
    lo, hi = k.min(), k.max()
    for t, w in ((.17, .38), (.20, .14), (.84, .42), (.87, .15)):
        g |= np.abs(k - (lo + t * (hi - lo))) < w
    return g


PANE = M.GLASS.but(name="pane", color=(196, 214, 224), alpha=_pane)


# ---------------------------------------------------------------- helpers

def bx(g, x0, x1, y0, y1, h0, h1, mat, **kw):
    return g.box(P(x0, y0, h0), P(x1, y1, h1), mat, **kw)


def rigid_pose(g, bot, top, bot_new, top_new):
    """Like comps.shock_pose for a part that keeps its length: stays on bot and points at top."""
    d = v3(top_new) - v3(bot_new)
    p = C.shock_pose(g, top, bot, v3(bot_new) + d / np.linalg.norm(d) * np.linalg.norm(v3(top) - v3(bot)), bot_new)
    p.pop("stretch")
    return p


def flip(p):
    return np.array([p[0], p[1], 16 - p[2]])


def ram(body, tag, bot, top, r, share):
    """Hydraulic ram: barrel from bot (on the body), rod to top (on what moves). Returns f(top offset) -> poses."""
    out = []
    for s in ("L", "R"):
        a, b = (bot, top) if s == "L" else (flip(bot), flip(top))
        barrel, rod = C.spring_group(body, f"{tag}Barrel{s}", b, a), C.spring_group(body, f"{tag}Rod{s}", b, a)
        d = (b - a) / np.linalg.norm(b - a)
        L = np.linalg.norm(b - a)
        barrel.tube(a - d * .4, a + d * L * share, r, M.DARKMETAL, sides=8, name="barrel")
        barrel.cyl(a + d * (L * share), d, r * 1.12, .7, M.STEEL, sides=8, name="gland")
        rod.tube(a + d * L * .2, b, r * .52, M.CHROME, sides=8, name="rod")
        out.append((barrel, rod, a, b))

    def pose(off):
        off = v3(off)
        r = {}
        for barrel, rod, a, b in out:
            r[barrel.name] = rigid_pose(barrel, a, b, a, b + off)
            r[rod.name] = C.shock_pose(rod, b, a, b + off, a)
        return r
    return pose


# ---------------------------------------------------------------- the tracks

def on(cx, a):
    a = math.radians(a)
    return np.array([cx + R * math.sin(a), CY - R * math.cos(a)])


def track(v, body):
    side = body.group("TrackL", P(8, H, TH))
    ground, rear = side.group("ShoesGroundL", P(8, H, TH)), side.group("ShoesRearL", P(XR, CY, TH))
    top, front = side.group("ShoesTopL", P(XR, CY + R, TH), (0, 0, 180)), side.group("ShoesFrontL", P(XF, CY, TH))
    o = np.array([XF, H])
    bent = dict(skip=("north", "south"))
    m = bx(ground, XF - PITCH / 2 + .14, XF + PITCH / 2 - .14, H - .6, H - .05, TH - TW, TH + TW, SHOE, name="shoe")
    m += bx(ground, XF - .95, XF - .35, 0, H - .5, TH - TW + .05, TH + TW - .05, GROUSER, name="grouser")
    for h in (-1.25, 1.25):
        m += bx(ground, XF - PITCH / 2 - .2, XF + PITCH / 2 + .2, H - .1, H + 1.0, TH + h - .38, TH + h + .38, LINK, name="link")
    m += ground.cyl(P(XF - PITCH / 2, H + .45, TH), "z", .32, 3.3, M.STEEL, sides=4, name="pin", **{})

    def place(g, at, ang, tag):
        Q = rot(0, 0, ang)
        for p in m:
            c = p.copy(p.name + tag)
            c.c, c.R = v3(P(*at, 0)) + Q @ (p.c - v3(P(*o, 0))), Q @ p.R
            g.parts.append(c)
    for k in range(1, N):
        place(ground, (XF + k * PITCH, H), 0, f"g{k}")
    for k in range(N):
        place(top, (XR - k * PITCH, H + 2 * R), 180, f"t{k}")
    st = 180 / M_
    for k in range(M_):
        place(rear, on(XR, k * st), k * st, f"r{k}")
        place(front, on(XF, 180 + k * st), 180 + k * st, f"f{k}")
    # sprocket and idler look the same after every shoe, so they turn with the shoes
    rear.cyl(P(XR, CY, TH), "z", R - 1.5, 1.5, ROLLER, cap=paint("sprocket"), sides=20, name="sprocket")
    rear.radial(P(XR, CY, TH), "z", 2 * M_, lambda g: [g.box(P(XR - .55, CY + R - 1.7, TH - .7), P(XR + .55, CY + R - .3, TH + .7), TOOL, name="tooth")])
    rear.cyl(P(XR, CY, TH), "z", 2.5, 4.4, SUB, cap=M.DARKMETAL, sides=20, name="hub")
    rear.radial(P(XR, CY, TH), "z", 2 * M_, lambda g: [g.box(P(XR - .22, CY + 1.55, TH - 2.4), P(XR + .22, CY + 1.99, TH + 2.4), M.STEEL, name="bolt")])
    front.cyl(P(XF, CY, TH), "z", R - 1.05, 1.5, ROLLER, cap=paint("idler"), sides=20, name="idler")
    front.cyl(P(XF, CY, TH), "z", 1.7, 3.8, SUB, cap=M.DARKMETAL, sides=20, name="hub")
    # frame between the runs, rollers
    bx(side, XF + 3.4, XR - 3.6, 4.2, 8.4, TH - 2.5, TH + 2.5, BODY, name="trackframe")
    bx(side, XF + .2, XF + 5.5, CY - .8, CY + .8, TH - 2.9, TH + 2.9, SUB, name="yoke")
    bx(side, XF + 7.5, XR - 8.0, 5.2, 7.4, TH + 2.45, TH + 2.75, SUB, name="framecover")
    for k in range(7):
        x = XF + 5.2 + k * (XR - XF - 10.4) / 6
        side.cyl(P(x, H + 2.35, TH), "z", 1.4, 4.0, ROLLER, cap=M.DARKMETAL, sides=8, name="roller")
        side.cyl(P(x, H + 2.35, TH), "z", .5, 4.6, M.STEEL, sides=4, name="axle")
    for x in (0.0, 16.0):
        side.cyl(P(x, H + 2 * R - 2.0, TH), "z", 1.0, 4.0, ROLLER, cap=M.DARKMETAL, sides=8, name="carrier")
        bx(side, x - .6, x + .6, 8.3, H + 2 * R - 1.6, TH - 2.6, TH - 2.1, SUB, name="carrierpost")
    names = lambda n: n[:-1] + "R" if n.endswith("L") else n + "R"
    body.mirror(side, names)
    for s in ("L", "R"):
        move = {"ShoesGround" + s: dict(off=(PITCH, 0, 0)), "ShoesTop" + s: dict(off=(PITCH, 0, 0)), "ShoesRear" + s: dict(rot=(0, 0, st)), "ShoesFront" + s: dict(rot=(0, 0, st))}
        v.anim("track" + s.lower(), 11, {0: {n: {k: (0, 0, 0) for k in t} for n, t in move.items()}, 10: move})


# ---------------------------------------------------------------- hull, hood

def hull(b):
    bx(b, -17.0, 34.5, 5.5, 14.2, -10.4, 10.4, SUB, name="hull")
    bx(b, -18.0, 35.0, 4.6, 5.6, -8.5, 8.5, M.BLACKMETAL, name="bellypan")
    bx(b, -18.6, -16.6, 6.0, 14.0, -8.6, 8.6, BODY, name="noseplate")
    bx(b, -19.3, -18.4, 8.0, 11.0, -2.2, 2.2, SUB, name="towhook")
    # fenders over the tracks, with the steps up to the cab
    top = H + 2 * R + 1.6
    bx(b, 1.5, 35.0, top + .5, top + 1.3, 10.0, 19.3, GRIP, sym=True, name="fender", face_mats={f: BODY for f in ("north", "south", "east", "west", "down")})
    bx(b, 1.5, 35.0, top - .4, top + .6, 18.7, 19.4, BODY, sym=True, name="fenderlip")
    b.beam(P(1.7, top + .8, 14.7), P(-2.2, top - 1.0 + .4, 14.7), 9.2, .8, BODY, sym=True, name="fenderfront")
    for x in (6.0, 28.0):
        bx(b, x, x + 2.0, 8.6, top + .6, 10.3, 11.6, SUB, sym=True, name="fenderpost")
    # trunnions of the push arms
    b.cyl(P(16.0, 6.4, 19.0), "z", 1.7, 3.4, SUB, cap=M.STEEL, sides=12, sym=True, name="trunnion")


def hood(b, on_):
    """Engine bay: side doors with louvres and the name, chamfered shoulders, grille and lamps in front."""
    x0, x1, w = -17.8, 4.6, 8.4
    y0, s0, t0, s1, t1 = 14.0, 25.4, 27.6, 26.6, 28.8                 # shoulder and top, front and rear
    V = [P(x, y, s * h) for x, (ys, yt) in ((x0, (s0, t0)), (x1, (s1, t1))) for s in (1, -1) for y, h in ((y0, w), (ys, w), (yt, w - 2.4))]
    F, Fr, B_, Br = (0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)
    K.skin(b, V, [(F[0], F[1], B_[1], B_[0])], SIDE, out=(0, 0, 1), back=DARK, name="hoodside", rimmat=BODY)
    K.skin(b, V, [(Fr[0], Fr[1], Br[1], Br[0])], SIDE, out=(0, 0, -1), back=DARK, name="hoodsider", rimmat=BODY)
    K.skin(b, V, [(F[1], F[2], B_[2], B_[1])], BODY, out=(0, 1, 1), back=DARK, name="shoulder")
    K.skin(b, V, [(Fr[1], Fr[2], Br[2], Br[1])], BODY, out=(0, 1, -1), back=DARK, name="shoulderr")
    K.skin(b, V, [(F[2], Fr[2], Br[2], B_[2])], BODY, out=(0, 1, 0), back=DARK, name="hoodtop")
    bx(b, x0 + .6, x1, y0, s0 - .4, -w + .6, w - .6, DARK, name="enginecore")
    # radiator: a deep frame round a mesh, bars across it
    bx(b, x0 - .1, x0 + .5, 14.6, 25.6, -6.6, 6.6, MESH, name="grille")
    bx(b, x0 - 1.4, x0 + .6, 13.6, t0 + .1, 6.3, w + .15, BODY, sym=True, name="grilleside")
    bx(b, x0 - 1.4, x0 + .6, 25.2, t0 + .25, -6.5, 6.5, BODY, name="grilletop")
    bx(b, x0 - 1.4, x0 + .6, 13.6, 15.2, -6.5, 6.5, BODY, name="grillelow")
    for h in (-3.2, 0, 3.2):
        bx(b, x0 - .9, x0 - .2, 15.1, 25.3, h - .3, h + .3, SUB, name="grillebar")
    bx(b, x0 - 1.5, x0 - 1.25, 25.7, 27.0, -3.4, 3.4, M.WHITE.but(name="badge", color=(24, 25, 29), asym=True, dirt=.2, density=7, pattern=over(None, (
        M.stamp(M.text_mask("FALX"), (0, 26.95, 8 - 15 * .22 / 2 * 1.0), (0, 0, 1), (0, -1, 0), .22), (232, 232, 226)))), name="badge")
    for s in (-1, 1):
        C.lamp(b, on_, P(x0 - 1.45, 23.6, s * 7.4), 1.5, 2.6, depth=.7)
    # stack with a flap, air cleaner
    b.tube(P(-7.5, 27.4, -4.4), P(-7.5, 31.0, -4.4), 1.55, M.EXHAUST, sides=12, name="silencer")
    b.tube(P(-7.5, 30.6, -4.4), P(-7.5, 39.0, -4.4), .85, M.DARKMETAL, sides=8, cap=BORE, name="stack")
    b.beam(P(-7.0, 39.1, -4.4), P(-5.9, 40.3, -4.4), 1.7, .22, M.DARKMETAL, name="flap")
    b.tube(P(-1.4, 28.0, 4.6), P(-1.4, 32.0, 4.6), .75, BLK, sides=8, name="intake")
    b.cyl(P(-1.4, 33.0, 4.6), "y", 1.7, 2.2, BLK, sides=12, name="precleaner")
    b.cyl(P(-1.4, 34.3, 4.6), "y", 1.3, .5, M.DARKMETAL, sides=12, name="precleanercap")
    b.cyl(P(-13.8, 28.3, 0), "y", 1.0, .7, M.DARKMETAL, sides=8, name="radiatorcap")
    b.path([P(3.2, 29.4, 7.4), P(3.2, 31.4, 7.4), P(-3.0, 31.0, 7.4), P(-3.0, 28.0, 7.2)], .5, ROPS, round_=True, sym=False, name="handrail")


# ---------------------------------------------------------------- cab

CX0, CX1, CW, CT = 4.8, 27.0, 10.2, 41.2             # front, rear, half width, underside of the roof


def cab(b, on_, brake):
    f = 15.6
    bx(b, CX0, CX1, 14.0, f, -CW, CW, GRIP, name="floor")
    # lower walls: front low so that the blade can be seen, sides are doors with a tall window
    bx(b, CX0, CX0 + .7, f, 27.4, -CW, CW, BODY, name="frontwall", face_mats={"east": DARK})
    bx(b, CX1 - .7, CX1, f, 27.0, -CW, CW, BODY, name="rearwall", face_mats={"west": DARK})
    door = paint("door", density=5)
    bx(b, CX0 + .6, CX1 - .6, f, 22.6, CW - .7, CW, door, sym=True, name="door", face_mats={"north": DARK})
    bx(b, 6.2, 25.2, 17.2, 18.2, CW - .05, CW + .15, SUB, sym=True, name="doorrib")
    bx(b, 22.6, 24.6, 20.4, 21.0, CW, CW + .45, M.DARKMETAL, sym=True, name="handle")
    for y in (18.6, 33.0):
        bx(b, CX0 + .4, CX0 + 1.7, y - .5, y + .5, CW - .1, CW + .4, M.DARKMETAL, sym=True, name="hinge")
    # roll-over frame
    for x in (CX0 + .75, CX1 - .75):
        bx(b, x - .75, x + .75, 22.4 if x > 10 else 27.0, CT, CW - 1.3, CW + .1, ROPS, sym=True, name="post")
        bx(b, x - .75, x + .75, 15.6, 27.2, CW - 1.2, CW + .05, ROPS, sym=True, name="post")
        bx(b, x - .7, x + .7, CT - 1.0, CT + .1, -CW + 1.2, CW - 1.2, ROPS, name="header")
    bx(b, CX0 + 1.4, CX1 - 1.4, CT - .9, CT + .1, CW - 1.2, CW + .05, ROPS, sym=True, name="siderail")
    bx(b, CX0 + 1.4, CX1 - 1.4, 22.4, 23.0, CW - .8, CW + .1, BLK, sym=True, name="sill")
    bx(b, CX0 - .1, CX0 + .8, 27.2, 27.8, -CW + 1.2, CW - 1.2, BLK, name="sill")
    bx(b, CX1 - .8, CX1 + .1, 26.8, 27.4, -CW + 1.2, CW - 1.2, BLK, name="sill")
    # glass
    bx(b, CX0 + .3, CX0 + .42, 27.7, CT - .9, -CW + 1.3, CW - 1.3, PANE, name="windscreen", density=5)
    bx(b, CX1 - .42, CX1 - .3, 27.3, CT - .9, -CW + 1.3, CW - 1.3, PANE, name="rearwindow", density=5)
    bx(b, CX0 + 1.5, CX1 - 1.5, 22.9, CT - .8, CW - .5, CW - .38, PANE, sym=True, name="sidewindow", density=5)
    b.beam(P(CX0 + .15, 28.2, 1.0), P(CX0 + .15, 36.4, 4.6), .25, .25, BLK, name="wiperarm")
    b.beam(P(CX0 + .1, 31.2, 1.5), P(CX0 + .1, 38.6, 4.8), .22, .4, BLK, name="wiper")
    # roof with a lip, lamps front and rear, beacon, air conditioner
    roof = paint("roof", density=5)
    bx(b, CX0 - 1.8, CX1 + 1.4, CT + .1, CT + 1.3, -CW - .6, CW + .6, roof, name="roof", face_mats={"down": M.PLASTIC_GREY.but(name="roofliner")})
    bx(b, CX0 - 1.0, CX1 + .6, CT + 1.2, CT + 1.9, -CW + .2, CW - .2, roof, name="roof")
    bx(b, 14.0, 23.0, CT + 1.8, CT + 3.0, -4.6, 4.6, BLK, name="aircon", face_mats={"up": M.PLASTIC_BLACK.but(name="airconfan", pattern=M.fins(1.0, .45, 0))})
    for h in (-7.6, 7.6):
        C.lamp(b, on_, P(CX0 - 2.0, CT - .55, h), 2.8, 1.5, depth=.9)
        bx(b, CX0 - 1.6, CX0 - .9, CT - .4, CT + .3, h - .6, h + .6, M.DARKMETAL, name="lampbracket")
        C.lamp(b, brake, P(CX1 + 1.5, CT + .7, h), 1.8, .8, depth=.5, face="east", lens=M.TAIL, lens_on=M.BRAKE_ON)
        C.lamp(b, None, P(CX1 + 1.6, CT - .65, h * .6), 2.6, 1.4, depth=.9, face="east")
        bx(b, CX1 + .6, CX1 + 1.2, CT - .5, CT + .3, h * .6 - .6, h * .6 + .6, M.DARKMETAL, name="lampbracket")
    b.cyl(P(9.0, CT + 2.05, -7.4), "y", 1.2, .5, M.BLACKMETAL, sides=12, name="beaconbase")
    b.cyl(P(9.0, CT + 3.0, -7.4), "y", .95, 1.5, BEACON, sides=12, name="beacon")
    # mirrors
    b.beam(P(CX0 + .4, 36.0, CW), P(CX0 - 1.2, 36.2, CW + 2.2), .35, .35, BLK, sym=True, name="mirrorarm")
    bx(b, CX0 - 1.6, CX0 - .9, 33.4, 38.0, CW + 1.2, CW + 3.2, BLK, sym=True, name="mirror")
    bx(b, CX0 - 1.0, CX0 - .82, 33.7, 37.7, CW + 1.4, CW + 3.0, M.MIRROR, sym=True, name="mirrorglass")
    # grab rails and the step
    b.path([P(CX1 - .6, 20.0, CW + .2), P(CX1 - .6, 20.0, CW + 1.1), P(CX1 - .6, 32.0, CW + 1.1), P(CX1 - .6, 32.0, CW + .2)], .45, ROPS, round_=True, sym=True, name="grabrail")


SEAT_Y = 22.3


def cockpit(b):
    """Sprung seat on a pedestal, arm consoles with the two levers where the hands of the pose `sitidle2` rest."""
    y = SEAT_Y
    seat = M.SEAT.but(name="seat", pattern=M.stitched(.8, .5, (120, 116, 108)))
    sid = M.SEAT.but(name="seatside", pattern=None)
    fl = {f: sid for f in ("north", "south", "east", "west", "down")}
    bx(b, 13.0, 19.6, 15.6, y - 2.4, -3.4, 3.4, DARK, name="pedestal")
    b.beam(P(20.0, y - 1.2, 0), P(11.6, y - .9, 0), 9.4, 2.0, seat, name="cushion", face_mats=fl)
    b.beam(P(20.2, y - .6, 0), P(21.2, y + 11.0, 0), 9.0, 1.7, seat, up=(-1, 0, 0), name="back", face_mats=fl)
    bx(b, 20.7, 21.9, y + 11.4, y + 15.0, -2.6, 2.6, seat, name="headrest", face_mats=fl)
    for s in (-1, 1):
        bx(b, 9.6, 19.0, 15.6, y + 1.4, s * 7.2 - 1.4, s * 7.2 + 1.4, DARK, name="console")
        bx(b, 12.6, 19.2, y + 1.6, y + 2.6, s * 6.6 - 1.2, s * 6.6 + 1.2, sid, name="armrest")
    bx(b, 5.5, 8.2, 15.6, y + 3.6, -5.2, 5.2, DARK, name="dash")
    dash = M.Mat("dozerdash", (22, 25, 30), grain=.02, edge=.1, dirt=0, glow=70, density=8, pattern=over(None, (
        lambda c: (np.abs(np.hypot((c.P[:, 2] - 8 + 6) % 3 - 1.5, c.st.min(1) - .95) - .72) < .16), (214, 220, 224)), (
        lambda c: (np.abs((c.P[:, 2] - 8 + 6) % 3 - 1.5) < .12) & (c.st.min(1) > .9) & (c.st.min(1) < 1.5), (236, 92, 40))))
    b.beam(P(8.35, y + 1.7, 0), P(7.5, y + 3.5, 0), 9.6, .3, dash, up=(1, 0, 0), name="gauges")
    for s in (-1, 1):
        b.beam(P(8.7, y + .4, s * 3.7), P(7.8, y + 2.9, s * 3.7), .45, .45, M.STEEL, name="lever")
        bx(b, 7.2, 8.4, y + 2.6, y + 4.6, s * 3.7 - .6, s * 3.7 + .6, BLK, name="knob")
        bx(b, 5.6, 8.9, y - .4, y + .7, s * 3.7 - .8, s * 3.7 + .8, DARK, name="leverboot")


def stern(b):
    """Fuel tank behind the cab, carrier of the ripper."""
    tank = paint("tank", density=5)
    bx(b, 27.2, 35.2, 14.0, 25.4, -9.4, 9.4, tank, name="tank")
    bx(b, 27.6, 34.6, 25.3, 26.3, -8.6, 8.6, tank, name="tanktop")
    b.cyl(P(31.0, 26.7, 5.8), "y", 1.3, .9, M.DARKMETAL, sides=12, name="fuelcap")
    for h in (-5.0, 5.0):
        bx(b, 27.4, 35.35, 14.4, 25.6, h - .5, h + .5, SUB, name="tankstrap")
    bx(b, 35.15, 35.35, 16.0, 18.0, -4.0, 4.0, HAZARD, name="hazardplate")
    bx(b, 34.0, 36.6, 5.4, 14.0, -8.6, 8.6, SUB, name="ripperplate")
    for h in (6.0, ):
        for y in (7.2, 12.2):
            bx(b, 36.0, 38.0, y - 1.0, y + 1.0, h - 1.1, h + 1.1, BODY, sym=True, name="lug")


# ---------------------------------------------------------------- blade

def blade(v, body):
    g = body.group("Blade", P(FACE, 0, 0))
    # curved plate in three facets across: the ends stand forward
    prof = [(0.0, 0.0), (1.5, 4.0), (2.6, 9.0), (2.7, 14.0), (1.7, 19.0), (0.0, BH)]     # back from the face, up
    cols = [-BW, -WF, WF, BW]
    V = [P(FACE + d - max(0, abs(h) - WF) * WING, y, h) for d, y in prof for h in cols]
    K.skin(g, V, K.grid(len(prof), len(cols)), BLADEF, out=(-1, 0, 0), th=.8, back=BLADEB, along=(0, 0, 1), name="mould", rimmat=BLADEB, crease=40, flat=False)
    # cutting edge with its bolts, corner bits, spill plate
    for a, b in ((-WF, WF), (WF, BW), (-BW, -WF)):
        p = [P(FACE - max(0, abs(h) - WF) * WING, 0, h) for h in (a, b)]
        lean = np.array([.7, 1.9, 0])
        g.beam(p[0] + lean + [-.35, 0, 0], p[1] + lean + [-.35, 0, 0], 3.8, .7, TOOL, up=(-1, .37, 0), name="edge")
        n = max(2, int(abs(b - a) / 4.3))
        for k in range(n):
            q = p[0] + (p[1] - p[0]) * (k + .5) / n + [.45, 2.6, 0]
            g.box(q - .38, q + .38, M.DARKMETAL, name="edgebolt")
    for s in (-1, 1):
        q = P(FACE - (BW - WF) * WING, 0, s * BW)
        g.box(q + [-.6, 0, -.7], q + [3.2, 5.4, .7], TOOL, name="cornerbit")
        g.box(q + [.4, 5.4, -.5], q + [3.4, BH - .4, .5], BLADEB, name="endplate")
    # the back: two box beams, ribs, brackets of the arms and the rams
    bx(g, FACE + 3.2, FACE + 6.2, 2.2, 6.4, -WF - .5, WF + .5, BLADEB, name="beamlow")
    bx(g, FACE + 2.6, FACE + 4.8, 16.6, 19.6, -WF, WF, BLADEB, name="beamhigh")
    for h in (4.0, 11.0, 18.0):
        bx(g, FACE + 2.8, FACE + 5.2, 6.2, 16.8, h - .5, h + .5, BLADEB, sym=True, name="rib")
    for s in (-1, 1):
        a, c = P(FACE + 3.6, 4.3, s * WF), P(FACE + 3.6 - (BW - WF - 1) * WING, 4.3, s * (BW - 1))
        g.beam(a, c, 2.6, 3.6, BLADEB, name="wingbeam")
        g.beam(a + [0, 13.6, 0], c + [0, 13.6, 0], 1.8, 2.6, BLADEB, name="wingbeam")
        bx(g, FACE + 5.0, FACE + 8.0, 2.6, 6.2, s * 20.4 - 1.7, s * 20.4 + 1.7, SUB, name="armbracket")
        bx(g, FACE + 5.0, FACE + 7.2, 7.0, 10.6, s * 5.6 - 1.2, s * 5.6 + 1.2, SUB, name="rambracket")
    bx(g, FACE + 5.0, FACE + 5.6, 6.0, 12.0, -7.0, 7.0, BLADEB, name="ramplate")

    arms = []
    for s, t in ((1, "L"), (-1, "R")):
        a, c = P(16.0, 6.4, s * 20.4), P(FACE + 7.2, 4.4, s * 20.4)
        arm = C.spring_group(body, "Arm" + t, c, a)
        arm.beam(a, c, 2.2, 3.4, BODY, name="pusharm", ext=.6)
        d = (c - a) / np.linalg.norm(c - a)
        arm.beam(a + d * 5, a + d * 30, 2.4, 1.2, SUB, name="armrib")
        arms.append((arm, a, c))
    rams = ram(body, "Lift", P(-14.6, 23.0, 10.2), P(FACE + 6.6, 8.8, 5.6), 1.25, .62)
    b = body
    bx(b, -16.6, -12.8, 21.4, 24.6, 8.2, 9.0, SUB, sym=True, name="rammount")
    b.cyl(P(-14.6, 23.0, 9.8), "z", 1.5, 1.8, M.DARKMETAL, sides=8, sym=True, name="rampivot")

    lo, hi, n = BLADE
    keys = {}
    for k in range(n + 1):
        dy = lo + (hi - lo) * k / n
        off = (0, dy, 0)
        keys[2 * k] = {"Blade": dict(off=off), **{q.name: C.shock_pose(q, c, a, c + off, a) for q, a, c in arms}, **rams(off)}
    v.anim("blade", 2 * n + 1, keys)


def ripper(v, body):
    g = body.group("Ripper", P(44, 11, 0))
    bx(g, 43.4, 47.0, 9.4, 13.2, -11.5, 11.5, BODY, name="ripperbeam")
    for h in (-8.6, 0.0, 8.6):
        bx(g, 44.6, 47.8, 9.0, 18.4, h - .7, h + .7, TOOL, name="shank")
        g.beam(P(46.4, 9.6, h), P(45.4, 4.6, h), 1.3, 2.8, TOOL, up=(1, 0, 0), name="shank")
        g.beam(P(45.6, 5.0, h), P(43.0, 1.6, h), 1.7, 1.5, M.DARKMETAL, up=(1, 0, 0), name="tooth")
        bx(g, 43.0, 48.2, 13.0, 14.0, h - 1.4, h + 1.4, SUB, name="shankpocket")
    for s in (-1, 1):
        bx(g, 42.0, 43.6, 10.0, 12.8, s * 6.0 - 1.1, s * 6.0 + 1.1, BODY, name="lug")
    links = []
    for s, t in ((1, "L"), (-1, "R")):
        for tag, y0, y1, w in (("Low", 7.2, 10.4, 1.5), ("Top", 12.2, 12.4, 1.0)):
            a, c = P(37.0, y0, s * 6.0), P(42.8, y1, s * 6.0)
            q = C.spring_group(body, "Ripper" + tag + t, c, a)
            q.beam(a, c, w, w, BODY if tag == "Low" else M.CHROME, name="ripperlink", ext=.5)
            links.append((q, a, c))
    keys = {}
    for k in range(6):
        off = (0, -RDOWN * k / 5, 0)
        keys[2 * k] = {"Ripper": dict(off=off), **{q.name: C.shock_pose(q, c, a, c + off, a) for q, a, c in links}}
    v.anim("ripper", 11, keys)


# ---------------------------------------------------------------- the vehicle

def build():
    v = Vehicle("bulldozer")
    b = v.group("Body", (8, 0, 8))
    on_, brake = b.group("LightsOn", P(-5, 32, 0)), b.group("BrakeOn", P(28, 41, 0))
    hull(b)
    hood(b, on_)
    cab(b, on_, brake)
    cockpit(b)
    stern(b)
    track(v, b)
    blade(v, b)
    ripper(v, b)
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(width=1024, density=4.0, dirt=.75, dirt_height=16.0, isolate=("Blade",))
