"""Tool trailer: a landscaper's open trailer for the tools of Modern Power Tools (and the game's own), for any tow ball.

Points are P(x, y, h) as in _trailer.py. Axle x = 8, coupler at x = -30.4 (trailer.length 2.4), wheels 11.6 px out.
RACK lists the places of the tools; rack() turns it into the json the entity needs (tools/rack_preview.py draws it loaded).
Extra joints: `hatch` (21 frames: the upper drawer of the front box slides out), `ramp` (21 frames: 0 up, 20 down on the ground)."""
import math

import numpy as np

from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle, euler

from ._trailer import (AMBER, BLK, CAGE, DARK, LEVER, P, SUB, TREADPLATE, ZINC, axle, coupler, finish, jockey, lamps, mudflap, painted, plate, reflector)

PX = 8 - 16 * 2.4                       # coupler
AX, WY, WH, WR, WW = 8.0, 5.2, 11.6, 5.2, 3.8
X0, X1 = -12.6, 27.0                    # bed, outside
HB = 9.2                                # bed, half width
FL = 8.2                                # floor
RAIL = 14.2                             # side rail
HX, HT = -12.2, 29.2                    # headboard, its top bar
PZ = 8.7                                # rack posts: distance from the centre ...
POSTS = (-0.5, 9.2)                     # ... and where they stand
SZ = 7.0                                # shafts lie this far from the centre
LOW, HIGH = 21.4, 30.6                  # heights of the lower and the upper shafts
FT = 13.2                               # fender top
GRIP = (.6, .72)                        # the forks hold a shaft of this radius between prongs this far from its middle


# ---------------------------------------------------------------- the places of the tools

def _R(x, y):
    """Rotation that turns the item's x axis onto world direction x and its y axis onto y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.stack([x, y, np.cross(x, y)], 1)


F, U, L, B_, D_, R_ = (-1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (0, -1, 0), (0, 0, -1)       # front, up, left, back, down, right
KEEP, TURNED = _R(B_, U), _R(F, U)      # as modelled (nose to the front), nose to the back


# ---------------------------------------------------------------- materials and graphics

FRAME = painted("frame", wear=.14)
PLAIN = painted("panel", wear=.08)
RACKM = M.BLACKMETAL.but(name="rack", color=(44, 45, 50), wear=.08)
PAD = M.RUBBER.but(name="pad", color=(30, 30, 33), dirt=.4)
SPLIT = M.ALU.but(name="boxalu", color=(176, 179, 184), grain=.03, dirt=.6)
TREAD = TREADPLATE.but(density=7)


def _diamonds(i, j, a=1.7, b=1.05, w=.17):
    """Expanded metal: a net of flat diamonds in the plane of the world axes i, j."""
    def f(c):
        u, v = c.P[:, i] / a, c.P[:, j] / b
        p, q = (u + v) % 1, (u - v) % 1
        return (np.minimum(p, 1 - p) < w) | (np.minimum(q, 1 - q) < w)
    return f


def mesh(i, j, **kw):
    return M.Mat("mesh", (86, 89, 96), grain=.06, edge=0, dirt=.8, alpha=_diamonds(i, j, **kw), density=6)


def sheet(b, lo, hi, mat, name="mesh", sym=False, skip=("up", "down", "east", "west")):
    """Thin cut-out sheet: nothing behind it is hidden or shaded."""
    p = b.box(lo, hi, mat, name=name, skip=skip)[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    if sym:
        b.parts.append(p.mirrored(p.name + "M"))
    return p


def _word(c, text, y, z, px, d):
    m = M.text_mask(text)
    return M.stamp(m, (0, y + 2.5 * px, 8 + z + d * m.shape[1] * px / 2), (0, 0, -d), (0, -1, 0), px)(c)


def side_gfx(c):
    """Rear side panel: name on dark, slanted stripes in front of it."""
    g = np.zeros(len(c.P), int)
    if abs(c.n[2]) > .5:
        s = c.P[:, 0] - .5 * (c.P[:, 1] - 11.2)
        g[(s > 16.0) & (s < 16.9)] = 2
        g[(s > 17.2) & (s < 17.6)] = 3
        g[M.lettering("FALX", (22.0, 11.3), .48)(c)] = 5
    return g


def box_gfx(c):
    g = np.zeros(len(c.P), int)
    if abs(c.n[2]) > .5:
        g[M.lettering("42", (-14.65, 12.0), .42)(c)] = 5
    return g


def drawer_gfx(c):
    g = np.zeros(len(c.P), int)
    if c.n[0] < -.8:
        s = np.abs(c.P[:, 2] - 8) - .5 * (c.P[:, 1] - 12)
        g[(s > 3.6) & (s < 4.2)] = 2
    return g


def crest_gfx(c):
    g = np.zeros(len(c.P), int)
    if abs(c.n[0]) > .8:
        d = np.sign(c.n[0])
        s = np.abs(c.P[:, 2] - 8) + .5 * (c.P[:, 1] - 31)
        g[(s > 4.5) & (s < 5.0)] = 2
        g[_word(c, "FALX", 30.95, 0, .44, d)] = 5
    return g


def ramp_gfx(c):
    g = np.zeros(len(c.P), int)
    if abs(c.n[0]) > .8:
        t = ((c.P[:, 2] - 8) - (c.P[:, 1])) / 1.7
        g = np.where(np.abs(c.P[:, 2] - 8) > 5.0, np.where(t % 1 < .5, 5, 0), 0)
    return g


SIDE = painted("sidepanel", wear=.05, density=6, asym=True, graphics=side_gfx)
BOXSIDE = painted("boxside", wear=.05, density=6, asym=True, graphics=box_gfx)
DRAWER = painted("drawer", wear=.06, density=6, graphics=drawer_gfx)
CREST = painted("crest", wear=.05, density=7, graphics=crest_gfx)
RAMPTOP = painted("ramptop", wear=.08, density=5, graphics=ramp_gfx)


# ---------------------------------------------------------------- shadow board: shapes of the small tools and their outlines, 4 texels per px

SHADOW = (
    "007ff0ffe00000fff 00fffbfff80001fff 01fffbfff83c03fff 01ffffffffff07fff 01ffffffffff87fff c7ffffffffff87fff ffffffffffff87fff ffffffffffff87fff "
    "ffffffffffff87fff ffffffffffff87fff ffffffffffff9ffff fffffe7f8fff9ffff 03fffc7f8fff9ffff 03fffc3f870f1ffff 00fff83f80000fff0 00fff07f80000fff0 "
    "00fff0ffe0000fff0 00fff0ffeffe0fff0 00fff0ffefff8fff0 00fff0ffefff8fff0 00fff0ffefff9fff8 00fff0ffefff9fff8 00ffe0ffefff9fff8 007fe0ffefff9fff8 "
    "007fe0ffefff87fe0 003fe0ffefff87fe0 003fe07fc00007fe0 003fe000380007fe0 003fe000fe0007fe0 007fe0efff8007ff0 007ff1fffffc0fff0 01fffbfffffe0fff0 "
    "01fffbffffff8fff0 01fffbffffff83fe0 07ffffffffff83fe0 07ffffffffff83fe0 07ffffffffff83fe0 01fffdffffff83fe0 007ff1ffffff83fe0 007ff1ffffff80f80 "
    "007ff1ffffff80f80 07ffffffffff80f80 07ffffffffff80f80 07ffffffffff80f80 007ff7ffffff80f80 000007ffffff80f80 0000003fff8780f80 0000000fff8780f80 "
    "00000007ff0000f80 00000000fc0000f80 00000000000000f80 00000000000000f80 "
).split()
SHADOW_LINE = (
    "006070c0600000ffc 00c01b80380001980 01800a00083c03000 01000e000fe706000 01000600080184000 c7000600080084000 7c000200080084000 00000300180084000 "
    "00000300180084000 00000300180084000 000003e0f8009c000 fe000640880090000 020004608df990000 03800c20870f1801f 00801820800008010 00801060800008010 "
    "008010c0e00008010 008010802ffe08010 00801080280388010 00801080280088010 00801080280098018 00803080280090008 00c02080280090008 0040208028009c038 "
    "00602080280084020 002020c06fff84020 0020207fc00004020 00202000380004020 00202000ee0004020 006020ef838004030 004031b800fc0c010 01c01b10000608010 "
    "01000a0000038e070 01801a00000082020 07c01e00000082020 04000300000083060 07000700000083060 01c01d00000082020 004011000000838e0 00401100000080880 "
    "00401100000080880 07c01f00000080880 04000700000080880 07c01c00000080880 007ff400000080880 000007e000fc80880 00000038008480880 0000000c018780880 "
    "00000007870000880 00000000fc0000880 00000000000000880 00000000000000f80 "
).split()
SHADOW_AT = (29.0, -8.5)


def _bits(rows):
    return np.array([[int(b) for b in bin(int(r, 16))[2:].zfill(len(r) * 4)] for r in rows], int)


SHADOW_MAP = _bits(SHADOW) + _bits(SHADOW_LINE)          # 1 inside a tool's shape, 2 on its outline


def _board(c):
    """Perforated sheet, the outline of every tool painted on it."""
    y, z = c.P[:, 1], c.P[:, 2] - 8
    hole = np.hypot((y % 1.0) - .5, (z % 1.0) - .5) < .22
    o = np.full((len(y), 3), np.nan)
    if c.n[0] < 0:
        i, j = np.floor((SHADOW_AT[0] - y) * 4).astype(int), np.floor((z - SHADOW_AT[1]) * 4).astype(int)
        ok = (i >= 0) & (i < SHADOW_MAP.shape[0]) & (j >= 0) & (j < SHADOW_MAP.shape[1])
        k = np.zeros(len(y), int)
        k[ok] = SHADOW_MAP[i[ok], j[ok]]
        o[k == 1], o[k == 2] = (112, 116, 124), (222, 222, 214)
        hole &= k == 0
    return np.where(hole, .45, 1.0), o


BOARD = M.Mat("board", (70, 73, 80), pattern=_board, grain=.03, mottle=.04, edge=.1, dirt=.3, density=5)


# ---------------------------------------------------------------- chassis and bed

def bed(b):
    b.box(P(X0 + .4, FL - .35, -HB + .5), P(X1 - .3, FL, HB - .5), TREAD, face_mats={"down": DARK, "east": ZINC, "west": ZINC}, name="floor")
    for x in (-9.0, -3.4, 13.4, 18.8, 24.2):
        b.box(P(x - .55, 6.9, -HB + .6), P(x + .55, FL - .3, HB - .6), SUB, name="cross")
    b.box(P(X0 - .4, 6.2, 5.6), P(X1 - .2, 7.7, 6.8), SUB, sym=True, name="rail")
    b.box(P(1.7, 5.3, -7.4), P(3.1, 6.7, 7.4), ZINC, name="axletube")
    b.box(P(1.2, 5.0, 5.4), P(3.6, 6.9, 7.0), SUB, sym=True, name="axleplate")
    # sill, uprights, rail: a frame of square tube
    b.box(P(X0, 7.2, HB - .95), P(X1, 8.7, HB), FRAME, sym=True, name="sill")
    b.box(P(X0, 7.2, -HB + .9), P(X0 + .9, 8.7, HB - .9), FRAME, name="sillfront")
    for x in (3.9, 15.0, X1 - .45):
        b.box(P(x - .4, 8.6, PZ - .4), P(x + .4, RAIL - .3, PZ + .4), FRAME, sym=True, name="upright")
    b.tube(P(X0 + .4, RAIL, PZ), P(X1, RAIL, PZ), .5, CAGE, sides=8, sym=True, name="siderail")
    b.box(P(X1 - .05, RAIL - .55, PZ - .55), P(X1 + .15, RAIL + .55, PZ + .55), BLK, sym=True, name="railcap")
    # expanded metal in the front bays, sheet with the name behind the wheel
    sheet(b, P(X0 + .8, 8.6, PZ - .08), P(15.0, RAIL - .4, PZ + .08), mesh(0, 1), sym=True)
    b.box(P(15.3, 8.6, PZ - .18), P(X1 - .8, RAIL - .4, PZ + .2), SIDE, face_mats={"north": PLAIN}, sym=True, name="name")
    for x in (15.65, X1 - 1.15):
        for y in (9.0, 13.4):
            b.box(P(x - .13, y - .13, PZ + .18), P(x + .13, y + .13, PZ + .3), M.STEEL, sym=True, name="rivet")
    # lashing eyes on the sill, rings in the floor
    for x in (-3.0, 17.0, 24.6):
        b.box(P(x - .5, 7.6, HB - .02), P(x + .5, 7.9, HB + .5), ZINC, sym=True, name="eye")
        for e in (-.36, .36):
            b.box(P(x + e - .14, 7.6, HB + .3), P(x + e + .14, 8.4, HB + .55), ZINC, sym=True, name="eye")
    # wheel channels of the mower with their chocks
    for h0, h1 in ((3.35, 3.6), (5.55, 5.8)):
        b.box(P(9.4, FL - .02, h0), P(26.2, FL + .4, h1), ZINC, sym=True, name="channel")
    for x, s in ((21.1, 1), (24.9, -1), (14.4, 1), (18.2, -1)):
        b.box(P(x - .3, FL - .1, 3.6), P(x + .3, FL + .55, 5.55), PAD, rot_=(0, 0, 0), sym=True, name="chock")


def headboard(b, on):
    """Frame behind the front box with the shadow board on its front."""
    b.tube(P(HX, FL - .4, PZ), P(HX, HT + .2, PZ), .5, CAGE, sides=8, sym=True, name="corner")
    b.tube(P(HX, HT, -PZ), P(HX, HT, PZ), .46, CAGE, sides=8, name="top")
    b.box(P(HX - .4, 15.6, -PZ), P(HX + .4, 16.3, PZ), FRAME, name="mid")
    for s in (-1, 1):
        b.box(P(HX - .62, HT - .62, s * PZ - .62), P(HX + .62, HT + .62, s * PZ + .62), BLK, name="cap")
        b.box(P(HX - .75, 27.4, s * PZ - .3), P(HX - .45, 28.5, s * PZ + .3), BLK, name="markerbox")
        b.box(P(HX - .9, 27.6, s * PZ - .2), P(HX - .7, 28.3, s * PZ + .2), M.INDICATOR, name="marker", density=8)
        on.box(P(HX - .97, 27.55, s * PZ - .24), P(HX - .75, 28.35, s * PZ + .24), M.INDICATOR.but(name="markeron", color=(255, 176, 60), glow=200, ao=0), name="markeron", density=8)
    b.box(P(HX - .14, 16.2, -PZ + .4), P(HX + .14, HT - .3, PZ - .4), BOARD, name="board")
    # crest
    b.box(P(HX - .2, HT + .2, -4.5), P(HX + .2, 32.6, 4.5), CREST, name="crest")
    for s in (-3.3, 3.3):
        b.box(P(HX - .3, HT + .3, s - .3), P(HX + .3, HT + .9, s + .3), RACKM, name="crestfoot")
    # shelves: circular saw below, flashlight and battery docks above
    for y, x, h0, h1 in ((17.0, -17.0, -2.85, 3.45), (22.45, -16.4, -2.85, 3.45)):
        b.box(P(x, y - .15, h0), P(HX - .1, y + .13, h1), SPLIT, name="shelf")
        b.box(P(x - .16, y - .15, h0), P(x + .05, y + .45, h1), RACKM, name="lip")
        for s in (h0 + .25, h1 - .25):
            b.beam(P(HX - .1, y - 1.5, s), P(x + 1.6, y - .2, s), .3, .3, RACKM, name="bracket")


def rackposts(b):
    top = HT + .02
    for x in POSTS:
        b.tube(P(x, 8.6, PZ), P(x, top, PZ), .48, CAGE, sides=8, sym=True, name="post")
        b.box(P(x - .7, RAIL - .65, PZ - .65), P(x + .7, RAIL + .65, PZ + .65), BLK, sym=True, name="joint")
        for y in (LOW, HIGH):
            r, g = GRIP
            b.box(P(x - .4, y - r - .62, SZ - g - .1), P(x + .4, y - r - .16, PZ), RACKM, sym=True, name="arm")
            b.box(P(x - .5, y - r - .75, PZ - .55), P(x + .5, y - r - .05, PZ + .55), RACKM, sym=True, name="collar")
            b.box(P(x - .46, y - r - .2, SZ - g), P(x + .46, y - r, SZ + g), PAD, sym=True, name="saddle")
            for s in (-1, 1):
                b.box(P(x - .4, y - r - .62, SZ + s * (g + .15) - .16), P(x + .4, y + .35, SZ + s * (g + .15) + .16), RACKM, sym=True, name="fork")
            b.box(P(x - .46, y + .3, SZ - g - .42), P(x + .46, y + .75, SZ - g + .06), LEVER, sym=True, name="tip")
    # tie bars along the top, from the headboard to the rear posts
    b.tube(P(HX + .4, HT, PZ), P(POSTS[1] + .3, HT, PZ), .46, CAGE, sides=8, sym=True, name="tie")
    b.box(P(POSTS[0] - .6, HT - .6, PZ - .6), P(POSTS[0] + .6, HT + .6, PZ + .6), BLK, sym=True, name="joint")
    b.box(P(POSTS[1] - .6, HT - .6, PZ - .6), P(POSTS[1] + .6, HT + .6, PZ + .6), BLK, sym=True, name="joint")


# ---------------------------------------------------------------- front box

def frontbox(b, hatch):
    x0, x1, xc, y0, y1, w, wf = -19.4, HX - .5, -16.4, 8.3, 15.2, 8.3, 5.3
    b.box(P(xc, y0, -w), P(x1, y1, w), BOXSIDE, face_mats={"east": PLAIN, "down": DARK, "west": PLAIN}, name="box")
    b.box(P(x0 + .25, y0, -wf), P(xc + .1, y1, wf), PLAIN.but(name="nose", dirt=.5), face_mats={"down": DARK, "west": M.BLACKMETAL.but(name="cave", color=(20, 20, 23), wear=0, edge=0)}, name="nose")
    a, e = P(x0 + .28, (y0 + y1) / 2, wf), P(xc, (y0 + y1) / 2, w - .02)
    n = np.array([-(w - wf), 0, xc - x0 - .28])
    n = n / np.linalg.norm(n) * np.array([1, 0, 1])
    b.beam(a - n * .16, e - n * .16, .32, y1 - y0, PLAIN.but(name="chamfer"), sym=True, name="chamfer")
    # lid of tread plate with a folded edge
    V = [P(x0 - .35, y1 + .42, -wf - .1), P(x0 - .35, y1 + .42, wf + .1), P(xc - .1, y1 + .42, w + .3), P(x1 + .1, y1 + .42, w + .3), P(x1 + .1, y1 + .42, -w - .3), P(xc - .1, y1 + .42, -w - .3)]
    K.poly(b, V, TREAD, out=(0, 1, 0), th=.4, ew=.3, rimmat=SPLIT, back=DARK, name="lid")
    b.box(P(x0 + .1, y0 - .3, -wf - .1), P(x1, y0 + .05, wf + .1), SPLIT, name="base")
    b.box(P(xc, y0 - .3, -w - .15), P(x1, y0 + .05, w + .15), SPLIT, name="base")
    for y in (y0, y1):      # edges of the wide part
        b.box(P(xc + .1, y - .08, w - .1), P(x1 - .1, y + .08, w + .08), SPLIT, sym=True, name="edge")
    # the two drawers; the upper one slides out with the storage dialog
    yl = ((y0 + .25, 12.1, b, "low"), (12.4, y1 - .12, hatch, "up"))
    for ya, yb, g, nm in yl:
        g.box(P(x0 - .12, ya, -wf + .25), P(x0 + .3, yb, wf - .25), DRAWER, name="drawer")
        ym = (ya + yb) / 2
        g.box(P(x0 - .32, ym - .5, -1.5), P(x0 - .08, ym + .5, 1.5), DARK, name="grip")
        g.box(P(x0 - .62, ym + .2, -1.5), P(x0 - .1, ym + .5, 1.5), M.CHROME, name="handle")
        for s in (-1, 1):
            g.box(P(x0 - .3, ym - .55, s * 3.55 - .4), P(x0 - .1, ym + .55, s * 3.55 + .4), SPLIT, name="latch")
            g.box(P(x0 - .42, ym - .35, s * 3.55 - .16), P(x0 - .28, ym + .25, s * 3.55 + .16), M.DARKMETAL, name="latchbar")
    # tray of the upper drawer: sockets, wrenches, a coil of line
    g, ya = hatch, 12.4
    g.box(P(x0 + .3, ya + .1, -wf + .4), P(x0 + 5.2, ya + .35, wf - .4), PAD, name="tray")
    g.box(P(x0 + .3, ya + .1, wf - .6), P(x0 + 5.2, ya + 1.9, wf - .4), SPLIT, sym=True, name="trayside")
    for k in range(4):
        g.cyl(P(x0 + 1.1, ya + .7, -3.9 + k * .95), "y", .24 + .05 * k, .75, M.CHROME, sides=8, name="socket")
        g.box(P(x0 + 1.9 + .55 * k, ya + .35, -4.2), P(x0 + 2.2 + .55 * k, ya + .6, -1.2 + .2 * k), M.STEEL, name="spanner")
    g.ring(P(x0 + 2.0, ya + .75, 1.2), "y", 1.1, .5, .75, M.Mat("line", (232, 118, 28), grain=.06, edge=.1, dirt=.2), sides=10, name="coil")
    g.box(P(x0 + 1.0, ya + .35, 3.0), P(x0 + 3.2, ya + 1.3, 4.4), M.WHITE.but(name="case", color=(206, 40, 34)), name="case")


# ---------------------------------------------------------------- cradles

def cradles(b):
    """Everything that holds a tool: forks and blocks shaped to it (positions follow RACK)."""
    # chainsaw on the left fender: scabbard for the bar, block under the body, fork for the handle
    y = FT
    z = CSZ
    b.box(P(-2.4, y + .15, z - 2.15), P(3.6, y + .45, z - 1.05), RACKM, name="scabbard")
    for s in (-2.15, -1.25):
        b.box(P(-2.4, y + .4, z + s), P(3.6, y + 2.3, z + s + .2), M.Mat("scabbard", (232, 118, 28), grain=.03, edge=.14, dirt=.5), name="scabbard")
    b.box(P(-2.6, y + .3, z - 2.15), P(-2.35, y + 2.3, z - 1.05), M.Mat("scabbard", (232, 118, 28), grain=.03, edge=.14, dirt=.5), name="scabbard")
    b.box(P(7.2, y - .02, z - 1.3), P(9.6, y + .4, z + 1.6), PAD, name="block")
    for s in (-1.7, 1.25):
        b.box(P(12.7, y - .02, z + s), P(13.5, y + 1.6, z + s + .3), RACKM, name="fork")
    b.box(P(12.7, y - .02, z - 1.5), P(13.5, y + .32, z + 1.4), PAD, name="block")
    # jackhammer on the right fender: ring fork for the chisel, blocks with cheeks for the body
    z = -JHZ
    b.box(P(12.9, y - .02, z - .95), P(13.7, y + 1.15, z + .95), PAD, name="block")
    for s in (-1.1, .8):
        b.box(P(12.9, y - .02, z + s), P(13.7, y + 2.6, z + s + .3), RACKM, name="fork")
    b.box(P(2.4, y - .02, z - 2.2), P(5.4, y + .45, z + 2.2), PAD, name="block")
    for x in (2.6, 4.7):
        b.box(P(x, y - .02, z + 2.55), P(x + .5, y + 1.9, z + 2.85), RACKM, name="cheek")
    # cut-off saw across the deck: two trestles
    for h, w in ((-5.0, .5), (3.6, .5)):
        b.box(P(-3.8, FL, h - w), P(2.4, FL + .5, h + w), RACKM, name="trestle")
        b.box(P(-3.0, FL + .45, h - w - .05), P(1.6, FL + .85, h + w + .05), PAD, name="block")
    # work light: foot plate and a clamp on the headboard
    b.box(P(HX + .3, 18.1, -.55), P(-8.9, 18.7, .55), RACKM, name="arm")
    for s in (-1, 1):
        b.box(P(-9.2, 18.0, s * .75 - .16), P(-7.2, 18.8, s * .75 + .16), RACKM, name="clamp")
    b.box(P(-9.3, 18.0, -.8), P(-8.85, 18.8, .8), PAD, name="clamp")
    b.cyl(P(-7.6, 18.4, 1.15), "z", .3, .6, LEVER, sides=8, name="knob")
    # reciprocating saw: clips at the grip and the neck
    for yy, w in ((19.6, .75), (24.6, 1.15)):
        b.box(P(HX - .7, yy - .3, RSZ - w), P(HX - .1, yy + .3, RSZ + w), PAD, name="clip")
        for s in (-1, 1):
            b.box(P(HX - 2.2, yy - .3, RSZ + s * (w + .1) - .12), P(HX - .1, yy + .3, RSZ + s * (w + .1) + .12), RACKM, name="clip")
    # grinder: fork under its head, clip round the grip
    for yy, w in ((25.05, 1.2), (21.6, .95)):
        for s in (-1, 1):
            b.box(P(HX - 3.0, yy - .3, GRZ + s * (w + .1) - .12), P(HX - .1, yy + .3, GRZ + s * (w + .1) + .12), RACKM, name="clip")
    # battery docks
    for yy in BATY:
        b.box(P(-14.9, yy - .22, .72), P(HX - .1, yy, 3.42), RACKM, name="dock")
        b.box(P(-15.05, yy - .22, .72), P(-14.85, yy + .3, 3.42), LEVER, name="docklip")
    b.box(P(HX - .5, 22.6, .55), P(HX - .1, 28.6, .72), RACKM, name="dockside")
    # flashlight: collar for its pack
    for s in (-1, 1):
        b.box(P(-15.6, 22.5, FLZ + s * 1.25 - .1), P(-12.6, 23.5, FLZ + s * 1.25 + .1), RACKM, name="collar")
    # axe on the left corner post: two spring clips and a guard for the edge
    for yy in (15.6, 21.6):
        b.box(P(HX - .75, yy - .35, PZ + .4), P(HX + .55, yy + .35, PZ + .85), RACKM, name="axeclip")
        for s in (-.85, .55):
            b.box(P(HX - .1 + s - .1, yy - .3, PZ + .8), P(HX - .1 + s + .2, yy + .3, PZ + 2.05), PAD, name="axeclip")
    # steps with cages for the fuel cans
    can(b, 1, *JERRY)
    can(b, -1, *FUEL)


def can(b, s, x0, x1, yb, h0, h1, yt):
    """Carrier outside the front bay: tray, corner angles and a band."""
    def bx(a0, a1, y0, y1, d0, d1, m, n):
        b.box(P(a0, y0, min(s * d0, s * d1)), P(a1, y1, max(s * d0, s * d1)), m, name=n)
    bx(x0 - .35, x1 + .35, yb - .4, yb, h0 - .3, h1 + .3, TREAD, "tray")
    bx(x0 - .35, x1 + .35, yb - .1, yb + .7, h1 + .1, h1 + .3, FRAME, "trayedge")
    for x in (x0 - .35, x1 + .15):
        bx(x, x + .2, yb - .1, yb + .7, h0 - .1, h1 + .3, FRAME, "trayend")
        bx(x, x + .2, yb - .1, yt, h1 - .3, h1 + .3, RACKM, "angle")
        bx(x, x + .2, yt - .6, yt, h0 - .5, h1 + .3, RACKM, "band")
    bx(x0 - .35, x1 + .35, yt - .6, yt, h1 + .12, h1 + .3, RACKM, "band")
    bx((x0 + x1) / 2 - .5, (x0 + x1) / 2 + .5, yt - .75, yt + .15, h1 + .1, h1 + .55, LEVER, "buckle")
    for x in (x0 + 1, x1 - 1):
        bx(x - .3, x + .3, yb - .9, yb - .35, HB - 2.4, h1 - .2, SUB, "bearer")


# ---------------------------------------------------------------- fenders, rear end, drawbar

def fender(b):
    """Square step fender: tread plate top on a painted skirt."""
    pts = [(1.0, 7.5), (1.0, 10.9), (3.1, FT), (12.9, FT), (15.0, 10.9), (15.0, 7.5)]
    V = [P(x, y, h) for h in (HB - .1, 13.9) for x, y in pts]
    K.skin(b, V, K.grid(2, len(pts)), TREAD, out=lambda c: (c[0] - 8, c[1] - 7, 0), back=DARK, sym=True, name="fender", th=.34, ew=.3, crease=20, ridge=SPLIT, rimmat=SPLIT,
           along=(0, 0, 1), flat=False)

    def gfx(c):
        d = np.maximum(np.abs(c.P[:, 0] - 8) - 4.9, 0) * 1.05 - (FT - c.P[:, 1])
        return np.where((d > -1.0) & (d < -.55), 2, 0)

    def arch(c):
        return np.hypot(c.P[:, 0] - 8, c.P[:, 1] - 7.0) > 5.05
    sk = PLAIN.but(name="skirt", graphics=gfx, density=6, edge=0)
    q = [(1.05, 7.6), (1.05, 10.9), (3.1, FT - .1), (12.9, FT - .1), (14.95, 10.9), (14.95, 7.6)]

    def cut(c):
        ok = arch(c) & (np.maximum(np.abs(c.P[:, 0] - 8) - 4.9, 0) * 1.13 < FT - .1 - c.P[:, 1] + .02)
        return ok
    p = b.box(P(1.05, 7.6, 13.55), P(14.95, FT - .1, 13.85), sk.but(alpha=cut), skip=("up", "down", "east", "west"), face_mats={"north": DARK.but(alpha=cut)}, name="skirt")[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    b.parts.append(p.mirrored(p.name + "M"))
    for x in (1.0, 15.0):
        b.box(P(x - .3, 7.3, HB - .1), P(x + .3, 7.8, 13.6), ZINC, sym=True, name="stay")
    mudflap(b, 15.2, 3.2, 7.8, HB + .9, 13.7)
    b.box(P(1.35, 11.3, 13.8), P(1.65, 11.9, 14.0), BLK, sym=True, name="fenderfoot")


def rear(b, on, brake, ramp):
    xb = X1 + .3
    b.box(P(X1 - .9, 5.3, -HB - .2), P(xb, 7.7, HB + .2), SUB, name="rearbeam")
    lamps(b, on, brake, xb, 6.5, 6.7)
    plate(b, xb, 6.5, 0)
    b.box(P(X1 - .2, 3.7, 7.1), P(X1 + .1, 5.4, 9.1), BLK, sym=True, name="reflexplate")
    reflector(b, X1 + .1, 4.55, 8.1, .8)
    for x in (-10.6, 25.4):
        b.box(P(x - 1.0, 7.65, HB - .03), P(x + 1.0, 8.35, HB + .14), AMBER, sym=True, name="marker", density=8)
    # rear posts with the latches of the ramp
    b.box(P(X1 + .1, 13.3, PZ - .3), P(X1 + 1.3, 13.9, PZ + .3), ZINC, sym=True, name="latch")
    b.cyl(P(X1 + 1.0, 14.0, PZ), "y", .28, 1.1, LEVER, sides=8, name="latchpin", sym=True)
    # ramp, upright: frame, three rungs, expanded metal, painted head with stripes
    x0, x1, y0, yt, w = RAMP[0], RAMP[0] + .7, 8.3, 23.4, 8.1
    for h in (-w, w - .7):
        ramp.box(P(x0, y0, h), P(x1, yt, h + .7), FRAME, name="rampside")
    ramp.box(P(x0 + .02, y0, -w + .6), P(x1 - .02, y0 + .8, w - .6), FRAME, name="rampfoot")
    for y in (12.2, 15.6, 19.0):
        ramp.box(P(x0 + .02, y - .3, -w + .6), P(x1 - .3, y + .3, w - .6), RACKM, name="rung")
    ramp.box(P(x0 + .02, 21.6, -w + .6), P(x1 - .02, yt, w - .6), RAMPTOP, name="ramphead")
    p = ramp.box(P(x1 - .28, y0 + .7, -w + .6), P(x1 - .16, 21.8, w - .6), mesh(2, 1), name="rampmesh", skip=("up", "down", "north", "south"))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    for h in (-w - .2, w + .2):
        ramp.box(P(x0 + .1, yt - .9, h - .22), P(x1 - .1, yt - .3, h + .22), BLK, name="ramplug")
    for h in (-6, 0, 6):
        b.cyl(P(RAMP[0] + .35, y0 - .1, h), "z", .42, 1.8, ZINC, sides=8, name="hinge")
        b.box(P(X1 - .2, y0 - .4, h - .7), P(RAMP[0] + .4, y0 - .05, h + .7), ZINC, name="hingeleaf")


def drawbar(b):
    b.beam(P(-10.8, 6.9, 6.2), P(-23.6, 6.8, .9), 1.1, 1.5, SUB, sym=True, name="drawbar", ext=.3)
    b.box(P(-19.2, 6.35, -3.0), P(-17.8, 7.55, 3.0), SUB, name="crossbar")
    b.box(P(-24.6, 7.45, -1.5), P(-21.0, 7.75, 1.5), SUB, name="gusset")
    coupler(b, PX, -22.2)
    jockey(b, -23.3, 0)
    b.box(P(X0 - .3, 6.0, -7.4), P(X0 + .7, 7.6, 7.4), SUB, name="headbeam")
    for h in (-4.2, 4.2):       # feet of the front box
        b.box(P(-18.6, 7.4, h - .5), P(-13.0, 8.1, h + .5), SUB, name="boxfoot")


RAMP = (X1 + .85, 8.2)                  # inner face of the upright ramp, height of its hinge
RAMP_DOWN = -121.0
CSZ, JHZ = 12.4, 12.1                   # centre lines of chainsaw and jackhammer
RSZ, GRZ, FLZ = 5.9, -4.95, -1.15       # reciprocating saw, grinder, flashlight on the board
BATY = (22.85, 26.0)                    # battery docks
JERRY = (-10.9, -3.2, 6.3, 9.6, 13.7, 11.6)     # x0, x1, floor, h0, h1, band
FUEL = (-10.7, -3.7, 6.3, 9.6, 13.2, 10.2)


def build():
    v = Vehicle("tooltrailer")
    b = v.group("Body", (8, 0, 8))
    on = b.group("LightsOn", P(X1, 6.5, 0))
    brake = b.group("BrakeOn", P(X1, 6.5, 0))
    hatch = b.group("Hatch", P(-19.4, 13.6, 0))
    ramp = b.group("Ramp", P(RAMP[0] + .35, RAMP[1], 0))
    bed(b)
    headboard(b, on)
    rackposts(b)
    frontbox(b, hatch)
    cradles(b)
    fender(b)
    rear(b, on, brake, ramp)
    drawbar(b)
    axle(v, "RL", AX, WY, 7.9, WH, WR, WW, 3.0)
    finish(v, ["RL"])
    v.anims = [a for a in v.anims if a["code"] != "loaded"]
    v.anim("hatch", 21, {0: {"Hatch": dict(off=(0, 0, 0))}, 20: {"Hatch": dict(off=(-3.3, 0, 0))}})
    v.anim("ramp", 21, {0: {"Ramp": dict(rot=(0, 0, 0))}, 20: {"Ramp": dict(rot=(0, 0, RAMP_DOWN))}})
    return v, dict(width=1024, density=5.0, dirt=0.5, dirt_height=12.0, isolate=("WheelRL", "WheelRR"))


# ---------------------------------------------------------------- the places of the tools

def places():
    """[(name, box lo (x, y, h), box hi, [(code, scale, rotation, item point in px of its shape file, where it goes)])]"""
    o, g = "outdoorpower:", "game:"
    down = _R(D_, F)                    # head up, top of the item to the front: hangs on the board
    return [
        ("chainsaw", (-2.8, 13.4, 9.6), (16.0, 20.6, 15.2), [
            (o + "chainsaw-*", .6, KEEP, (7.0, 0.1, 8.0), P(8.0, FT + .4, CSZ)),
            (g + "axe-*", .75, TURNED, (-1.5, 0, 8.2), P(18.6, FT + .42, CSZ))]),
        ("polesaw", (-20.2, 29.5, -9.6), (27, 33.4, -4.6), [
            (o + "polesaw-*", .55, KEEP, (8, 5.2, 8), P(23.6, HIGH, -SZ)),
            (g + "snowshovel-*", .72, KEEP, (8, .75, 8), P(2.6, HIGH, -SZ)),
            (g + "shovel-*", .75, KEEP, (8, .75, 8.2), P(1.2, HIGH, -SZ)),
            (g + "hoe-*", .75, KEEP, (8, .75, 8), P(5.4, HIGH, -SZ))]),
        ("trimmer", (-11, 17, -9.6), (25.4, 26.6, -3), [
            (o + "trimmer-*", .6, KEEP, (8, 10.4, 8), P(21.3, LOW, -SZ)),
            (g + "scythe-*", .72, _R(B_, R_), (8, .75, 8.2), P(7.6, LOW, -SZ)),
            (g + "hoe-*", .75, KEEP, (8, .75, 8), P(5.4, LOW, -SZ))]),
        ("brushcutter", (-8.4, 17, 3), (27.2, 28, 9.6), [
            (o + "brushcutter-*", .6, KEEP, (8, 11.8, 8), P(22.4, LOW, SZ)),
            (g + "shovel-*", .75, KEEP, (8, .75, 8.2), P(1.2, LOW, SZ)),
            (g + "hoe-*", .75, KEEP, (8, .75, 8), P(5.4, LOW, SZ))]),
        ("longtool", (-13, 29.3, 4.2), (16.5, 32, 9.6), [
            (g + "shovel-*", .75, KEEP, (8, .75, 8.2), P(1.2, HIGH, SZ)),
            (g + "hoe-*", .75, KEEP, (8, .75, 8), P(5.4, HIGH, SZ)),
            (g + "snowshovel-*", .72, KEEP, (8, .75, 8), P(2.6, HIGH, SZ))]),
        ("jackhammer", (-3.5, 13.4, -15), (16.6, 20.4, -9.6), [
            (o + "jackhammer-*", .6, TURNED, (8, 0, 8), P(5.2, FT + .45, -JHZ)),
            (g + "crowbar-*", .9, KEEP, (8, 0, 8), P(6.6, FT + 1.5, -JHZ))]),
        ("cutoffsaw", (-4.2, 8.3, -8.6), (3.2, 16.9, 8.6), [
            (o + "cutoffsaw-*", .58, _R(L, U), (4.5, 0.3, 8), P(-.8, FL + .85, 0)),
            (g + "pickaxe-*", .8, _R(L, U), (8, 0, 8), P(-.8, FL + .85, 0)),
            (g + "prospectingpick-*", .8, _R(L, U), (8, 0, 8), P(-.8, FL + .85, 0))]),
        ("grinder", (-17, 18.2, -8.8), (-12.4, 29.2, -2.9), [
            (o + "grinder-*", .56, down, (-2.8, 0.1, 8), P(-12.75, 28.9, GRZ)),
            (g + "hammer-*", .9, _R(U, F), (10, 7, 8), P(-13.2, 25.4, GRZ))]),
        ("circularsaw", (-17.2, 17, -2.8), (-12.4, 22.2, 3.6), [
            (o + "circularsaw-*", .56, _R(L, U), (.9, 0, 5.0), P(-12.5, 17.15, .3)),
            (g + "shears-*", .8, _R(L, U), (9.5, 0, 6), P(-13.0, 17.15, .3))]),
        ("recipsaw", (-16, 16.4, 3.7), (-12.4, 29.2, 9.2), [
            (o + "recipsaw-*", .52, _R(U, R_), (15.7, 4.9, 5.4), P(-12.95, 28.8, RSZ)),
            (g + "saw-*", .8, _R(U, F), (8, 7, 6.75), P(-14.45, 22.4, RSZ))]),
        ("axe", (-15.8, 13.2, 9.3), (-11.5, 29.6, 11.6), [
            (g + "axe-*", .75, _R(U, L), (-2, 0, 8.2), P(HX - .05, 13.4, PZ + .9)),
            (g + "hammer-*", .95, _R(U, L), (3.5, 7.5, 8), P(HX - .05, 14.6, PZ + 1.4)),
            (g + "crowbar-*", .9, _R(U, L), (.6, 0, 8), P(HX - .05, 13.4, PZ + .9)),
            (g + "pickaxe-*", .75, _R(U, L), (-1, 0, 8), P(HX - .05, 13.4, PZ + .9))]),
        ("lawnmower", (3.4, 8.3, -5.6), (26.8, 16.9, 5.6), [
            (o + "lawnmower-*", .55, TURNED, (-3.3, 0.1, 8), P(26.4, FL, 0))]),
        ("fuelcan", (-11.2, 6.2, -13.6), (-3.2, 13.2, -9.4), [
            (o + "fuelcan", .6, TURNED, (7.8, 0, 8), P((FUEL[0] + FUEL[1]) / 2, FUEL[2], -(FUEL[3] + FUEL[4]) / 2))]),
        ("jerrycan", (-11.4, 6.2, 9.4), (-2.9, 16.2, 14.1), [
            (o + "jerrycan", .6, KEEP, (7.6, -.1, 8), P((JERRY[0] + JERRY[1]) / 2, JERRY[2], (JERRY[3] + JERRY[4]) / 2))]),
        ("battery1", (-15.2, 22.7, .6), (-12.4, 25.6, 3.5), [
            (o + "battery*", .56, _R(L, U), (8, -.1, 6.4), P(-12.95, BATY[0], 2.07))]),
        ("battery2", (-15.2, 25.8, .6), (-12.4, 28.8, 3.5), [
            (o + "battery*", .56, _R(L, U), (8, -.1, 6.4), P(-12.95, BATY[1], 2.07))]),
        ("flashlight", (-16.5, 22.6, -2.8), (-12.4, 29.4, .5), [
            (o + "flashlight-*", .58, KEEP, (8, 0.7, 8), P(-14.2, 22.6, FLZ))]),
        ("worklight", (-11.8, 8.4, -2.5), (-4.4, 24, 2.5), [
            (o + "worklight-*", .6, KEEP, (8, -.1, 7.9), P(-8.0, FL, 0))]),        # the block's item model is already turned by a quarter (rotateY 90)
    ]


def rack():
    """The list for the entity json: T(x, y, z) Rx Ry Rz scale (p - 8) draws the item."""
    out = []
    for name, lo, hi, fits in places():
        a, e = P(*lo), P(*hi)
        d = dict(name=name, box=dict(zip(("x1", "y1", "z1", "x2", "y2", "z2"), (round(float(t), 2) for t in (*np.minimum(a, e), *np.maximum(a, e))))), fits=[])
        for code, s, R, p, w in fits:
            t = np.asarray(w, float) - s * (R @ (np.asarray(p, float) - 8))
            r = euler(R)
            d["fits"].append(dict(code=code, **{k: round(float(u), 3) + 0.0 for k, u in zip(("x", "y", "z", "rx", "ry", "rz"), (*t, *r))}, scale=s))
        out.append(d)
    return out
