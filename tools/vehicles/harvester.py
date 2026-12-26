"""Pull-type harvester: it runs to the left of the tractor on wheels of its own (implement.side 3 blocks = SIDE px), joined to it by a slanted
drawbar. A reel lays the crop on the table, the drum and the sieves are in the housing, the grain goes up into the open tank.

Axle x = 8, coupler at 8 - 16 * 2.7 on the centre line. `lower` lets the table down, `reel` turns the reel."""
import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BLK, BODY, DARK, GUARD, IRON, P, RIM, SUB, bx, close, hoses, paint, tongue, wheels

PX = 8 - 16 * 2.7
SIDE = 48.0
R, H = 8.0, 20.0
TX, TY, TR = -6.5, 13.6, 5.6                       # reel while raised
DROP = 4.4
CROP = M.Mat("grain", (214, 178, 96), grain=.16, mottle=.12, edge=0, dirt=.1, pattern=lambda c: .82 + .4 * M.vnoise(c.P, .5, 3))
SHEET = M.Mat("sheet", (150, 153, 156), grain=.05, mottle=.10, edge=.16, dirt=1.0, reflect="weak")
MESH = M.Mat("screen", (32, 33, 36), grain=.05, edge=.1, density=6, pattern=lambda c: np.where((((c.P[:, 0] + c.P[:, 1]) / .8) % 1 < .3) | (((c.P[:, 0] - c.P[:, 1]) / .8) % 1 < .3), 2.4, .6))


def S(x, y, h=0.0):
    return P(x, y, SIDE + h)


def sb(g, x0, x1, y0, y1, h0, h1, mat, **kw):
    return bx(g, x0, x1, y0, y1, SIDE + h0, SIDE + h1, mat, **kw)


def side_gfx(c):
    x, y = c.P[:, 0], c.P[:, 1]
    g = np.zeros(len(x), int)
    s = x - .5 * (y - 20)
    g[(y > 25.0) & (y < 29.6)] = 2
    g[(y > 24.2) & (y < 24.7)] = 3
    if abs(c.n[2]) > .5:
        o = 1 if c.n[2] > 0 else -1
        m = M.text_mask("FALX 42")
        g[M.stamp(m, (13.0 - o * m.shape[1] * .5 / 2, 27.3 + 2.5 * .5, 0), (o, 0, 0), (0, -1, 0), .5)(c)] = 6
    return g


PANEL = paint("housing", graphics=side_gfx, asym=True, density=5)


def housing(b, load):
    w = 18.0
    # frame and axle
    for s in (-1, 1):
        sb(b, -2.0, 31.0, 9.4, 11.4, s * 14 - 1.1, s * 14 + 1.1, SUB, name="rail")
    sb(b, 6.4, 9.6, 6.6, 9.6, -16.4, 16.4, IRON, name="axle")
    # housing: front leans forward over the elevator, the rear is the straw hood
    prof = [(-1.0, 11.0), (-1.0, 22.0), (2.0, 31.0), (24.0, 31.0), (31.5, 26.0), (33.0, 14.0), (27.0, 11.0)]
    n = len(prof)
    for s in (-1, 1):
        V = [S(x, y, s * w) for x, y in prof]
        K.skin(b, V, [(0, 1, 5, 6), (1, 2, 3, 4), (1, 4, 5)], PANEL, out=(0, 0, s), back=DARK, name="housingside", rimmat=BODY, crease=60)
    V = [S(x, y, h) for h in (w, -w) for x, y in prof]
    K.skin(b, V, [(i, i + 1, n + i + 1, n + i) for i in (0, 1, 2, 3)], BODY, out=lambda c: (c[0] - 14, c[1] - 18, 0), back=DARK, along=(0, 0, 1), name="housingtop", crease=20)
    sb(b, -.4, 27.0, 10.8, 11.4, -w + .3, w - .3, DARK, name="belly")
    sb(b, 25.0, 31.0, 13.0, 25.0, -w + 1, w - 1, DARK, name="strawhood")
    for k in range(9):
        h = (k - 4) * 3.9
        b.beam(S(31.6, 14.0, h), S(33.4, 8.6, h), 2.9, .25, M.RUBBER, up=(1, 0, 0), name="strawflap")
    # doors, screen, belts behind a guard on the outer side
    sb(b, 15.0, 25.0, 13.0, 22.6, w, w + .35, BODY, name="door")
    sb(b, 19.4, 20.6, 17.0, 17.8, w + .3, w + .8, M.STEEL, name="doorlatch")
    sb(b, 1.0, 12.6, 13.0, 22.6, w, w + .25, MESH, name="screen")
    b.cyl(S(4.4, 18.4, w + .9), "z", 3.2, .9, RIM, sides=16, name="pulley")
    b.cyl(S(10.6, 15.6, w + .9), "z", 1.8, .9, RIM, sides=12, name="pulley")
    b.beam(S(3.9, 21.6, w + .9), S(11.2, 17.4, w + .9), .7, .4, M.RUBBER, name="belt")
    b.beam(S(4.0, 15.2, w + .9), S(10.4, 13.8, w + .9), .7, .4, M.RUBBER, name="belt")
    for y in (12.4, 23.2):
        sb(b, .4, 26.0, y - .3, y + .3, w, w + .5, SUB, name="rib")
        sb(b, .4, 26.0, y - .3, y + .3, -w - .5, -w, SUB, name="rib")
    # tank: flared walls over the housing, elevator pipe, unloading spout laid back
    T = [S(x, y, h) for y, x0, x1, q in ((30.8, 2.6, 23.0, 14.4), (38.6, .4, 25.4, 17.2)) for x, h in ((x0, q), (x1, q), (x1, -q), (x0, -q))]
    K.skin(b, T, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)], paint("tank", density=5), out=lambda c: (c[0] - 12.8, 0, c[2] - 8 - SIDE), back=SHEET, name="tank", th=.4)
    for (x0, h0), (x1, h1) in (((.4, 17.2), (25.4, 17.2)), ((.4, -17.2), (25.4, -17.2)), ((.4, -17.2), (.4, 17.2)), ((25.4, -17.2), (25.4, 17.2))):
        b.beam(S(x0, 38.7, h0), S(x1, 38.7, h1), .9, .8, SUB, name="tanklip", ext=.4)
    K.skin(load, [S(1.2, 36.0, 16.2), S(24.6, 36.0, 16.2), S(24.6, 36.0, -16.2), S(1.2, 36.0, -16.2), S(13, 40.6, 0)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], CROP, out=(0, 1, 0), back=False,
           name="grain", rim=False, flat=False)
    b.tube(S(20.0, 24.0, -w - 1.4), S(20.0, 41.0, -w - 1.4), 1.3, SHEET, sides=8, cap=SUB, name="elevator")
    b.beam(S(20.0, 40.6, -w - 1.4), S(20.0, 41.4, -13.4), 2.4, 2.0, SHEET, name="elevatorhead", ext=.6)
    b.tube(S(3.0, 34.0, w + 1.6), S(29.0, 34.6, w + 1.6), 1.5, BODY, sides=8, cap=BLK, name="spout")
    b.cyl(S(3.0, 34.0, w + 1.0), "z", 1.8, 2.4, SUB, sides=8, name="spoutjoint")
    b.tube(S(3.0, 26.0, w + .9), S(3.0, 33.4, w + .9), 1.2, BODY, sides=8, name="spoutriser")
    # ladder
    for x in (27.0, 30.4):
        b.tube(S(x, 12.0, -w - .8), S(x - 2.2, 31.0, -w - .8), .35, SUB, sides=4, name="ladder")
    for k in range(5):
        y = 13.4 + 3.8 * k
        d = 2.2 * (y - 12) / 19
        b.tube(S(27.0 - d, y, -w - .8), S(30.4 - d, y, -w - .8), .35, SUB, sides=4, name="rung")


def table(v, b):
    g = b.group("Tool", S(0, 14, 0))
    w = 24.0
    # table with its knife, dividers at the ends, feeder up into the housing
    g.beam(S(-10.6, 5.6, 0), S(-1.6, 6.6, 0), 2 * w - 1, .6, SHEET, name="tableplate")
    K.skin(g, [S(x, y, h) for h in (w - .5, 0.5 - w) for x, y in ((-1.8, 6.4), (.2, 11.0), (-.2, 16.4))], K.grid(2, 3), BODY, out=(-1, .2, 0), back=BODY, along=(0, 0, 1), name="tableback", th=.4)
    g.cyl(S(-3.6, 8.6, 0), "z", 1.5, 2 * w - 1.6, SHEET, sides=8, name="auger")
    for k in range(12):
        h = (k + .5) * w / 12
        for s in (-1, 1):
            g.beam(S(-3.6 - 2.3, 8.6, s * (h - .8)), S(-3.6 + 2.3, 8.6, s * (h + .8)), .25, 4.6, SHEET, name="flight")
    bx(g, -11.4, -10.2, 5.0, 5.7, SIDE - w + .3, SIDE + w - .3, IRON, name="knifebar")
    for k in range(24):
        h = (k - 11.5) * 1.98
        g.beam(S(-10.6, 5.4, h), S(-13.4, 5.0, h), .7, .35, M.STEEL, name="finger")
    for s in (-1, 1):
        V = [S(x, y, s * (w + .3)) for x, y in ((-17.0, 4.6), (-10.4, 14.6), (.4, 16.4), (.4, 5.4), (-10.0, 4.4))]
        K.skin(g, V, [(0, 1, 4), (1, 2, 3, 4)], paint("divider", density=5), out=(0, 0, s), back=BODY, name="divider", th=.8)
        g.beam(S(0, 15.6, s * (w + .1)), S(TX, TY, s * (w + .1)), .8, 1.4, SUB, name="reelarm", ext=.5)
        g.tube(S(-1.6, 11.0, s * (w + .8)), S(-5.0, 13.0, s * (w + .8)), .45, M.CHROME, sides=8, name="reelram")
    g.beam(S(-.6, 10.6, 0), S(3.0, 16.0, 0), 13.0, 8.0, BODY, name="feeder")
    r = g.group("Reel", S(TX, TY, 0))
    r.tube(S(TX, TY, -w + .4), S(TX, TY, w - .4), .7, M.STEEL, sides=8, name="reelshaft")

    def bat(q):
        q.box(S(TX - .35, TY + TR - 1.2, -w + 1), S(TX + .35, TY + TR - .2, w - 1), RIM, name="bat")
        for k in range(15):
            h = (k - 7) * 3.1
            q.box(S(TX - .14, TY + TR - 3.4, h - .14), S(TX + .14, TY + TR - 1.0, h + .14), M.STEEL, name="tine")
        for h in (-w + 1.6, -8.0, 8.0, w - 1.6):
            q.box(S(TX - .3, TY, h - .2), S(TX + .3, TY + TR - .8, h + .2), SUB, name="spider")
    r.radial(S(TX, TY, 0), "z", 5, bat)
    return g


def build():
    v = Vehicle("harvester")
    b = v.group("Body", (8, 0, 8))
    on, brake, load = b.group("LightsOn", S(32, 24, 0)), b.group("BrakeOn", S(32, 24, 0)), b.group("Loaded", S(13, 36, 0))
    housing(b, load)
    table(v, b)
    # drawbar: from the ball slanting over to the inner corner of the housing, and a brace back to its end
    tongue(b, PX, -20.0, stand=PX + 11)
    b.beam(P(-22.0, 7.0, 0), P(2.4, 9.6, 34.0), 2.6, 2.4, BODY, name="drawbar", ext=1.0)
    b.beam(P(-20.6, 7.0, 0), P(26.0, 10.2, 34.0), 1.8, 1.8, BODY, name="brace", ext=1.0)
    bx(b, 1.0, 28.0, 9.0, 11.2, 31.0, 34.6, SUB, name="sidebeam")
    # shaft from the tractor in its yellow guard, gearbox at the corner
    b.tube(P(PX + .6, 9.6, 1.6), P(-14.0, 11.0, 13.6), .85, GUARD, sides=8, cap=M.BLACKMETAL, name="ptoguard")
    b.tube(P(-15.0, 11.0, 12.8), P(1.4, 12.8, 30.0), 1.05, GUARD, sides=8, cap=M.BLACKMETAL, name="ptoguard")
    bx(b, .4, 5.0, 10.8, 15.2, 28.6, 32.2, IRON, name="anglebox")
    hoses(b, PX, -6.0, 9.8, -1.6)
    for h in (-15.4, 15.4):
        C.lamp(b, on, S(32.8, 23.0, h), 2.0, 1.3, depth=.8, face="east", lens=M.TAIL, lens_on=M.TAIL_ON)
        C.lamp(b, brake, S(33.0, 21.2, h), 2.0, 1.3, depth=.8, face="east", lens=M.TAIL, lens_on=M.BRAKE_ON)
    names = wheels(v, 8.0, R, H, 4.4, 4.6, n=12, kind="farm", centre=SIDE)
    v.anim("lower", 11, {0: {"Tool": dict(off=(0, 0, 0))}, 10: {"Tool": dict(off=(0, -DROP, 0))}})
    v.spin("reel", ["Reel"])
    close(v, names, loaded=True)
    return v, dict(width=1024, density=3.6, dirt=.55, dirt_height=12.0, isolate=tuple(names) + ("Reel", "Loaded"))
