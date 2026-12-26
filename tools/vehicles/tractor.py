"""FALX 42 farm tractor in the manner of the fifties: long narrow bonnet over a four-cylinder diesel, steered front wheels on a pivoting beam, tall
rear tyres under shell fenders, a sprung pan seat in the open and a two-post roll bar behind it.

Points are P(x, y, h) as in _farm.py. Axles at x = -13 (WheelFront 1.3125, r 6.4) and 22 (WheelRear -0.875, r 12.2), wheels 10.4 and 12.6 px out."""
import math

import numpy as np

from vkit import comps as C
from vkit import mats as M
from vkit import skin as K
from vkit.shape import Vehicle

from ._farm import BLK, BODY, DARK, GUARD, IRON, P, RIM, SUB, bx, farm_wheel, paint, rib_wheel
from .farmutv import disc
from .hitch import tow_ball

FX, FR, FH = -13.0, 6.4, 10.4
RX, RR, RH = 22.0, 12.2, 12.6
TRAVEL = 1.6                            # = vehicle.suspension.front
LOCK = 26
HAND = (15.7, 24.9)                     # the hands of the pose sitidle2 with riderPos (-0.7, 0.75)
SEAT = (24.2, 21.4)
STACK = (-3.0, -3.0)                    # = vehicle.exhaust


def side_gfx(c):
    x, y = c.P[:, 0], c.P[:, 1]
    g = np.zeros(len(x), int)
    g[(y > 21.0) & (y < 23.6)] = 2
    g[(y > 20.4) & (y < 20.8)] = 3
    return np.where(M.lettering("FALX 42", (-6.2, 22.3), .36)(c), 6, g)


SIDE = paint("hoodside", graphics=side_gfx, asym=True, density=6)
MESH = M.Mat("grille", (24, 25, 28), grain=.05, edge=0, density=6)
CASTING = M.Mat("casting", (92, 94, 98), grain=.08, mottle=.09, edge=.2, wear=.05, dirt=1.3)
BLOCK = M.Mat("block", (78, 80, 84), grain=.08, mottle=.10, edge=.2, dirt=1.2)
PLATE = M.Mat("footplate", (96, 98, 104), grain=.05, edge=.2, dirt=1.4,
              pattern=lambda c: np.where(((np.floor(c.P[:, 0] / .6) + np.floor(c.P[:, 2] / .6)) % 2 < 1) & (abs(c.n[1]) > .5), 1.2, .9))




def driveline(b):
    # front bolster, engine block, clutch housing, gearbox and rear axle are the frame
    bx(b, -17.6, -10.6, 9.0, 15.6, -3.4, 3.4, CASTING, name="bolster")
    bx(b, -10.6, 3.0, 8.0, 17.6, -3.1, 3.1, BLOCK, name="block")
    bx(b, -9.8, 2.4, 5.8, 8.2, -2.6, 2.6, M.BLACKMETAL, name="sump")
    bx(b, -10.2, 2.6, 17.4, 20.2, -2.7, 2.7, BLOCK, name="head")
    bx(b, -9.6, 2.0, 20.1, 21.2, -2.0, 2.0, BODY, name="valvecover")
    bx(b, 3.0, 9.4, 7.4, 17.4, -4.2, 4.2, CASTING, name="bellhousing")
    bx(b, 9.4, 27.0, 7.6, 15.8, -3.6, 3.6, CASTING, name="gearbox")
    bx(b, 9.0, 9.8, 7.0, 17.0, -4.5, 4.5, IRON, name="flange")
    for y in (8.6, 12.0, 15.6):
        for h in (-4.6, 4.4):
            bx(b, 8.7, 10.1, y - .3, y + .3, h, h + .25, M.STEEL, name="flangebolt")
    b.cyl(P(RX, RR, 0), "z", 2.6, 14.0, CASTING, sides=12, name="axlehousing")
    b.cyl(P(RX, RR, 5.2), "z", 3.5, 2.2, CASTING, sides=12, sym=True, name="finaldrive")
    b.cyl(P(RX, RR, 8.4), "z", 1.5, 4.0, M.DARKMETAL, sides=8, sym=True, name="halfshaft")
    # left: injection pump, pipes, filter; right: manifold up to the stack, starter
    bx(b, -7.4, -2.0, 12.4, 15.2, 3.0, 4.6, M.CASTALU, name="pump")
    b.cyl(P(-8.4, 13.8, 3.9), "x", .9, 1.6, M.DARKMETAL, sides=8, name="pumpdrive")
    for k in range(4):
        x = -8.4 + 3.3 * k
        b.path([P(-6.4 + 1.1 * k, 15.0, 4.0), P(-6.0 + 1.1 * k, 16.6, 4.2), P(x, 17.6, 3.6), P(x, 19.4, 3.0)], .28, M.STEEL, name="pipe")
        b.cyl(P(x, 19.8, 2.8), "z", .5, .9, M.BRASS, sides=8, name="injector")
        bx(b, x - .9, x + .9, 17.6, 19.4, -4.2, -2.6, M.EXHAUST, name="port")
    b.cyl(P(.8, 13.6, 4.2), "y", 1.1, 3.6, paint("oilfilter", "accent"), sides=12, name="oilfilter")
    b.tube(P(-9.4, 18.4, -4.6), P(2.0, 18.4, -4.6), .95, M.EXHAUST, sides=8, name="manifold")
    b.tube(P(-1.0, 10.6, -4.2), P(4.6, 10.6, -4.2), 1.15, M.DARKMETAL, sides=8, name="starter")
    b.tube(P(.8, 12.2, -3.9), P(3.4, 12.2, -3.9), .6, M.BRASS, sides=8, name="solenoid")
    # dynamo, belt, fan
    b.tube(P(-9.6, 15.8, 4.4), P(-6.6, 15.8, 4.4), 1.0, M.DARKMETAL, sides=8, name="dynamo")
    b.cyl(P(-11.0, 18.4, 0), "x", 3.6, .35, M.PLASTIC_BLACK, sides=12, name="fan")
    b.path([P(-10.9, 16.0, 5.2), P(-10.9, 19.8, .8), P(-10.9, 10.4, -.9), P(-10.9, 10.4, 1.4), P(-10.9, 16.0, 5.2)], .4, M.RUBBER, name="belt")
    # weights on the nose, front hook
    for h in (-4.2, -1.4, 1.4, 4.2):
        bx(b, -20.4, -17.6, 8.0, 14.4, h - 1.25, h + 1.25, paint("weight", "dark"), name="weight")
        bx(b, -20.0, -18.0, 14.3, 15.0, h - .4, h + .4, paint("weight", "dark"), name="weightgrip")


def bonnet(b, on):
    x0, x1 = -17.4, 7.2
    # section: straight sides, a rounded shoulder, a slightly crowned top; the nose leans back
    prof = ((17.0, 4.9), (23.6, 4.9), (25.4, 4.1), (26.2, 2.4))
    ys, hs = [p[0] for p in prof], [p[1] for p in prof]
    n = len(prof)

    def sec(x, dy, dx, k=1.0):
        return [P(x + dx * (y - 17) / 9, y + dy * (y > 18), h * k) for y, h in zip(ys, hs)]
    F, R = sec(x0, -.5, 1.0, .97), sec(x1, .4, 0)
    V = F + R
    K.skin(b, V, [(0, 1, n + 1, n)], SIDE, out=(0, 0, 1), back=DARK, name="side", rimmat=BODY)
    W = [np.array([p[0], p[1], 16 - p[2]]) for p in V]
    K.skin(b, W, [(0, 1, n + 1, n)], SIDE, out=(0, 0, -1), back=DARK, name="sider", rimmat=BODY)
    m = n - 1
    T = V[1:n] + W[1:n][::-1] + V[n + 1:] + W[n + 1:][::-1]
    K.skin(b, T, [(i, i + 1, 2 * m + i + 1, 2 * m + i) for i in range(2 * m - 1)], BODY, out=lambda c: (0, 1, (c[2] - 8) * .35), back=DARK, name="top", flat=False)
    # seam of the two halves, catches
    b.beam(P(x0 + 1.4, 25.75, 0), P(x1 - .3, 26.65, 0), .35, .25, M.CHROME, name="seam")
    for x in (-12.0, 2.6):
        bx(b, x - .5, x + .5, 17.4, 18.4, 4.85, 5.2, M.STEEL, sym=True, name="catch")
    # engine side stays open under the bonnet; the tank fills its rear half
    bx(b, 2.6, x1 - .2, 18.6, 25.0, -4.4, 4.4, DARK, name="bulkhead")
    # grille: painted surround, dark mesh, upright bars, name plate
    K.skin(b, [P(x0 + .1, 14.8, 4.75), P(x0 + .1, 14.8, -4.75), P(x0 + .95, 23.1, -4.75), P(x0 + .95, 23.1, 4.75), P(x0 + 1.1, 25.0, 3.9), P(x0 + 1.1, 25.0, -3.9)],
           [(0, 1, 2, 3), (3, 2, 5, 4)], MESH, out=(-1, 0, 0), back=DARK, name="mesh", flat=False)
    for h in np.linspace(-3.9, 3.9, 9):
        if abs(h) > .1:
            b.beam(P(x0 - .1, 15.0, h), P(x0 + .85, 24.4, h), .42, .3, RIM, up=(-1, 0, 0), name="bar")
    b.beam(P(x0 - .3, 14.8, 0), P(x0 + .8, 25.6, 0), 1.0, .5, BODY, up=(-1, 0, 0), name="spine")
    b.beam(P(x0, 14.8, 4.75), P(x0 + 1.0, 24.0, 4.75), .8, .9, BODY, up=(-1, 0, 0), sym=True, name="surround")
    bx(b, x0 - .5, x0 + 1.0, 13.8, 15.2, -5.1, 5.1, BODY, name="chin")
    bx(b, x0 + .3, x0 + 1.6, 24.3, 26.0, -4.2, 4.2, BODY, name="brow")
    badge = M.WHITE.but(name="badge", color=(24, 25, 29), asym=True, dirt=.2, density=8,
                        pattern=lambda c: np.where(M.stamp(M.text_mask("FALX"), (0, 25.75, 8 - 15 * .24 / 2), (0, 0, 1), (0, -1, 0), .24)(c)[:, None], (232., 232., 226.), np.full((len(c.P), 3), np.nan)))
    bx(b, x0 + .05, x0 + .35, 24.6, 25.95, -2.4, 2.4, badge, name="badge")
    for s in (-1, 1):
        bx(b, x0 + 2.4, x0 + 3.2, 21.4, 22.2, s * 5.7 - 1, s * 5.7 + 1, SUB, name="lampstalk")
        b.cyl(P(x0 + 2.6, 21.9, s * 7.4), "x", 1.75, 2.0, BODY, sides=12, name="lampshell")
        b.cyl(P(x0 + 3.9, 21.9, s * 7.4), "x", 1.1, 1.0, BODY, sides=8, name="lampback")
        disc(b, P(x0 + 1.45, 21.9, s * 7.4), "x", 1.75, .3, M.CHROME, name="bezel", density=8)
        disc(b, P(x0 + 1.35, 21.9, s * 7.4), "x", 1.45, .3, M.LAMP, name="lens", density=8)
        disc(on, P(x0 + 1.25, 21.9, s * 7.4), "x", 1.5, .3, M.LAMP_ON, name="lenson", density=8)
    # stack with a flap, air cleaner with its bowl, radiator and tank caps
    sx, sh = STACK
    b.tube(P(sx, 18.8, -4.6), P(sx, 24.6, sh), .8, M.EXHAUST, sides=8, name="downpipe")
    b.cyl(P(sx, 26.7, sh), "y", 1.35, .5, M.DARKMETAL, sides=12, name="collar")
    b.tube(P(sx, 26.0, sh), P(sx, 30.0, sh), .72, M.EXHAUST, sides=8, name="stacklow")
    b.tube(P(sx, 29.6, sh), P(sx, 36.4, sh), 1.45, M.EXHAUST, sides=12, name="silencer")
    b.tube(P(sx, 36.0, sh), P(sx, 42.4, sh), .72, M.EXHAUST, sides=8, cap=M.BLACKMETAL.but(name="bore", color=(12, 12, 14), edge=0, wear=0, dirt=0), name="stack")
    b.beam(P(sx + .5, 42.5, sh), P(sx + 1.5, 43.5, sh), 1.5, .2, M.DARKMETAL, name="flap")
    b.tube(P(-11.4, 25.6, 2.2), P(-11.4, 30.0, 2.2), .7, BLK, sides=8, name="intake")
    b.cyl(P(-11.4, 31.0, 2.2), "y", 1.6, 2.0, M.GLASS.but(name="bowl", color=(168, 150, 104), alpha=None), sides=12, name="bowl")
    b.cyl(P(-11.4, 32.3, 2.2), "y", 1.8, .6, M.DARKMETAL, sides=12, name="bowlcap")
    b.cyl(P(-15.0, 26.3, 0), "y", 1.0, .8, M.CHROME, sides=8, name="radiatorcap")
    b.cyl(P(4.0, 27.0, 0), "y", 1.2, .8, M.CHROME, sides=12, name="fuelcap")


def cockpit(b, v):
    # dash, column and thin wheel
    bx(b, 7.0, 9.6, 16.4, 27.0, -4.6, 4.6, BODY, name="dash")
    gauges = M.Mat("tractordash", (24, 26, 30), grain=.02, edge=.1, dirt=0, glow=70, density=8, pattern=lambda c: np.where(
        (np.abs(np.hypot((c.P[:, 2] - 8 + 6) % 3 - 1.5, c.st.min(1) - 1.05) - .85) < .17)[:, None], (214., 220., 224.),
        np.where(((np.abs((c.P[:, 2] - 8 + 6) % 3 - 1.5) < .12) & (c.st.min(1) > 1.0) & (c.st.min(1) < 1.7))[:, None], (236., 92., 40.), np.full((len(c.P), 3), np.nan))))
    b.beam(P(9.9, 23.6, 0), P(9.3, 26.0, 0), 8.6, .3, gauges, up=(1, 0, 0), name="gauges")
    c = P(HAND[0] - 3.5, HAND[1] + 2.0, 0)
    q = v.group("SteeringWheel", c, rest=(-90, 58, 0))
    ax = q.R @ np.array([0, 0, 1.0])
    q.ring(c, ax, 4.4, .55, .6, M.GRIP.but(name="wheelrim", pattern=None, color=(34, 34, 38)), sides=16, name="rim")
    up, side = np.array([-ax[1], ax[0], 0]), np.array([0, 0, 1.0])
    for k in (-side, side, up, -up):
        q.beam(c + k * .5 - ax * .4, c + k * 4.0, .42, .24, M.STEEL, up=ax, name="spoke")
    q.cyl(c - ax * .2, ax, 1.0, .7, BLK, sides=12, name="boss")
    b.tube(c - ax * .4, c - ax * 5.2, .55, M.DARKMETAL, sides=8, name="column")
    b.beam(c - ax * 1.6 - side * .3, c - ax * 1.2 - side * 2.6 + up * .4, .28, .28, M.STEEL, name="throttle")
    b.cyl(c - ax * 1.2 - side * 2.8 + up * .4, "z", .4, .7, paint("knob", "accent", dirt=0), sides=8, name="throttleknob")
    # gear lever, hydraulics lever, pedals, foot plates with their steps
    b.beam(P(13.2, 15.6, -.8), P(15.0, 21.4, -1.0), .36, .36, M.CHROME, up=(1, 0, 0), name="gearlever")
    b.cyl(P(15.1, 21.8, -1.0), "y", .65, 1.1, BLK, sides=8, name="gearknob")
    b.beam(P(24.4, 16.0, -5.6), P(21.2, 21.8, -6.4), .4, .5, M.STEEL, up=(1, 0, 0), name="hydlever")
    b.cyl(P(21.0, 22.2, -6.4), "y", .6, 1.2, paint("knob", "accent", dirt=0), sides=8, name="hydknob")
    bx(b, 8.6, 18.6, 10.6, 11.2, 3.4, 9.0, PLATE, sym=True, name="footplate")
    bx(b, 8.6, 9.2, 11.1, 12.0, 3.4, 9.0, SUB, sym=True, name="footlip")
    bx(b, 12.0, 13.4, 8.6, 10.7, 3.4, 8.2, SUB, sym=True, name="footbracket")
    for h, w in ((-5.8, 1.5), (-7.6, 1.3), (5.8, 1.5)):
        b.beam(P(11.6, 10.6, h), P(10.4, 14.0, h), .4, .4, M.DARKMETAL, up=(1, 0, 0), name="pedalarm")
        b.beam(P(10.0, 13.6, h), P(11.0, 15.0, h), w, .35, M.RUBBER, up=(1, -.6, 0), name="pedal")
    # pan seat on a leaf spring
    sx, sy = SEAT
    seat = paint("pan", dirt=.6)
    pad = M.SEAT.but(name="seatpad", pattern=None, color=(48, 46, 46))
    b.beam(P(26.6, 15.4, 0), P(28.0, 18.0, 0), 2.2, .5, M.STEEL, up=(1, 0, 0), name="spring")
    b.beam(P(28.0, 17.9, 0), P(22.4, 19.4, 0), 2.2, .5, M.STEEL, name="spring")
    b.coil(P(24.6, 15.8, 0), P(24.6, 19.4, 0), .9, .32, 4, M.SPRING, name="seatcoil")
    b.beam(P(28.6, sy - 1.3, 0), P(20.6, sy - .9, 0), 8.8, 1.0, seat, name="pan")
    b.beam(P(27.8, sy - .5, 0), P(20.9, sy - .2, 0), 7.8, .8, pad, name="pad")
    for s in (-1, 1):
        b.beam(P(28.4, sy - .2, s * 4.3), P(21.6, sy + .1, s * 4.3), .5, 1.8, seat, name="pansd")
    b.beam(P(28.7, sy - 1.0, 0), P(30.1, sy + 5.0, 0), 8.6, .8, seat, up=(-1, 0, 0), name="panback")
    b.beam(P(28.2, sy + .4, 0), P(29.3, sy + 4.4, 0), 7.4, .7, pad, up=(-1, 0, 0), name="padback")


def fenders(b, on, brake):
    r0, h0, h1 = RR + 1.6, 9.0, 15.9
    n = 11
    an = [math.radians(18 + 142 * k / (n - 1)) for k in range(n)]                # from behind over the top to the front

    def pt(r, a, h):
        return P(RX + r * math.cos(a), RR + r * math.sin(a), h)
    V = [pt(r, a, h) for r, h in ((r0, h0), (r0 + .15, h1 - .9), (r0 - .5, h1)) for a in an]

    def gfx(c):
        h = np.abs(c.P[:, 2] - 8)
        return np.where((h > 11.6) & (h < 13.0), 2, 0)
    K.skin(b, V, K.grid(3, n), paint("fender", graphics=gfx, density=5), out=lambda c: (c[0] - RX, c[1] - RR, 0), back=BLK, sym=True, name="fender", th=.3, ew=.3, crease=30, flat=False)
    # inner wall down to the axle housing
    a_, q = [pt(r0, a, h0) for a in an], len(an)
    W = a_ + [P(RX + 7.5, RR + 2.6, h0), P(RX, RR + 3.6, h0), P(RX - 7.5, RR + 2.6, h0)]
    c_ = q + 1
    K.skin(b, W, [(k, k + 1, c_) for k in range(2, q - 3)] + [(0, 1, q), (1, 2, q), (2, c_, q), (q - 3, q - 2, q + 2), (q - 2, q - 1, q + 2), (q - 3, q + 2, c_)], BODY,
           out=(0, 0, -1), back=BODY, sym=True, name="fenderwall", th=.3, flat=False, rim=False)
    for x in (16.8, 26.6):
        b.beam(P(x, 14.6, 5.4), P(x, 17.4, 9.0), 1.6, .6, SUB, sym=True, name="fenderstay")
    # handles, lamps to the rear and to the front
    b.path([P(19.0, 25.8, 9.4), P(19.0, 27.4, 9.4), P(25.4, 27.4, 9.4), P(25.4, 25.8, 9.4)], .5, M.CHROME, round_=True, sym=True, name="handle")
    for s in (-1, 1):
        x, y = RX + (r0 + .4) * math.cos(math.radians(34)), RR + (r0 + .4) * math.sin(math.radians(34))
        bx(b, x - .9, x + 1.1, y - 1.0, y + 1.8, s * 13.6 - 1.2, s * 13.6 + 1.2, BLK, name="tailbox")
        C.lamp(b, on, P(x + 1.15, y + 1.0, s * 13.6), 1.9, 1.0, depth=.3, face="east", lens=M.TAIL, lens_on=M.TAIL_ON, bezel=.1)
        C.lamp(b, brake, P(x + 1.15, y - .2, s * 13.6), 1.9, 1.0, depth=.3, face="east", lens=M.TAIL, lens_on=M.BRAKE_ON, bezel=.1)


def stern(b, on):
    # roll bar with a work lamp and the triangle of slow machines
    y0, y1, hb = 14.0, 43.6, 7.6
    for s in (-1, 1):
        bx(b, 30.2, 31.8, y0, y1 - 1.0, s * hb - .8, s * hb + .8, SUB, name="rollpost")
        bx(b, 29.4, 32.6, y0 - .6, y0 + 1.0, s * hb - 1.3, s * hb + 1.3, SUB, name="rollfoot")
        b.beam(P(31.0, y1 - 1.4, s * hb), P(31.0, y1, s * (hb - 1.6)), 1.6, 1.6, SUB, name="rollcorner", ext=.4)
    bx(b, 30.2, 31.8, y1 - .8, y1 + .8, -hb + 1.6, hb - 1.6, SUB, name="rolltop")
    bx(b, 27.0, 30.6, 13.4, 14.8, -hb - .8, hb + .8, SUB, name="rollbase")
    C.lamp(b, None, P(32.0, 40.8, -4.4), 2.4, 1.6, depth=1.0, face="east")
    bx(b, 30.9, 31.3, 41.6, 43.0, -4.8, -4.0, M.DARKMETAL, name="worklampstay")
    bx(b, 31.7, 32.0, 33.0, 34.0, -hb, hb, SUB, name="crossrail")

    def cut(c):
        s, y = np.abs(c.P[:, 2] - 8), c.P[:, 1]
        return (s < (36.6 - y) * .62) & (y > 29.8)

    def look(c):
        s, y = np.abs(c.P[:, 2] - 8), c.P[:, 1]
        o = np.full((len(y), 3), (244., 120., 24.))
        o[(s > (36.6 - y) * .62 - 1.0) | (y < 30.7)] = (200, 26, 22)
        return o
    p = bx(b, 32.0, 32.2, 29.8, 36.6, -4.3, 4.3, M.Mat("slow", (240, 120, 30), pattern=look, alpha=cut, grain=.03, edge=0, dirt=.3, density=8, glow=40), name="triangle",
           skip=("up", "down", "north", "south"))[0]
    p.occ = [((0, 0, 0), (.01, .01, .01))]
    # three-point linkage folded up, PTO stub in its shield, draw bar with the ball
    bx(b, 26.8, 29.0, 9.0, 15.0, -3.2, 3.2, CASTING, name="rearcover")
    for s in (-1, 1):
        b.beam(P(27.4, 9.4, s * 4.4), P(35.4, 10.6, s * 5.6), .7, 1.3, IRON, name="lowerlink", ext=.4)
        b.cyl(P(35.6, 10.6, s * 5.6), "z", .95, 1.0, M.STEEL, sides=8, name="linkball")
        b.beam(P(28.0, 16.6, s * 4.0), P(32.0, 17.2, s * 5.0), .7, 1.0, IRON, name="liftarm", ext=.3)
        b.tube(P(31.8, 17.0, s * 5.0), P(32.4, 10.4, s * 5.2), .42, M.STEEL, sides=8, name="liftrod")
    b.beam(P(28.6, 15.2, 0), P(29.4, 20.0, 0), .8, .8, M.STEEL, up=(1, 0, 0), name="toplink")
    b.cyl(P(29.8, 10.6, 0), "x", .75, 1.8, M.STEEL, sides=8, name="ptostub")
    bx(b, 28.9, 31.4, 12.0, 12.5, -1.9, 1.9, GUARD, name="ptoshield")
    bx(b, 28.9, 31.4, 10.0, 12.1, 1.5, 1.9, GUARD, sym=True, name="ptoshield")
    bx(b, 16.0, 29.0, 6.6, 7.7, -1.4, 1.4, IRON, name="drawbarhanger")
    tow_ball(b, 39.0, (28.0, 34.4), 6.2)
    # tool box and battery
    bx(b, 9.8, 15.4, 12.2, 15.4, 3.6, 5.6, BODY, name="toolbox")
    bx(b, 12.0, 13.2, 14.0, 14.5, 5.5, 5.8, M.STEEL, name="toolcatch")


def front(v, b):
    # rocking beam, king pins; each wheel on its own post that slides a little
    bx(b, FX - 1.2, FX + 1.2, 7.0, 9.2, -6.6, 6.6, IRON, name="beam")
    b.cyl(P(FX, 8.6, 0), "x", 1.2, 5.6, M.STEEL, sides=8, name="beampivot")
    b.beam(P(FX + .6, 7.4, 5.6), P(3.4, 8.0, 3.0), .8, .8, IRON, sym=True, name="radiusrod")
    s = v.group("SuspFL", P(FX, FR, 7.4))
    s.tube(P(FX, 5.0, 7.4), P(FX, 11.4, 7.4), .62, M.STEEL, sides=8, name="kingpin")
    b.cyl(P(FX, 8.2, 7.4), "y", 1.25, 3.2, IRON, sides=8, sym=True, name="kingboss")
    k = s.group("SteerFL", P(FX, FR, 7.4))
    bx(k, FX - .8, FX + .8, 5.2, 7.6, 6.7, 8.6, IRON, name="knuckle")
    k.beam(P(FX, 7.0, 7.4), P(FX + 3.4, 7.2, 6.8), .7, .6, IRON, name="steerarm")
    c = P(FX, FR, FH)
    w = k.group("WheelFL", c)
    rib_wheel(w, c, FR, 3.2, 3.7)
    v.mirror(s, lambda n: n.replace("FL", "FR"))
    b.tube(P(FX + 3.4, 7.3, -6.6), P(FX + 3.4, 7.3, 6.6), .36, M.STEEL, sides=8, name="tierod")


def build():
    v = Vehicle("tractor")
    b = v.group("Body", (8, 0, 8))
    on, brake = b.group("LightsOn", P(-15, 22, 0)), b.group("BrakeOn", P(33, 20, 0))
    driveline(b)
    bonnet(b, on)
    cockpit(b, v)
    fenders(b, on, brake)
    stern(b, on)
    front(v, b)
    c = P(RX, RR, RH)
    r = v.group("WheelRL", c)
    farm_wheel(r, c, RR, 5.6, 7.0, 14, lug=1.15, bar=1.5)
    v.mirror(r, lambda n: n.replace("RL", "RR"))
    for s in ("FL", "FR"):
        v.susp("susp" + s.lower(), TRAVEL, lambda d, s=s: {"Susp" + s: dict(off=(0, d, 0))})
    v.steer({"SteerFL": (0, LOCK, 0), "SteerFR": (0, LOCK, 0), "SteeringWheel": (0, 0, 150)})
    v.spin("wheelspinfront", ["WheelFL", "WheelFR"])
    v.spin("wheelspinrear", ["WheelRL", "WheelRR"])
    v.toggle("lights", "LightsOn")
    v.toggle("brake", "BrakeOn")
    return v, dict(width=1024, density=4.0, dirt=.6, dirt_height=14.0, isolate=("WheelFL", "WheelFR", "WheelRL", "WheelRR"))
