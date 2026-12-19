"""Ready-made assemblies shared by the vehicles, so that tyres, shocks and lamps look like one family.
Everything takes absolute model px and adds boxes to the group it is given."""
import math

import numpy as np

from . import mats as M
from .shape import rot, v3


def tyre(g, c, r, width, rim_r, knobs=18, knob=0.5, rows=3, sides=20, style="knobby", mat=M.TREAD, side_mat=M.RUBBER):
    """Tyre around the axle point c (axle along z). style knobby | turf (shallow ribs) | trail (chunky all-terrain)."""
    cx, cy, cz = c
    body = r - knob
    g.ring((cx, cy, cz), "z", body, body - rim_r, width * 0.80, mat, cap=side_mat, sides=sides, name="carcass")
    g.ring((cx, cy, cz), "z", body - (body - rim_r) * 0.22, (body - rim_r) * 0.55, width, side_mat, sides=sides, name="sidewall")
    pitch = 2 * math.pi * r / knobs

    def lugs(h):
        if style == "turf":
            for k in (-1.5, -0.5, 0.5, 1.5):
                z = cz + k * width * 0.2
                h.box((cx - pitch * 0.44, cy + body - 0.3, z - width * 0.075), (cx + pitch * 0.44, cy + r, z + width * 0.075), mat, name="rib")
            return
        lean = 14 if style == "trail" else 0
        if rows >= 3:
            h.box((cx - pitch * 0.30, cy + body - 0.3, cz - width * 0.15), (cx + pitch * 0.14, cy + r, cz + width * 0.15), mat, name="knob")
        for s in (-1, 1):
            h.box((cx - pitch * 0.10, cy + body - 0.35, cz + s * width * 0.30 - width * 0.10), (cx + pitch * 0.36, cy + r - 0.05, cz + s * width * 0.30 + width * 0.10),
                  mat, rot_=(0, s * lean, 0), name="knob")
            # shoulder lug wrapping onto the sidewall
            h.box((cx - pitch * 0.34, cy + body - 0.95, cz + s * width * 0.45 - width * 0.07), (cx + pitch * 0.06, cy + r - 0.22, cz + s * width * 0.45 + width * 0.07),
                  mat, rot_=(s * 10, 0, 0), name="shoulder")
    g.radial((cx, cy, cz), "z", knobs, lugs)


def wire_wheel(g, c, r, width, rim_r, knobs=20, knob=0.55, spokes=12, rim=M.ALU, hub=M.CASTALU, hub_r=1.0, hub_w=2.6, spoke=M.STEEL, sides=20):
    """Motorcycle wheel: knobby tyre, alloy rim, crossed wire spokes, hub."""
    tyre(g, c, r, width, rim_r, knobs, knob, sides=sides)
    g.ring(c, "z", rim_r + 0.12, 0.55, width * 0.66, rim, sides=sides, name="rim")
    g.ring(c, "z", rim_r + 0.30, 0.28, width * 0.84, rim, sides=sides, name="rimlip")
    g.cyl(c, "z", hub_r, hub_w, hub, sides=12, name="hub")
    g.cyl(c, "z", hub_r * 1.35, hub_w * 0.16, hub, sides=12, name="hubflange")
    cx, cy, cz = c

    def sp(h):
        a = 0.30
        for s in (-1, 1):
            h.beam((cx + s * hub_r * 1.05, cy + 0.25, cz + s * hub_w * 0.32), (cx - s * rim_r * math.sin(a) * 0.6, cy + rim_r * math.cos(a * 0.6) - 0.2, cz + s * 0.15),
                   0.16, 0.16, spoke, name="spoke", skip=("east", "west"))
    g.radial(c, "z", spokes, sp)


def alloy_wheel(g, c, r, width, rim_r, outer=1, knobs=16, knob=0.6, spokes=5, rim=M.BLACKMETAL, face=M.ALU, style="trail", hub=M.DARKMETAL, sides=20, ring=None,
                lugs=True):
    """Car-type wheel. outer = +1 when the outside is towards +z (a left wheel), -1 for a right wheel. ring: material of a
    beadlock ring (None = none). style: tyre style."""
    cx, cy, cz = c
    tyre(g, c, r, width, rim_r, knobs, knob, style=style, sides=sides)
    g.ring(c, "z", rim_r + 0.15, 0.45, width * 0.86, rim, sides=sides, name="barrel")
    zf = cz + outer * width * 0.26                                             # wheel face, set back into the barrel
    g.cyl((cx, cy, zf - outer * 0.35), "z", rim_r - 0.15, 0.3, rim, sides=sides, name="dish")
    if ring is not None:
        g.ring((cx, cy, cz + outer * width * 0.45), "z", rim_r + 0.35, 0.55, 0.35, ring, sides=sides, name="beadlock")
        g.radial((cx, cy, cz), "z", 10, lambda h: h.box((cx - .16, cy + rim_r - .08, cz + outer * width * .47 - .12), (cx + .16, cy + rim_r + .24, cz + outer * width * .47 + .2), M.DARKMETAL, name="bolt"))

    def sp(h):
        h.beam((cx, cy + 0.5, zf + outer * 0.15), (cx, cy + rim_r - 0.1, zf), max(0.7, rim_r * 0.34), 0.5, face, up=(0, 0, 1), name="spoke")
        if lugs:
            h.box((cx + .42, cy + .62, zf + outer * .25 - .12), (cx + .74, cy + .94, zf + outer * .25 + .22), M.CHROME, name="lug")
    g.radial(c, "z", spokes, sp)
    g.cyl((cx, cy, zf + outer * 0.2), "z", rim_r * 0.30, 0.55, face, sides=12, name="centre")
    g.cyl((cx, cy, zf + outer * 0.5), "z", rim_r * 0.17, 0.4, hub, sides=8, name="cap")


def brake_disc(g, c, r, outer=1, mat=M.STEEL):
    """Drilled disc on its carrier (spins with the wheel)."""
    cx, cy, cz = c

    def holes(ctx):
        q = np.hypot(ctx.P[:, 0] - cx, ctx.P[:, 1] - cy)
        a = np.arctan2(ctx.P[:, 1] - cy, ctx.P[:, 0] - cx)
        return np.where((np.abs(q - r * .82) < r * .09) & ((a / (2 * math.pi) * 14) % 1 < .42), 0.35, 1.0)
    g.ring(c, "z", r, r * 0.36, 0.22, mat.but(name="disc", pattern=holes), sides=16, name="disc")
    g.radial(c, "z", 5, lambda h: h.beam((cx, cy + .4, cz), (cx, cy + r * .68, cz), .45, .18, M.DARKMETAL, up=(0, 0, 1), name="carrier"))


def shock(upper, lower, top, bot, r=0.85, wire=0.26, turns=5, spring=M.SPRING, body=M.CHROME, reservoir=True, up_frac=0.45, sym=False):
    """Coil-over between two joints. `upper` / `lower` are the groups the top and bottom mounts move with (they may be the
    same group). The damper body sits in the lower group, the shaft in the upper one, so the two slide into each other when
    the joints move; the spring belongs to the group `spring_group` returned by shock_group() if you want it to squash."""
    top, bot = v3(top), v3(bot)
    d = (top - bot) / np.linalg.norm(top - bot)
    L = np.linalg.norm(top - bot)
    lower.tube(bot + d * 0.2, bot + d * L * (1 - up_frac), r * 0.55, M.DARKMETAL, sides=8, name="damper", sym=sym)
    lower.cyl(bot + d * L * 0.16, d, r * 1.02, 0.35, M.DARKMETAL, sides=12, name="perch", sym=sym)
    upper.tube(bot + d * L * 0.35, top - d * 0.2, r * 0.30, body, sides=8, name="shaft", sym=sym)
    upper.cyl(top - d * L * 0.10, d, r * 1.02, 0.35, M.DARKMETAL, sides=12, name="perch", sym=sym)
    for g, p in ((lower, bot), (upper, top)):
        g.cyl(p, "z" if abs(d[2]) < 0.6 else "x", r * 0.42, r * 1.5, M.DARKMETAL, sides=8, name="eye", sym=sym)
    if reservoir:
        side = np.cross(d, (0, 0, 1.0))
        side /= np.linalg.norm(side)
        upper.tube(top - d * L * 0.06 + side * r * 1.5, top - d * L * 0.42 + side * r * 1.5, r * 0.5, M.TITANIUM, sides=8, cap=M.DARKMETAL, name="reservoir", sym=sym)


def spring(g, top, bot, r=0.85, wire=0.26, turns=5, mat=M.SPRING, inset=0.13, **kw):
    """The coil itself, for a group whose own y axis runs along the shock (see spring_group)."""
    top, bot = v3(top), v3(bot)
    g.coil(bot + (top - bot) * inset, top - (top - bot) * (inset * 0.75), r, wire, turns, mat, **kw)


def spring_group(parent, name, top, bot):
    """A child joint at the bottom mount with its y axis along the shock: animate it with
    shock_pose() so that the coil follows both mounts. parent must be the body (the joint that does not move)."""
    from .shape import euler, frame_along
    top, bot = v3(top), v3(bot)
    y = (top - bot) / np.linalg.norm(top - bot)
    x = np.cross(y, (0, 0, 1.0)) if abs(y[2]) < 0.9 else np.cross(y, (1.0, 0, 0))
    x /= np.linalg.norm(x)
    R = np.stack([x, y, np.cross(x, y)], 1)
    g = parent.group(name, bot)
    g.R = R
    return g


def shock_pose(g, top, bot, top_new, bot_new):
    """Animation transform {rot, off, stretch} of a spring_group when its mounts move (positions in the parent's rest frame).
    For use in Vehicle.susp poses. The group's keyframe rotation ADDS to its rest angles, hence the differences."""
    from .shape import euler
    top, bot, top_new, bot_new = v3(top), v3(bot), v3(top_new), v3(bot_new)
    L0, L1 = np.linalg.norm(top - bot), np.linalg.norm(top_new - bot_new)
    y0, y1 = (top - bot) / L0, (top_new - bot_new) / L1
    ax = np.cross(y0, y1)
    s, c = np.linalg.norm(ax), float(np.dot(y0, y1))
    if s < 1e-9:
        D = np.eye(3)
    else:
        ax /= s
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        D = np.eye(3) + s * K + (1 - c) * K @ K
    R1 = D @ g.R
    r0, r1 = np.array(euler(g.R)), np.array(euler(R1))
    dr = (r1 - r0 + 180) % 360 - 180
    k = L1 / L0
    # the game applies T(origin) R S T(offset): the offset is in the group's own, stretched axes
    off = np.linalg.inv(R1 @ np.diag([1, k, 1])) @ (bot_new - bot)
    return dict(rot=tuple(dr), off=tuple(off), stretch=(1, k, 1))


def lamp(g, on, c, w, h, depth=0.5, face="west", housing=M.BLACKMETAL, lens=M.LAMP, lens_on=M.LAMP_ON, rot_=(0, 0, 0), bezel=0.22, sym=False):
    """A lamp facing -x (west) or +x (east). g gets housing and the unlit lens; `on` (the LightsOn / BrakeOn group) gets the lit
    lens a hair in front of it. rot_ tilts the whole lamp about c."""
    s = -1 if face == "west" else 1
    c = v3(c)

    def b(grp, x0, x1, hw, hh, mat, nm):
        lo = c + v3((min(s * x0, s * x1), -hh, -hw))
        hi = c + v3((max(s * x0, s * x1), hh, hw))
        grp.box(lo, hi, mat, rot_=rot_, pivot=tuple(c), name=nm, sym=sym)
    b(g, -depth, 0.0, w / 2 + bezel, h / 2 + bezel, housing, "lamphousing")
    b(g, -depth * .5, 0.10, w / 2, h / 2, lens, "lens")
    if on is not None:
        b(on, 0.0, 0.16, w / 2, h / 2, lens_on, "lenson")


def bolt_row(g, p1, p2, n, size=0.22, mat=M.STEEL, normal=(0, 0, 1), sym=False):
    """n small bolt heads between two points."""
    p1, p2 = v3(p1), v3(p2)
    h = np.full(3, size / 2)
    for k in range(n):
        q = p1 + (p2 - p1) * (k / max(1, n - 1))
        g.box(q - h, q + h, mat, name="bolt", sym=sym)


__all__ = ["tyre", "wire_wheel", "alloy_wheel", "brake_disc", "shock", "spring", "spring_group", "shock_pose", "lamp", "bolt_row", "rot"]
